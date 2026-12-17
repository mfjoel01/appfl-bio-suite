"""APPFL aggregation inside a job that lives for one round.

The merge job already holds every update, so it builds an APPFL aggregator and calls
``aggregate()`` once. No ServerAgent or scheduler is involved. Two things a long-lived
APPFL server gets for free are done here by hand:

1. **The aggregator starts from version N.** Given no model, APPFL 1.10's
   ``FedAvgAggregator`` seeds its global state from the first site's upload. FedAvg's
   weighted mean comes out the same either way, but FedAdam, FedYogi, FedAdagrad and
   FedAvgM take a step from the global state and would step from the wrong point.
2. **Server-optimizer state survives between rounds.** The moment vectors of FedAdam,
   FedYogi and FedAdagrad, and FedAvgM's momentum, are saved after each round and restored
   before the next. FedAvg has no state.

Sample-count weighting is used only when every accepted site reported a count. APPFL
gives a site without a count the equal weight ``1/n`` while the others get their share of
the total, which mixes two schemes, so a partial set of counts falls back to equal weights
for everyone and the result says why.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

from .schema import AppflSettings

STATE_ATTRIBUTES = ("m_vector", "v_vector")

REQUIRED_KWARGS: dict[str, tuple[str, ...]] = {
    "FedAvgAggregator": (),
    "FedAvgMAggregator": ("server_momentum_param_1",),
    "FedAdamAggregator": (
        "server_learning_rate",
        "server_adapt_param",
        "server_momentum_param_1",
        "server_momentum_param_2",
    ),
    "FedYogiAggregator": (
        "server_learning_rate",
        "server_adapt_param",
        "server_momentum_param_1",
        "server_momentum_param_2",
    ),
    "FedAdagradAggregator": (
        "server_learning_rate",
        "server_adapt_param",
        "server_momentum_param_1",
    ),
    "SumAggregator": (),
}
"""Aggregators a round may name, and the settings each one cannot run without.

A manifest cannot load code: ``aggregator_path`` is deliberately not accepted, because the
merge job runs inside the platform's AWS account with access to the federation's bucket.
A new aggregator is added here, in a reviewed release of the merge image.
"""

_SETTINGS_KEYS = {"client_weights_mode", "optimize_memory"}


class SumAggregator:
    """Adds every site's change to version N: ``new = N + sum(site - N)``.

    For models that hold count statistics instead of weights, where averaging would be
    wrong. Integer tensors are summed exactly. This is the "if the merge adds counts"
    branch of the decision gate.
    """

    def __init__(self, model=None, aggregator_configs: DictConfig | None = None, logger=None):
        self.global_state: dict[str, torch.Tensor] | None = None
        self.client_sample_size: dict[str, int] = {}

    def set_client_sample_size(self, client_id, sample_size: int) -> None:
        self.client_sample_size[client_id] = sample_size

    def aggregate(self, local_models: Mapping[str, Mapping[str, torch.Tensor]], **kwargs):
        if self.global_state is None:
            raise RuntimeError("SumAggregator needs global_state set to version N first")
        merged = {}
        for name, base in self.global_state.items():
            total = base.clone()
            for model in local_models.values():
                total += model[name] - base
            merged[name] = total
        self.global_state = merged
        return {k: v.clone() for k, v in merged.items()}

    def get_parameters(self, **kwargs):
        return {k: v.clone() for k, v in (self.global_state or {}).items()}


@dataclass
class Aggregation:
    """The outcome of one round's aggregation, ready to write out."""

    state: dict[str, torch.Tensor]
    weights: dict[str, float]
    weights_mode: str
    weights_note: str | None
    optimizer_state: dict[str, torch.Tensor] = field(default_factory=dict)


def check_settings(settings: AppflSettings) -> None:
    """Fail before any work if the round names an aggregator the job cannot run."""
    if settings.aggregator not in REQUIRED_KWARGS:
        raise ValueError(
            f"aggregator {settings.aggregator!r} is not available in the merge job; choose "
            f"one of {', '.join(sorted(REQUIRED_KWARGS))}"
        )
    missing = [
        k for k in REQUIRED_KWARGS[settings.aggregator] if k not in settings.aggregator_kwargs
    ]
    if missing:
        raise ValueError(f"{settings.aggregator} needs aggregator_kwargs {', '.join(missing)}")
    mode = settings.aggregator_kwargs.get("client_weights_mode", "equal")
    if mode not in ("equal", "sample_size"):
        raise ValueError("client_weights_mode must be 'equal' or 'sample_size'")
    for key, value in settings.aggregator_kwargs.items():
        if key not in _SETTINGS_KEYS and not key.startswith("server_"):
            raise ValueError(f"unknown aggregator setting {key!r}")
        if key.startswith("server_") and (
            not isinstance(value, int | float) or isinstance(value, bool) or value != value
        ):
            raise ValueError(f"aggregator setting {key} must be a number")


def choose_weights(
    requested: str, sample_counts: Mapping[str, int | None]
) -> tuple[str, dict[str, float], str | None]:
    """Decide the weighting for this round and return each site's weight."""
    sites = list(sample_counts)
    if not sites:
        raise ValueError("no updates to weight")
    if requested == "sample_size":
        missing = [site for site, count in sample_counts.items() if not count]
        if not missing:
            total = sum(sample_counts.values())
            return "sample_size", {s: sample_counts[s] / total for s in sites}, None
        note = (
            f"sample_size weighting needs a sample_count from every site; missing from "
            f"{', '.join(sorted(missing))}, so every site counts equally this round"
        )
        return "equal", {s: 1 / len(sites) for s in sites}, note
    return "equal", {s: 1 / len(sites) for s in sites}, None


def build_aggregator(settings: AppflSettings, weights_mode: str):
    check_settings(settings)
    configs: dict[str, Any] = {**settings.aggregator_kwargs, "client_weights_mode": weights_mode}
    if settings.aggregator == "SumAggregator":
        return SumAggregator(aggregator_configs=OmegaConf.create(configs))
    import appfl.algorithm.aggregator as appfl_aggregators

    cls = getattr(appfl_aggregators, settings.aggregator)
    return cls(model=None, aggregator_configs=OmegaConf.create(configs), logger=None)


def export_optimizer_state(aggregator) -> dict[str, torch.Tensor]:
    """Flatten ``m_vector``/``v_vector`` into ``"m_vector/<tensor>"`` entries."""
    state = {}
    for attribute in STATE_ATTRIBUTES:
        vectors = getattr(aggregator, attribute, None) or {}
        for name, tensor in vectors.items():
            state[f"{attribute}/{name}"] = tensor.detach().cpu().clone()
    return state


def restore_optimizer_state(
    aggregator, state: Mapping[str, torch.Tensor], base: Mapping[str, torch.Tensor]
) -> None:
    vectors: dict[str, dict[str, torch.Tensor]] = {a: {} for a in STATE_ATTRIBUTES}
    for key, tensor in state.items():
        attribute, _, name = key.partition("/")
        if attribute not in vectors or name not in base:
            raise ValueError(f"optimizer state entry {key!r} does not match the model")
        if tensor.shape != base[name].shape:
            raise ValueError(f"optimizer state entry {key!r} has the wrong shape")
        vectors[attribute][name] = tensor.clone()
    for attribute, values in vectors.items():
        if values:
            if not hasattr(aggregator, attribute):
                raise ValueError(f"{type(aggregator).__name__} has no {attribute} to restore")
            setattr(aggregator, attribute, values)


def aggregate_round(
    settings: AppflSettings,
    base: Mapping[str, torch.Tensor],
    site_models: Mapping[str, Mapping[str, torch.Tensor]],
    sample_counts: Mapping[str, int | None],
    optimizer_state: Mapping[str, torch.Tensor] | None = None,
) -> Aggregation:
    """Merge the sites' models into version N+1, starting from version N."""
    requested = settings.aggregator_kwargs.get("client_weights_mode", "equal")
    mode, weights, note = choose_weights(requested, sample_counts)
    aggregator = build_aggregator(settings, mode)
    aggregator.global_state = {name: tensor.detach().clone() for name, tensor in base.items()}
    if mode == "sample_size":
        for site, count in sample_counts.items():
            aggregator.set_client_sample_size(site, count)
    if optimizer_state:
        restore_optimizer_state(aggregator, optimizer_state, base)
    merged = aggregator.aggregate({site: dict(model) for site, model in site_models.items()})
    state = {name: merged[name].detach().cpu().clone() for name in base}
    for name, tensor in state.items():
        if tensor.dtype != base[name].dtype:
            state[name] = tensor.to(base[name].dtype)
    return Aggregation(state, weights, mode, note, export_optimizer_state(aggregator))
