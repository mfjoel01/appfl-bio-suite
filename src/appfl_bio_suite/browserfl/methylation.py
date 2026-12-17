"""The methylation experiment wired to the federation schema.

Two halves:

**Coordinator side** (``MethylationFederation``) builds the synthetic cohort, holds out
patients and assigns training patients to four simulated hospitals exactly as
``experiments.methylation.pipeline.run_experiment`` does. It turns that into version 0
of the model and the ``training.pipeline`` block of each ``round.json``.

**Site side** (``train_site``) is what one hospital's browser does in a round: start from
the downloaded version N, train on its own shard with the settings in ``round.json``, and
return the update. It sees nothing but its shard and those settings. It is the reference
the Wasm module is checked against.

With the same seeds, a run through the federation files reproduces the in-process
experiment's federated model bit for bit (``tests/test_browserfl_federation.py``), so the
schema, the storage round trip and the stateless merge job change nothing about the
science.

Two shortcuts are simulation-only and are flagged in the pipeline block:

* ``class_weights`` come from pooled training counts, as in the in-process experiment.
  A real federation cannot compute those without sharing per-site class counts, which
  sites may not be allowed to share. ``class_weights_source`` records this.
* ``site_seeds`` fix each site's randomness so the run is reproducible.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from ..experiments.methylation.dataset import synthetic_data
from ..experiments.methylation.evaluation import metrics
from ..experiments.methylation.model import MethylationMLP
from ..experiments.methylation.pipeline import RunConfig, predict, train_epoch
from ..experiments.methylation.preprocessing import PreparedData, prepare, simulate_calls
from .formats import decode_safetensors, encode_safetensors
from .schema import TrainingSettings

PIPELINE_NAME = "methylation-mlp"
PIPELINE_VERSION = 1
SITE_COUNT = 4


def site_ids() -> list[str]:
    return [f"site-{i + 1}" for i in range(SITE_COUNT)]


@dataclass
class SiteShard:
    """One hospital's training rows: CpG-panel betas and integer class labels.

    On the platform this is the site's own files, read by the Wasm module. Here the
    coordinator simulation produces it and hands it to the simulated site.
    """

    site_id: str
    X: np.ndarray
    y: np.ndarray
    classes: list[str]

    def save(self, path: Path) -> None:
        """Write the shard as safetensors, a file a browser trainer can read directly."""
        tensors = {
            "X": torch.from_numpy(np.ascontiguousarray(self.X, dtype=np.float32)),
            "y": torch.from_numpy(np.ascontiguousarray(self.y, dtype=np.int64)),
        }
        metadata = {"site_id": self.site_id, "classes": ",".join(self.classes)}
        path.write_bytes(encode_safetensors(tensors, metadata))

    @classmethod
    def load(cls, path: Path) -> SiteShard:
        tensors, metadata = decode_safetensors(path.read_bytes())
        return cls(
            metadata["site_id"],
            tensors["X"].numpy(),
            tensors["y"].numpy(),
            metadata["classes"].split(","),
        )


@dataclass
class MethylationFederation:
    """Everything the coordinator knows. Sites only ever receive their own shard."""

    config: RunConfig
    prepared: PreparedData
    shards: dict[str, SiteShard]
    pooled_weights: np.ndarray
    initial_state: dict[str, torch.Tensor]
    shifts: list[float] = field(default_factory=list)

    @classmethod
    def build(cls, config: RunConfig) -> MethylationFederation:
        """Set up the cohort and sites exactly as ``run_experiment`` does for synthetic data."""
        config.validate()
        data = synthetic_data(
            samples=config.samples,
            cpgs=config.cpgs,
            classes=config.classes,
            seed=config.seed,
            signal_fraction=config.signal_fraction,
            class_weights=config.class_weights,
            profile_noise=config.profile_noise,
            missing_fraction=config.missing_fraction,
        )
        prepared = prepare(
            data,
            panel_size=config.panel_size,
            seed=config.seed,
            min_class=config.min_class,
            alpha=config.alpha,
            small_fraction=config.small_fraction,
            min_site_class_patients=config.min_site_class_patients,
        )
        if max(config.coverage_counts) > len(prepared.panel):
            raise ValueError("coverage count exceeds selected panel size; adjust coverage_counts")
        # The same synthetic per-site batch shift the in-process experiment applies.
        shifts = np.random.default_rng(config.seed + 1).normal(0, config.batch_shift, size=4)
        for idx, shift in zip(prepared.sites, shifts, strict=True):
            prepared.X[idx] = np.clip(prepared.X[idx] + shift, 0, 1)
        _configure_torch(config.threads)
        torch.manual_seed(config.seed)
        initial = MethylationMLP(
            len(prepared.panel),
            len(prepared.classes),
            config.hidden,
            config.bottleneck,
            config.dropout,
        )
        state = {k: v.detach().cpu().clone() for k, v in initial.state_dict().items()}
        classes = [str(c) for c in prepared.classes]
        shards = {
            site: SiteShard(site, prepared.X[idx].copy(), prepared.y[idx].copy(), classes)
            for site, idx in zip(site_ids(), prepared.sites, strict=True)
        }
        return cls(
            config,
            prepared,
            shards,
            class_weights(prepared.y[prepared.train], len(classes)),
            state,
            shifts.tolist(),
        )

    def architecture(self) -> dict[str, float | int]:
        return {
            "features": len(self.prepared.panel),
            "classes": len(self.prepared.classes),
            "hidden": self.config.hidden,
            "bottleneck": self.config.bottleneck,
            "dropout": self.config.dropout,
        }

    def training(self, round_number: int) -> TrainingSettings:
        """The ``training`` block of ``round.json`` for a 1-based round number."""
        c = self.config
        return TrainingSettings(
            local_epochs=c.local_epochs,
            batch_size=c.batch_size,
            learning_rate=c.learning_rate,
            pipeline={
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "architecture": self.architecture(),
                "weight_decay": c.weight_decay,
                "min_coverage": c.min_coverage,
                "caller_intercept": c.caller_intercept,
                "caller_slope": c.caller_slope,
                "class_weights": [float(w) for w in self.pooled_weights],
                "class_weights_source": "pooled-training-counts (simulation only)",
                # The in-process experiment's seeds: seed + 1000 + round_index * 10 + site.
                "site_seeds": {
                    site: c.seed + 1000 + (round_number - 1) * 10 + i
                    for i, site in enumerate(site_ids())
                },
                "threads": c.threads,
            },
        )

    def sample_counts(self) -> dict[str, int]:
        return {site: len(shard.y) for site, shard in self.shards.items()}

    def evaluate(self, state: Mapping[str, torch.Tensor]) -> dict[int, float]:
        """Balanced accuracy on validation patients at each coverage level. Never test."""
        c = self.config
        model = MethylationMLP(**self.architecture())
        model.load_state_dict(dict(state))
        indices = self.prepared.validation
        scores = {}
        for k in c.coverage_counts:
            calls = simulate_calls(
                self.prepared.X[indices],
                np.random.default_rng(c.seed + 3000 + k),
                observed=k,
                intercept=c.caller_intercept,
                slope=c.caller_slope,
            )
            scores[int(k)] = metrics(predict(model, calls, c), self.prepared.y[indices])[
                "balanced_accuracy"
            ]
        return scores


def class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """The in-process experiment's inverse-frequency class weights."""
    counts = np.bincount(y, minlength=n_classes)
    result = np.zeros(n_classes, dtype=np.float32)
    present = counts > 0
    result[present] = len(y) / (present.sum() * counts[present])
    return result


@dataclass
class SiteResult:
    state: dict[str, torch.Tensor]
    sample_count: int
    local_steps: int
    loss: float


def train_site(
    base_state: Mapping[str, torch.Tensor], shard: SiteShard, training: TrainingSettings
) -> SiteResult:
    """One site's local training for one round, from version N and round.json alone."""
    p = training.pipeline
    if p.get("name") != PIPELINE_NAME or p.get("version") != PIPELINE_VERSION:
        raise ValueError(f"this trainer runs {PIPELINE_NAME} v{PIPELINE_VERSION}, not {p!r:.80}")
    if training.local_epochs is None:
        raise ValueError(f"{PIPELINE_NAME} trains for whole epochs; set local_epochs")
    if shard.site_id not in p["site_seeds"]:
        raise ValueError(f"round.json has no seed for {shard.site_id}")
    config = replace(
        RunConfig(),
        local_epochs=training.local_epochs,
        batch_size=training.batch_size,
        learning_rate=training.learning_rate,
        weight_decay=p["weight_decay"],
        min_coverage=p["min_coverage"],
        caller_intercept=p["caller_intercept"],
        caller_slope=p["caller_slope"],
        threads=p["threads"],
        device="cpu",
    )
    _configure_torch(config.threads)
    model = MethylationMLP(**p["architecture"])
    model.load_state_dict(dict(base_state))
    loss = train_epoch(
        model,
        shard.X,
        shard.y,
        config,
        weights=np.asarray(p["class_weights"], dtype=np.float32),
        seed=p["site_seeds"][shard.site_id],
    )
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    steps = training.local_epochs * math.ceil(len(shard.y) / training.batch_size)
    return SiteResult(state, len(shard.y), steps, loss)


def _configure_torch(threads: int) -> None:
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
