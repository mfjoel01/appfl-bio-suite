"""DP-SGD at a site, for multi-round FedAvg. Written to the suite's shipped-module rules.

Self-contained: standard library, numpy, torch, ``appfl`` and ``opacus`` (an APPFL
dependency) only, so the source can be sent to a partner's endpoint unchanged.

The model is linear over all SNPs (softmax for classes, squared error for continuous
traits). Each round the site starts from the global weights, runs DP-SGD for
``local_epochs`` passes with Poisson sampling and per-example clipping, and returns its
weights and sample count.

THE PRIVACY BUDGET IS ENFORCED HERE
-----------------------------------
The site computes its own noise multiplier, with Opacus's RDP accountant, for the whole
plan it agreed to: ``rounds`` x ``local_epochs`` passes at sampling rate batch/n. It
refuses to train a round beyond that plan, because every extra round spends budget the
guarantee does not cover.
"""

import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from appfl.algorithm.trainer.base_trainer import BaseTrainer  # noqa: E402


def noise_multiplier(epsilon, delta, sample_rate, steps):
    if math.isinf(epsilon):
        return 0.0
    from opacus.accountants.utils import get_noise_multiplier

    return get_noise_multiplier(
        target_epsilon=epsilon,
        target_delta=delta,
        sample_rate=sample_rate,
        steps=steps,
        accountant="rdp",
    )


def _np(t):
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


class SiteDPSGDTrainer(BaseTrainer):
    def __init__(
        self,
        model=None,
        loss_fn=None,
        metric=None,
        train_dataset=None,
        val_dataset=None,
        train_configs=None,
        logger=None,
        client_id=None,
        **kwargs,
    ):
        super().__init__(
            model=model,
            loss_fn=loss_fn,
            metric=metric,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            train_configs=train_configs,
            logger=logger,
            client_id=client_id,
            **kwargs,
        )
        self.client_id = str(client_id) if client_id is not None else train_dataset.site_id
        c = self.train_configs
        eps = c.get("epsilon", "inf")
        self.epsilon = float("inf") if str(eps).lower() in ("inf", "none") else float(eps)
        self.delta = float(c.get("delta", 1e-5))
        self.rounds = int(c["rounds"])
        self.local_epochs = int(c.get("local_epochs", 2))
        self.lr = float(c["lr"])
        self.batch = int(c.get("batch", 64))
        self.clip = float(c.get("clip", 1.0))
        self.noise_seed = c.get("noise_seed", None)
        self.site_index = int(c.get("site_index", 0))
        self.public = None
        self.W = None
        self.X = self.Y = None
        self.round = 0
        self.release = {}

    def load_parameters(self, params):
        if not isinstance(params, dict):
            return
        if "basis_mean" in params:
            self.public = {k: _np(v) for k, v in params.items() if k.startswith("basis_")}
        if "W" in params:
            self.W = _np(params["W"]).astype(np.float64)

    def get_parameters(self):
        return self.release

    def _prepare(self):
        X, y = self.train_dataset.load()
        p = self.public
        Xf = ((X.astype(np.float32) - p["basis_mean"]) / 2.0).astype(np.float64)
        Xf /= math.sqrt(Xf.shape[1])  # every record has norm <= 1 before the bias term
        y = y.astype(np.float32).ravel()
        if p["basis_classes"].size:
            Y = (y[:, None] == p["basis_classes"][None, :]).astype(np.float64)
        else:
            sd = float(p["basis_y_sd"])
            Y = np.clip((y - float(p["basis_y_mean"])) / sd, -3, 3)[:, None] / 3.0
        self.X, self.Y = Xf, Y
        self.q = min(1.0, self.batch / len(Xf))
        self.steps_per_round = self.local_epochs * int(math.ceil(1 / self.q))
        self.nm = noise_multiplier(
            self.epsilon, self.delta, self.q, self.rounds * self.steps_per_round
        )

    def train(self, **kwargs):
        if self.public is None or self.W is None:
            raise RuntimeError(f"{self.client_id}: no initial parameters received")
        if self.round >= self.rounds:
            raise RuntimeError(
                f"{self.client_id}: the privacy budget covers {self.rounds} rounds; "
                "refusing to train another"
            )
        if self.X is None:
            self._prepare()
        self.round += 1
        seed = None if self.noise_seed is None else int(self.noise_seed)
        rng = np.random.default_rng(
            [seed, self.site_index, self.round] if seed is not None else None
        )
        classification = bool(self.public["basis_classes"].size)
        n = len(self.X)
        Wl = torch.tensor(self.W)
        Xt = torch.tensor(self.X, dtype=torch.float64)
        Yt = torch.tensor(self.Y)
        for _ in range(self.steps_per_round):
            mask = rng.random(n) < self.q
            if not mask.any():
                continue
            xb = torch.cat([Xt[mask], torch.ones(int(mask.sum()), 1, dtype=torch.float64)], 1)
            out = xb @ Wl
            resid = (torch.softmax(out, 1) - Yt[mask]) if classification else (out - Yt[mask])
            # A linear model's per-example gradient is x (resid)^T, whose norm factorises,
            # so clipping needs no materialised per-example gradients.
            gnorm = xb.norm(dim=1) * resid.norm(dim=1)
            factor = 1.0 / torch.clamp(gnorm / self.clip, min=1.0)
            g = xb.T @ (resid * factor[:, None])
            if self.nm > 0:
                g = g + torch.tensor(rng.normal(0, self.nm * self.clip, g.shape))
            Wl = Wl - self.lr * g / (self.q * n)
        self.release = {
            "W": Wl,
            "n": torch.tensor([n], dtype=torch.int64),
            "noise_multiplier": torch.tensor([self.nm], dtype=torch.float64),
        }
        if self.logger is not None:
            self.logger.info(
                f"{self.client_id}: round {self.round}/{self.rounds}, n={n}, "
                f"epsilon={self.epsilon}, noise multiplier={self.nm:.3f}, "
                f"{self.steps_per_round} DP-SGD steps"
            )
