"""One-round DP sufficient statistics at a site. Written to the suite's shipped-module rules.

Self-contained: standard library, numpy, scipy, torch and ``appfl`` only, so the source
can be sent to a partner's endpoint and run there unchanged.

WHAT THE SITE RECEIVES
----------------------
The coordinator's global parameters carry a feature basis learned from the NIST
benchmark's public split: per-SNP means, the indices of screened SNPs, principal-component
loadings and scales, plus the phenotype encoding. None of it depends on any site's data.

WHAT THE SITE SENDS
-------------------
Its genotypes are projected onto that basis, each record is clipped to unit norm, and the
site releases the upper triangle of Z'Z and all of Z'Y once, with Gaussian noise
calibrated by the analytic Gaussian mechanism for the site's own (epsilon, delta).
Adding or removing one record changes the release by at most sqrt(2) in L2 norm.

The site chooses epsilon and delta in its own train_configs: the privacy guarantee is
enforced where the data are, not by the coordinator.
"""

import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from appfl.algorithm.trainer.base_trainer import BaseTrainer  # noqa: E402
from scipy.stats import norm  # noqa: E402

SENSITIVITY = math.sqrt(2.0)


def analytic_gaussian_sigma(epsilon, delta, sensitivity):
    """Smallest sigma for an (epsilon, delta)-DP Gaussian mechanism (Balle & Wang, 2018)."""
    if math.isinf(epsilon):
        return 0.0

    def delta_of(sigma):
        a = sensitivity / (2 * sigma)
        b = epsilon * sigma / sensitivity
        return norm.cdf(a - b) - math.exp(epsilon) * norm.cdf(-a - b)

    lo, hi = 1e-6, 1.0
    while delta_of(hi) > delta:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if delta_of(mid) <= delta else (mid, hi)
    return hi


def _np(t):
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


class SiteDPMomentsTrainer(BaseTrainer):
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
        eps = self.train_configs.get("epsilon", "inf")
        self.epsilon = float("inf") if str(eps).lower() in ("inf", "none") else float(eps)
        self.delta = float(self.train_configs.get("delta", 1e-5))
        self.noise_seed = self.train_configs.get("noise_seed", None)
        self.basis = None
        self.release = {}
        self._has_run = False

    def load_parameters(self, params):
        if isinstance(params, dict) and "basis_mean" in params:
            self.basis = {k: _np(v) for k, v in params.items()}

    def get_parameters(self):
        return self.release

    def _transform(self, X):
        b = self.basis
        Xc = X - b["basis_mean"]
        parts = [Xc[:, b["basis_snp_idx"].astype(np.int64)] / 2.0]
        if b["basis_pcs"].shape[1]:
            parts.append(np.clip((Xc @ b["basis_pcs"]) / b["basis_pc_scale"], -1, 1))
        Z = np.hstack(parts) / float(b["basis_scale"])
        n = np.linalg.norm(Z, axis=1, keepdims=True)
        Z = Z / np.maximum(n, 1.0)
        c = float(b["basis_intercept"])
        return np.hstack([Z * math.sqrt(1 - c**2), np.full((len(Z), 1), c)])

    def _encode_y(self, y):
        b = self.basis
        if b["basis_classes"].size:
            return (y[:, None] == b["basis_classes"][None, :]).astype(np.float64)
        sd = float(b["basis_y_sd"])
        return np.clip((y - float(b["basis_y_mean"])) / sd, -3, 3)[:, None] / 3.0

    def train(self, **kwargs):
        if self._has_run:  # one exchange only; a second release would spend more budget
            return
        if self.basis is None:
            raise RuntimeError(f"{self.client_id}: no public basis received from the server")
        X, y = self.train_dataset.load()
        Z = self._transform(X.astype(np.float32))
        Y = self._encode_y(y.astype(np.float32).ravel())
        sigma = analytic_gaussian_sigma(self.epsilon, self.delta, SENSITIVITY)
        S = Z.T @ Z
        B = Z.T @ Y
        if sigma > 0:
            seed = None if self.noise_seed is None else int(self.noise_seed)
            rng = np.random.default_rng(seed)
            E = rng.normal(0, sigma, S.shape)
            S = S + np.triu(E) + np.triu(E, 1).T
            B = B + rng.normal(0, sigma, B.shape)
        self.release = {
            "S_upper": torch.tensor(S[np.triu_indices(len(S))]),
            "B": torch.tensor(B),
            "sigma": torch.tensor([sigma], dtype=torch.float64),
            "n": torch.tensor([len(Z)], dtype=torch.int64),
        }
        if self.logger is not None:
            self.logger.info(
                f"{self.client_id}: n={len(Z)} d={Z.shape[1]} epsilon={self.epsilon} "
                f"delta={self.delta} sigma={sigma:.4f}; released Z'Z (upper) and Z'Y once"
            )
        self._has_run = True
