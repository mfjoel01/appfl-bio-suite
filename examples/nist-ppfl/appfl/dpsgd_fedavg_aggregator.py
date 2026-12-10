"""Coordinator side of multi-round DP-SGD FedAvg on the NIST PPFL benchmark.

Loaded locally by APPFL's ServerAgent (``aggregator_path``), never shipped.

ROUND 0    ``get_parameters`` returns the public-data statistics (per-SNP means and the
           phenotype encoding) and zero initial weights. Same public basis object as the
           one-round method, so both methods start from identical public information.
ROUND 1..R ``aggregate`` averages the sites' weights, weighted by sample count (FedAvg).
           After the last round it scores the global model with the same test rows and
           the same membership-inference samples as the one-round method.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

# APPFL loads aggregators by file path, so this directory is not importable by default.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dp_ridge_aggregator import DPRidgeAggregator, proto  # noqa: E402


class DPSGDFedAvgAggregator(DPRidgeAggregator):
    def __init__(self, model=None, aggregator_configs=None, logger=None):
        super().__init__(model=model, aggregator_configs=aggregator_configs, logger=logger)
        self.rounds = int(self.cfg["rounds"])
        self.round = 0
        self.upload_bytes = 0
        d_in = self.task.X_tt.shape[1] + 1
        d_out = len(self.basis.classes) if self.task.classification else 1
        self.global_state = {
            **self._basis_params(),
            "W": torch.zeros(d_in, d_out, dtype=torch.float64),
        }

    def aggregate(self, local_models, **kwargs):
        started = time.time()
        self.round += 1
        sites = sorted(local_models)
        updates = [(int(local_models[s]["n"][0]), local_models[s]["W"].numpy()) for s in sites]
        self.upload_bytes += sum(np.asarray(v).nbytes for v in local_models[sites[0]].values())
        n_tot = sum(n for n, _ in updates)
        W = sum(n * w for n, w in updates) / n_tot
        if self.logger is not None:
            self.logger.info(
                f"FedAvg round {self.round}/{self.rounds} over {len(sites)} sites "
                f"(n={n_tot}) in {time.time() - started:.1f}s"
            )
        if self.round == self.rounds:
            row = self._evaluate_linear(W, n_tot)
            row.update(
                method="dpsgd",
                driver="appfl",
                epsilon=float(self.cfg["epsilon"]),
                rep=int(self.cfg.get("rep", 0)),
                noise_multiplier=float(
                    np.mean([float(local_models[s]["noise_multiplier"][0]) for s in sites])
                ),
                sites=sites,
                rounds=self.rounds,
                upload_bytes_per_site=int(self.upload_bytes),
            )
            self.out.parent.mkdir(parents=True, exist_ok=True)
            self.out.write_text(json.dumps(row, indent=2))
        self.global_state = {"W": torch.tensor(W)}
        return self.global_state

    def _evaluate_linear(self, W, n_train):
        task, basis = self.task, self.basis
        site_idx, test_idx, members, nonmembers = proto.evaluation_split(
            task, int(self.cfg["sites"]), int(self.cfg["seed"])
        )
        if n_train != sum(len(i) for i in site_idx):
            raise ValueError("site updates do not match the benchmark split they were cut from")
        scale = math.sqrt(task.X_tt.shape[1])

        def features(X):
            Xf = ((X - basis.mean) / 2.0).astype(np.float64)
            Xf /= scale
            return np.hstack([Xf, np.ones((len(Xf), 1))])

        Xt, Yt = features(task.X_tt[test_idx]), basis.encode_y(task.y_tt[test_idx])
        Xm, Ym = features(task.X_tt[members]), basis.encode_y(task.y_tt[members])
        Xh, Yh = features(task.X_ho[nonmembers]), basis.encode_y(task.y_ho[nonmembers])
        u = proto.utility(Xt @ W, Yt, task.classification)
        ce = task.classification
        mia = proto.mia_loss_threshold(
            proto.per_record_loss(Xm @ W, Ym, ce), proto.per_record_loss(Xh @ W, Yh, ce)
        )
        return {**u, **{f"mia_{k}": v for k, v in mia.items()}}
