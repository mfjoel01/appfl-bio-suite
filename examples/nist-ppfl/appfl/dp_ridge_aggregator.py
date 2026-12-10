"""Coordinator side of one-round DP sufficient statistics on the NIST PPFL benchmark.

Loaded locally by APPFL's ServerAgent (``aggregator_path``), never shipped, so it may
import the prototype module that sits next to this directory.

ROUND 0  ``get_parameters`` returns the public-data basis. Building it reads only the
         benchmark's public split, so it costs no privacy budget.
ROUND 1  ``aggregate`` sums the sites' noisy Z'Z and Z'Y, solves ridge regression with a
         penalty that covers the summed noise, and scores the global model.

The scoring uses the benchmark's test rows and holdout split, which a real federation's
coordinator would not hold. It is an evaluation harness for the benchmark, not part of
the protocol: nothing it reads is used to fit the model.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from appfl.algorithm.aggregator import BaseAggregator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prototype as proto  # noqa: E402


class DPRidgeAggregator(BaseAggregator):
    def __init__(self, model=None, aggregator_configs=None, logger=None):
        self.logger = logger
        cfg = dict(aggregator_configs or {})
        self.cfg = cfg
        self.task = proto.load_task(Path(cfg["data_dir"]), cfg["task"])
        self.basis = proto.fit_public_basis(self.task, int(cfg["n_snps"]), int(cfg["n_pcs"]))
        self.lam_unit = proto.pick_lambda(self.task, self.basis, [1e-3, 1e-2, 1e-1, 1, 10]) / (
            len(self.task.X_pub) // 2
        )
        self.out = Path(cfg["result_path"])
        self.global_state = self._basis_params()

    def _basis_params(self):
        b = self.basis
        t = lambda a, dt=torch.float64: torch.tensor(np.asarray(a), dtype=dt)  # noqa: E731
        return {
            "basis_mean": t(b.mean),
            "basis_snp_idx": t(b.snp_idx, torch.int64),
            "basis_pcs": t(b.pcs),
            "basis_pc_scale": t(b.pc_scale),
            "basis_scale": t([b.scale]),
            "basis_intercept": t([proto.INTERCEPT]),
            "basis_classes": t(b.classes if b.classes is not None else np.zeros(0)),
            "basis_y_mean": t([b.y_mean]),
            "basis_y_sd": t([b.y_sd]),
        }

    def get_parameters(self, **kwargs):
        return self.global_state

    def aggregate(self, local_models, **kwargs):
        started = time.time()
        sites = sorted(local_models)
        releases = [{k: v.numpy() for k, v in local_models[s].items()} for s in sites]
        B = sum(r["B"] for r in releases)
        d = B.shape[0]
        S = np.zeros((d, d))
        S[np.triu_indices(d)] = sum(r["S_upper"] for r in releases)
        S = S + np.triu(S, 1).T
        n_train = int(sum(int(r["n"][0]) for r in releases))
        sigma_total = math.sqrt(sum(float(r["sigma"][0]) ** 2 for r in releases))
        lam = self.lam_unit * n_train + float(
            self.cfg.get("noise_lambda", 1.0)
        ) * 2 * sigma_total * math.sqrt(d)
        W = proto.solve_ridge(S, B, lam)

        row = self._evaluate(W, n_train)
        row.update(
            method="fedstats",
            driver="appfl",
            epsilon=float(self.cfg["epsilon"]),
            rep=int(self.cfg.get("rep", 0)),
            sigma=float(releases[0]["sigma"][0]),
            sites=sites,
            upload_bytes_per_site=int(sum(np.asarray(v).nbytes for v in releases[0].values())),
        )
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.out.write_text(json.dumps(row, indent=2))
        if self.logger is not None:
            self.logger.info(
                f"aggregated {len(sites)} site releases (n={n_train}, d={d}, "
                f"sigma_total={sigma_total:.3f}) in {time.time() - started:.1f}s -> {self.out}"
            )
        self.global_state = {**self.global_state, "W": torch.tensor(W)}
        return self.global_state

    def _evaluate(self, W, n_train):
        task, basis = self.task, self.basis
        site_idx, test_idx, members, nonmembers = proto.evaluation_split(
            task, int(self.cfg["sites"]), int(self.cfg["seed"])
        )
        if n_train != sum(len(i) for i in site_idx):
            raise ValueError("site releases do not match the benchmark split they were cut from")
        rows = np.concatenate([test_idx, members])
        Z = basis.transform(task.X_tt[rows])
        Y = basis.encode_y(task.y_tt[rows])
        Zt, Yt = Z[: len(test_idx)], Y[: len(test_idx)]
        Zm, Ym = Z[len(test_idx) :], Y[len(test_idx) :]
        Zh = basis.transform(task.X_ho[nonmembers])
        Yh = basis.encode_y(task.y_ho[nonmembers])
        u = proto.utility(Zt @ W, Yt, task.classification)
        mia = proto.mia_loss_threshold(
            proto.per_record_loss(Zm @ W, Ym, False), proto.per_record_loss(Zh @ W, Yh, False)
        )
        return {**u, **{f"mia_{k}": v for k, v in mia.items()}}
