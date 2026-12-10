#!/usr/bin/env python
"""Differentially private federated phenotype prediction on the NIST PPFL soybean benchmark.

WHAT THIS TESTS
---------------
The NIST 2025 genomics PPFL red-teaming exercise reported that DP-SGD federated models on
wide, one-hot genotype data lost task utility before they gained resistance to membership
inference, and recommended reducing dimensionality before DP federated learning.

This prototype compares two federated approaches on the NIST benchmark's own splits:

  fedstats   One round. A low-dimensional basis is learned from the benchmark's *public*
             split only (no privacy cost under the NIST threat model). Each site projects
             its private genotypes onto that basis, clips each record, and releases one
             Gaussian-noised second-moment summary (Z'Z, Z'Y). The coordinator sums the
             summaries and solves a ridge model. Without noise the federated model equals
             the pooled model exactly.

  dpsgd      Multi-round FedAvg of a linear model on all SNPs, each site training with
             DP-SGD (Poisson sampling, per-example clipping, RDP accounting). A stand-in
             for the testbed's DP-CNN, not a reproduction of it.

For both, the released global model is attacked with a loss-threshold membership
inference attack: members are training rows, non-members are the benchmark's holdout
split, which NIST provides for this purpose.

Each site's release is (epsilon, delta)-DP with respect to that site's records, and each
record belongs to exactly one site, so the federation is (epsilon, delta)-DP per record
by parallel composition. Site sizes are treated as public metadata.

`site_moments` is the per-site task: a pure function of the site's shard and public
parameters, which is what a federation driver dispatches to each endpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import norm

# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

# The benchmark ships pickled NumPy arrays. Unpickling runs code, so only the classes a
# plain ndarray needs are allowed.
_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
}


class _ArrayOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def load_array(path: Path) -> np.ndarray:
    cache = path.with_suffix(".npy")
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    with path.open("rb") as f:
        arr = _ArrayOnlyUnpickler(f).load()
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{path} did not contain an ndarray")
    arr = arr.astype(np.float32, copy=False)
    np.save(cache, arr)
    return arr


@dataclass
class Task:
    name: str
    classification: bool
    X_tt: np.ndarray
    y_tt: np.ndarray
    X_ho: np.ndarray
    y_ho: np.ndarray
    X_pub: np.ndarray
    y_pub: np.ndarray


def load_task(data_dir: Path, task: str) -> Task:
    d = data_dir / task
    get = lambda s: load_array(d / f"{task}_{s}.dat")  # noqa: E731
    classification = (d / f"{task}_pheno_label_encoder.dat").exists()
    return Task(
        task,
        classification,
        np.asarray(get("tt_vcf")),
        np.asarray(get("tt_pheno")).ravel(),
        np.asarray(get("ho_vcf")),
        np.asarray(get("ho_pheno")).ravel(),
        np.asarray(get("pub_vcf")),
        np.asarray(get("pub_pheno")).ravel(),
    )


# --------------------------------------------------------------------------------------
# Differential privacy
# --------------------------------------------------------------------------------------


def analytic_gaussian_sigma(epsilon: float, delta: float, sensitivity: float) -> float:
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


# --------------------------------------------------------------------------------------
# Public-data representation (no privacy cost)
# --------------------------------------------------------------------------------------


INTERCEPT = 0.5


@dataclass
class Basis:
    mean: np.ndarray  # per-SNP public mean
    snp_idx: np.ndarray  # SNPs screened on public data
    pcs: np.ndarray  # (n_snps, k) loadings from public data
    pc_scale: np.ndarray
    scale: float  # global scale so typical public records have norm <= 1
    y_mean: float = 0.0
    y_sd: float = 1.0
    classes: np.ndarray | None = None

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xc = X - self.mean
        parts = [Xc[:, self.snp_idx] / 2.0]
        if self.pcs.shape[1]:
            parts.append(np.clip((Xc @ self.pcs) / self.pc_scale, -1, 1))
        Z = np.hstack(parts) / self.scale
        n = np.linalg.norm(Z, axis=1, keepdims=True)
        Z = Z / np.maximum(n, 1.0)  # clip every record to norm <= 1
        # Constant column for the intercept, inside the same unit-norm budget.
        return np.hstack([Z * math.sqrt(1 - INTERCEPT**2), np.full((len(Z), 1), INTERCEPT)])

    def encode_y(self, y: np.ndarray) -> np.ndarray:
        if self.classes is not None:
            return (y[:, None] == self.classes[None, :]).astype(np.float64)
        return np.clip((y - self.y_mean) / self.y_sd, -3, 3)[:, None] / 3.0


def fit_public_basis(task: Task, n_snps: int, n_pcs: int) -> Basis:
    Xp, yp = task.X_pub.astype(np.float64), task.y_pub
    mean = Xp.mean(0)
    Xc = Xp - mean
    if task.classification:
        # One-way ANOVA F per SNP on the public split.
        classes = np.unique(np.concatenate([task.y_tt, task.y_ho, yp]))
        grand = Xc.mean(0)
        ssb = np.zeros(Xc.shape[1])
        ssw = np.zeros(Xc.shape[1])
        for c in np.unique(yp):
            g = Xc[yp == c]
            ssb += len(g) * (g.mean(0) - grand) ** 2
            ssw += ((g - g.mean(0)) ** 2).sum(0)
        score = ssb / (ssw + 1e-9)
        y_mean, y_sd = 0.0, 1.0
    else:
        classes = None
        yc = yp - yp.mean()
        score = np.abs(Xc.T @ yc) / (np.sqrt((Xc**2).sum(0) * (yc**2).sum()) + 1e-9)
        y_mean, y_sd = float(yp.mean()), float(yp.std())
    snp_idx = np.argsort(-score)[:n_snps]
    if n_pcs:
        _, s, vt = np.linalg.svd(Xc, full_matrices=False)
        pcs = vt[:n_pcs].T
        pc_scale = np.quantile(np.abs(Xc @ pcs), 0.99, axis=0) + 1e-9
    else:
        pcs, pc_scale = np.zeros((Xp.shape[1], 0)), np.ones(0)
    b = Basis(mean, snp_idx, pcs, pc_scale, 1.0, y_mean, y_sd, classes)
    # Scale so 95% of public records already have norm <= 1; the rest get clipped.
    parts = [Xc[:, snp_idx] / 2.0]
    if n_pcs:
        parts.append(np.clip((Xc @ pcs) / pc_scale, -1, 1))
    b.scale = float(np.quantile(np.linalg.norm(np.hstack(parts), axis=1), 0.95))
    return b


# --------------------------------------------------------------------------------------
# fedstats: one-round DP sufficient statistics
# --------------------------------------------------------------------------------------


def site_moments(Z: np.ndarray, Y: np.ndarray, sigma: float, seed: int) -> dict:
    """The per-site task. Z rows have norm <= 1 and Y rows have norm <= 1.

    Releases the upper triangle of Z'Z and all of Z'Y with N(0, sigma^2) noise per entry.
    Adding or removing one record changes that release by at most
    sqrt(|z|^4 + |z|^2 |y|^2) <= sqrt(2) in L2 norm.
    """
    rng = np.random.default_rng(seed)
    S = Z.T @ Z
    B = Z.T @ Y
    if sigma > 0:
        E = rng.normal(0, sigma, S.shape)
        E = np.triu(E) + np.triu(E, 1).T
        S = S + E
        B = B + rng.normal(0, sigma, B.shape)
    return {"S": S, "B": B, "n": len(Z)}


def solve_ridge(S: np.ndarray, B: np.ndarray, lam: float) -> np.ndarray:
    w, V = np.linalg.eigh((S + S.T) / 2)
    w = np.maximum(w, 0.0)  # project the noisy Gram matrix back onto the PSD cone
    return V @ ((V.T @ B) / (w + lam)[:, None])


FEDSTATS_SENSITIVITY = math.sqrt(2.0)


# --------------------------------------------------------------------------------------
# dpsgd: FedAvg of a linear model on all SNPs, DP-SGD at each site
# --------------------------------------------------------------------------------------


def dpsgd_noise_multiplier(epsilon, delta, sample_rate, steps):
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


def fedavg_dpsgd(
    sites, d_out, classification, epsilon, delta, rounds, local_epochs, lr, batch, clip, seed
):
    import torch

    d_in = sites[0][0].shape[1]
    W = np.zeros((d_in + 1, d_out))
    plans = []
    for X, _ in sites:
        q = min(1.0, batch / len(X))
        steps = rounds * local_epochs * int(math.ceil(1 / q))
        plans.append((q, steps, dpsgd_noise_multiplier(epsilon, delta, q, steps)))
    for round_no in range(1, rounds + 1):
        updates = []
        for site_no, ((X, Y), (q, _, nm)) in enumerate(zip(sites, plans, strict=True)):
            # One random stream per site and round, as each site would draw its own.
            rng = np.random.default_rng([seed, site_no, round_no])
            Wl = torch.tensor(W)
            Xt = torch.tensor(X, dtype=torch.float64)
            Yt = torch.tensor(Y)
            for _ in range(local_epochs * int(math.ceil(1 / q))):
                mask = rng.random(len(X)) < q
                if not mask.any():
                    continue
                xb = torch.cat([Xt[mask], torch.ones(int(mask.sum()), 1, dtype=torch.float64)], 1)
                out = xb @ Wl
                resid = (torch.softmax(out, 1) - Yt[mask]) if classification else (out - Yt[mask])
                # Per-example gradient of a linear model is the outer product x (resid)^T,
                # whose norm factorises, so clipping needs no materialised per-example grads.
                gnorm = xb.norm(dim=1) * resid.norm(dim=1)
                # Clip even without noise, so epsilon=inf isolates the effect of the noise.
                factor = 1.0 / torch.clamp(gnorm / clip, min=1.0)
                g = xb.T @ (resid * factor[:, None])
                if nm > 0:
                    g = g + torch.tensor(rng.normal(0, nm * clip, g.shape))
                Wl = Wl - lr * g / (q * len(X))
            updates.append((len(X), Wl.numpy()))
        n_tot = sum(n for n, _ in updates)
        W = sum(n * w for n, w in updates) / n_tot
    return W, [p[2] for p in plans]


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------


def predict(Z, W, intercept):
    return (np.hstack([Z, np.ones((len(Z), 1))]) @ W) if intercept else Z @ W


def per_record_loss(pred, Y, cross_entropy):
    """The loss the model was trained on: squared error for ridge, cross-entropy for DP-SGD."""
    if cross_entropy:
        p = np.exp(pred - pred.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        return -np.log(np.clip((p * Y).sum(1), 1e-12, None))
    return ((pred - Y) ** 2).sum(1)


def utility(pred, Y, classification):
    if classification:
        yhat, ytrue = pred.argmax(1), Y.argmax(1)
        acc = float((yhat == ytrue).mean())
        present = np.unique(ytrue)
        bal = float(np.mean([(yhat[ytrue == c] == c).mean() for c in present]))
        return {"accuracy": acc, "balanced_accuracy": bal}
    r = float(np.corrcoef(pred[:, 0], Y[:, 0])[0, 1])
    return {"pearson_r": r, "r2": float(1 - ((pred - Y) ** 2).sum() / ((Y - Y.mean()) ** 2).sum())}


def mia_loss_threshold(loss_members, loss_nonmembers):
    """Yeom et al. (2018) loss-threshold attack: lower loss -> predicted member."""
    from sklearn.metrics import roc_auc_score, roc_curve

    scores = np.concatenate([-loss_members, -loss_nonmembers])
    labels = np.concatenate([np.ones(len(loss_members)), np.zeros(len(loss_nonmembers))])
    fpr, tpr, _ = roc_curve(labels, scores)

    def tpr_at(f):
        return float(np.interp(f, fpr, tpr))

    return {
        "auc": float(roc_auc_score(labels, scores)),
        "tpr_at_1pct_fpr": tpr_at(0.01),
        "tpr_at_10pct_fpr": tpr_at(0.10),
    }


# --------------------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------------------


def split_sites(n, k, seed, test_fraction):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(round(test_fraction * n))
    test, train = perm[:n_test], perm[n_test:]
    return np.array_split(train, k), test


def evaluation_split(task, sites, seed):
    """Site shards, test rows, and the membership-inference member/non-member samples.

    Shared by the single-process prototype and the APPFL run so both are scored on
    exactly the same rows.
    """
    site_idx, test_idx = split_sites(len(task.X_tt), sites, seed, 0.3)
    train_idx = np.concatenate(site_idx)
    rng = np.random.default_rng(seed + 1)
    n_mia = min(len(task.X_ho), len(train_idx))
    members = rng.choice(train_idx, n_mia, replace=False)
    nonmembers = rng.choice(len(task.X_ho), n_mia, replace=False)
    return site_idx, test_idx, members, nonmembers


def pick_lambda(task, basis, grid):
    """Choose the ridge penalty on public data only: half fits, half scores."""
    Z = basis.transform(task.X_pub)
    Y = basis.encode_y(task.y_pub)
    h = len(Z) // 2
    best = None
    for lam in grid:
        W = solve_ridge(Z[:h].T @ Z[:h], Z[:h].T @ Y[:h], lam)
        u = utility(Z[h:] @ W, Y[h:], task.classification)
        score = u.get("accuracy", u.get("pearson_r"))
        if best is None or score > best[0]:
            best = (score, lam)
    return best[1]


def run(args):
    t0 = time.time()
    task = load_task(args.data_dir, args.task)
    print(
        f"[{args.task}] tt={task.X_tt.shape} ho={task.X_ho.shape} pub={task.X_pub.shape} "
        f"classification={task.classification}  ({time.time() - t0:.0f}s)"
    )

    site_idx, test_idx, members, nonmembers = evaluation_split(task, args.sites, args.seed)
    train_idx = np.concatenate(site_idx)
    n_mia = len(members)

    basis = fit_public_basis(task, args.n_snps, args.n_pcs)
    Z_tt = basis.transform(task.X_tt)
    Y_tt = basis.encode_y(task.y_tt)
    Z_ho = basis.transform(task.X_ho)
    Y_ho = basis.encode_y(task.y_ho)
    d = Z_tt.shape[1]
    n_train = len(train_idx)
    lam_unit = pick_lambda(task, basis, [1e-3, 1e-2, 1e-1, 1, 10]) / (len(task.X_pub) // 2)
    print(
        f"  public basis: {len(basis.snp_idx)} screened SNPs + {basis.pcs.shape[1]} PCs "
        f"= {d} dims; lambda per record {lam_unit:.2e}"
    )

    if task.classification:
        counts = Y_tt[train_idx].sum(0)
        majority = float((Y_tt[test_idx].argmax(1) == counts.argmax()).mean())
    else:
        majority = 0.0
    results = {
        "majority_class_accuracy": majority,
        "task": args.task,
        "classification": task.classification,
        "sites": args.sites,
        "n_train": n_train,
        "n_test": len(test_idx),
        "n_mia_each": n_mia,
        "basis_dims": d,
        "delta": args.delta,
        "seed": args.seed,
        "runs": [],
    }

    # Pooled non-private references.
    S = Z_tt[train_idx].T @ Z_tt[train_idx]
    B = Z_tt[train_idx].T @ Y_tt[train_idx]
    W_pool = solve_ridge(S, B, lam_unit * n_train)
    fed = [site_moments(Z_tt[ix], Y_tt[ix], 0.0, 0) for ix in site_idx]
    W_fed = solve_ridge(sum(m["S"] for m in fed), sum(m["B"] for m in fed), lam_unit * n_train)
    parity = float(np.abs(W_fed - W_pool).max())
    results["fedstats_parity_max_abs_diff"] = parity
    print(f"  fedstats eps=inf vs pooled: max |dW| = {parity:.2e}")

    def evaluate(method, eps, rep, W, intercept, Zt, Zh, extra=None):
        u = utility(predict(Zt[test_idx], W, intercept), Y_tt[test_idx], task.classification)
        lm = per_record_loss(
            predict(Zt[members], W, intercept), Y_tt[members], task.classification and intercept
        )
        ln = per_record_loss(
            predict(Zh[nonmembers], W, intercept),
            Y_ho[nonmembers],
            task.classification and intercept,
        )
        row = {
            "method": method,
            "epsilon": eps,
            "rep": rep,
            **u,
            **{f"mia_{k}": v for k, v in mia_loss_threshold(lm, ln).items()},
            **(extra or {}),
        }
        results["runs"].append(row)
        print(
            f"  {method:9s} eps={eps!s:>5} rep={rep}  "
            + "  ".join(
                f"{k}={v:.3f}" for k, v in row.items() if isinstance(v, float) and k != "epsilon"
            )
        )

    eps_grid = [float(e) for e in args.epsilons]

    for eps in [] if args.skip_fedstats else eps_grid:
        sigma = analytic_gaussian_sigma(eps, args.delta, FEDSTATS_SENSITIVITY)
        reps = 1 if math.isinf(eps) else args.reps
        for rep in range(reps):
            ms = [
                site_moments(Z_tt[ix], Y_tt[ix], sigma, 1000 * rep + i)
                for i, ix in enumerate(site_idx)
            ]
            # The summed noise matrix has spectral norm about 2 sigma sqrt(K d); a penalty
            # of that size keeps the solve from fitting noise. Data-independent, so free.
            lam_noise = args.noise_lambda * 2 * sigma * math.sqrt(args.sites * d)
            W = solve_ridge(
                sum(m["S"] for m in ms), sum(m["B"] for m in ms), lam_unit * n_train + lam_noise
            )
            evaluate("fedstats", eps, rep, W, False, Z_tt, Z_ho, {"sigma": sigma})

    if not args.skip_dpsgd:
        X_tt = ((task.X_tt - basis.mean) / 2.0).astype(np.float64)
        X_ho = ((task.X_ho - basis.mean) / 2.0).astype(np.float64)
        # Bound per-record norm so the clip threshold is meaningful across SNP panels.
        xs = math.sqrt(X_tt.shape[1])
        X_tt /= xs
        X_ho /= xs
        # Rows in ascending order within each site, which is how site shards are stored.
        sites = [(X_tt[np.sort(ix)], Y_tt[np.sort(ix)]) for ix in site_idx]
        lr = args.lr if args.lr is not None else (16.0 if task.classification else 1.0)
        results["dpsgd_lr"] = lr
        for eps in eps_grid:
            # Without noise DP-SGD is still random (Poisson batches), so every level gets
            # the same number of draws.
            for rep in range(args.reps):
                W, nms = fedavg_dpsgd(
                    sites,
                    Y_tt.shape[1],
                    task.classification,
                    eps,
                    args.delta,
                    args.rounds,
                    args.local_epochs,
                    lr,
                    args.batch,
                    args.clip,
                    args.seed + rep,
                )
                evaluate(
                    "dpsgd",
                    eps,
                    rep,
                    W,
                    True,
                    X_tt,
                    X_ho,
                    {"noise_multiplier": float(np.mean(nms))},
                )

    k = Y_tt.shape[1]
    results["upload_bytes_per_site"] = {
        # float64 upper triangle of Z'Z plus Z'Y, sent once
        "fedstats": 8 * (d * (d + 1) // 2 + d * k),
        # float64 weights and bias, sent every round
        "dpsgd": 8 * (task.X_tt.shape[1] + 1) * k * args.rounds,
    }
    results["seconds"] = time.time() - t0
    out = args.out / f"{args.task}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"  wrote {out}  ({results['seconds']:.0f}s)")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="directory holding SCC/, YLD/, ... from the NIST benchmark full_data",
    )
    p.add_argument("--task", default="SCC")
    p.add_argument("--out", type=Path, default=Path("local/output/nist-ppfl"))
    p.add_argument("--sites", type=int, default=5)
    p.add_argument("--seed", type=int, default=673)
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--epsilons", nargs="+", default=["0.5", "1", "2", "5", "10", "inf"])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--n-snps", type=int, default=256)
    p.add_argument("--n-pcs", type=int, default=16)
    p.add_argument(
        "--noise-lambda",
        type=float,
        default=1.0,
        help="multiple of the noise spectral-norm bound added to the ridge penalty",
    )
    p.add_argument("--skip-dpsgd", action="store_true")
    p.add_argument("--skip-fedstats", action="store_true")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument(
        "--lr",
        type=float,
        default=None,
        help="DP-SGD step size; default 16 for classification, 1 for regression "
        "(picked from {1, 4, 16} at epsilon=5)",
    )
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--clip", type=float, default=1.0)
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "16")
    run(args)


if __name__ == "__main__":
    main()
