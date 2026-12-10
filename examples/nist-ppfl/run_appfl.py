#!/usr/bin/env python
"""Run both NIST PPFL benchmark methods as APPFL federations.

Uses the suite's serial driver, which runs APPFL's own ServerAgent and ClientAgent
objects (the same ones the Globus Compute driver runs across institutions), with every
site simulated in one process. For each task, privacy level and noise draw it runs:

  fedstats  One round. The server sends a public-data basis; each site releases one
            noisy Z'Z / Z'Y summary for its own (epsilon, delta); the server fits ridge.
  dpsgd     Five rounds of FedAvg. Each site trains a linear model on all SNPs with
            DP-SGD, with a noise multiplier it computes for its whole training plan.

Both methods use the same site shards, the same public information, the same test rows
and the same membership-inference samples. The NIST testbed's defaults are kept: 5
clients, seed 673, 30% of records for testing, delta = 1e-5.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prototype as proto  # noqa: E402

METHODS = {
    "fedstats": (
        "SiteDPMomentsTrainer",
        "site_trainer.py",
        "DPRidgeAggregator",
        "dp_ridge_aggregator.py",
    ),
    "dpsgd": (
        "SiteDPSGDTrainer",
        "site_dpsgd_trainer.py",
        "DPSGDFedAvgAggregator",
        "dpsgd_fedavg_aggregator.py",
    ),
}


def cut_shards(task, sites, seed, shard_root: Path) -> list[Path]:
    """One directory per site: its rows of the benchmark train split, in ascending order."""
    site_idx, _, _, _ = proto.evaluation_split(task, sites, seed)
    dirs = []
    for i, idx in enumerate(site_idx):
        d = shard_root / f"site-{i + 1}"
        dirs.append(d)
        idx = np.sort(idx)
        if (d / "phenotype.npy").exists() and len(np.load(d / "phenotype.npy")) == len(idx):
            continue
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "genotypes.npy", np.asarray(task.X_tt[idx], dtype=np.int8))
        np.save(d / "phenotype.npy", np.asarray(task.y_tt[idx], dtype=np.float32))
    return dirs


def write_configs(args, method, shard_dirs, eps, rep, run_dir: Path, classification):
    trainer, trainer_file, aggregator, aggregator_file = METHODS[method]
    eps_s = "inf" if math.isinf(eps) else f"{eps:g}"
    rounds = 1 if method == "fedstats" else args.rounds
    lr = args.lr if args.lr is not None else (16.0 if classification else 1.0)
    shared_train = {
        "trainer": trainer,
        "trainer_path": str(HERE / "appfl" / trainer_file),
        "device": "cpu",
        "delta": args.delta,
    }
    if method == "dpsgd":
        shared_train.update(
            rounds=rounds,
            local_epochs=args.local_epochs,
            lr=lr,
            batch=args.batch,
            clip=args.clip,
        )
    server = {
        "client_configs": {
            "train_configs": shared_train,
            "comm_configs": {"compressor_configs": {"enable_compression": False}},
        },
        "server_configs": {
            "num_clients": len(shard_dirs),
            "num_global_epochs": rounds,
            "scheduler": "SyncScheduler",
            "scheduler_kwargs": {"same_init_model": True},
            "aggregator": aggregator,
            "aggregator_path": str(HERE / "appfl" / aggregator_file),
            "aggregator_kwargs": {
                "data_dir": str(args.data_dir.resolve()),
                "task": args.task,
                "sites": args.sites,
                "seed": args.seed,
                "n_snps": args.n_snps,
                "n_pcs": args.n_pcs,
                "noise_lambda": args.noise_lambda,
                "rounds": rounds,
                "epsilon": eps_s,
                "rep": rep,
                "result_path": str(run_dir / "result.json"),
            },
            "device": "cpu",
            "logging_output_dirname": str(run_dir / "logs"),
            "logging_output_filename": "appfl_server",
        },
    }
    clients = []
    for i, d in enumerate(shard_dirs):
        train = {
            "epsilon": eps_s,
            "delta": args.delta,
            "logging_output_dirname": str(run_dir / "logs"),
            "logging_output_filename": f"appfl_{d.name}",
            # Fixed draws so every APPFL run can be checked against prototype.py. A real
            # site leaves these unset and draws fresh randomness.
            "noise_seed": (1000 * rep + i) if method == "fedstats" else (args.seed + rep),
            "site_index": i,
        }
        clients.append(
            {
                "client_id": d.name,
                "train_configs": train,
                "data_configs": {
                    "dataset_path": str(HERE / "appfl" / "site_dataset.py"),
                    "dataset_name": "get_dataset",
                    "dataset_kwargs": {"data_dir": str(d), "site_id": d.name},
                },
            }
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(server), run_dir / "server.yaml")
    OmegaConf.save(OmegaConf.create({"clients": clients}), run_dir / "clients.yaml")
    return run_dir / "server.yaml", run_dir / "clients.yaml"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--task", default="SCC")
    p.add_argument("--methods", nargs="+", default=["fedstats", "dpsgd"], choices=METHODS)
    p.add_argument("--out", type=Path, default=Path("local/output/nist-ppfl/appfl"))
    p.add_argument("--shards", type=Path, default=Path("local/data/nist-ppfl/sites"))
    p.add_argument("--sites", type=int, default=5)
    p.add_argument("--seed", type=int, default=673)
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--epsilons", nargs="+", default=["0.5", "1", "2", "5", "10", "inf"])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--n-snps", type=int, default=256)
    p.add_argument("--n-pcs", type=int, default=16)
    p.add_argument("--noise-lambda", type=float, default=1.0)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--clip", type=float, default=1.0)
    args = p.parse_args()

    from appfl_bio_suite.core.drivers import serial_driver

    task = proto.load_task(args.data_dir, args.task)
    shard_dirs = cut_shards(task, args.sites, args.seed, args.shards / args.task)
    site_idx, test_idx, members, _ = proto.evaluation_split(task, args.sites, args.seed)
    train_y = task.y_tt[np.concatenate(site_idx)]
    if task.classification:
        values, counts = np.unique(train_y, return_counts=True)
        majority = float((task.y_tt[test_idx] == values[counts.argmax()]).mean())
    else:
        majority = 0.0
    meta = {
        "task": args.task,
        "classification": bool(task.classification),
        "majority_class_accuracy": majority,
        "driver": "appfl serial (ServerAgent + ClientAgent)",
        "sites": args.sites,
        "n_train": int(len(train_y)),
        "n_test": int(len(test_idx)),
        "n_mia_each": int(len(members)),
        "delta": args.delta,
        "seed": args.seed,
    }
    classification = bool(task.classification)
    del task
    print(f"[{args.task}] {len(shard_dirs)} site shards under {args.shards / args.task}")

    out = args.out / f"{args.task}.json"
    rows = json.loads(out.read_text())["runs"] if out.exists() else []
    rerun = {(m, float(e)) for m in args.methods for e in args.epsilons}
    rows = [r for r in rows if (r["method"], float(r["epsilon"])) not in rerun]
    for method in args.methods:
        for eps in (float(e) for e in args.epsilons):
            # The one-round method is deterministic without noise; DP-SGD is not.
            for rep in range(1 if (math.isinf(eps) and method == "fedstats") else args.reps):
                run_dir = args.out / args.task / method / f"eps-{eps:g}" / f"rep-{rep}"
                server, clients = write_configs(
                    args, method, shard_dirs, eps, rep, run_dir, classification
                )
                code = serial_driver.main(
                    ["--server-config", str(server), "--client-config", str(clients)]
                )
                if code != 0:
                    raise SystemExit(f"APPFL run failed: {method} eps={eps} rep={rep}")
                row = json.loads((run_dir / "result.json").read_text())
                rows.append(row)
                key = "accuracy" if classification else "pearson_r"
                print(
                    f"  appfl {method:8s} eps={eps:>5} rep={rep}  {key}={row[key]:.4f}  "
                    f"mia_auc={row['mia_auc']:.4f}  upload={row['upload_bytes_per_site']} B",
                    flush=True,
                )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**meta, "runs": rows}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
