#!/usr/bin/env python
"""Run the one-round DP summary method through APPFL on the NIST PPFL benchmark.

Uses the suite's serial driver, which drives APPFL's real ServerAgent and ClientAgent
objects (the same ones the Globus Compute driver runs remotely), with every site in one
process. Per epsilon and noise draw:

  1. the server's aggregator builds the public-data basis and sends it as the initial
     global parameters,
  2. each ClientAgent loads only its own shard, projects it, and releases one noisy
     Z'Z / Z'Y summary for its own (epsilon, delta),
  3. the aggregator sums the releases, solves the ridge model, and scores it.

Site shards are cut once from the benchmark's train/test split with the same seed as
prototype.py, so the two can be compared run for run.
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


def cut_shards(task, sites, seed, shard_root: Path) -> list[Path]:
    site_idx, _, _, _ = proto.evaluation_split(task, sites, seed)
    dirs = []
    for i, idx in enumerate(site_idx):
        d = shard_root / f"site-{i + 1}"
        dirs.append(d)
        if (d / "phenotype.npy").exists() and len(np.load(d / "phenotype.npy")) == len(idx):
            continue
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "genotypes.npy", np.asarray(task.X_tt[np.sort(idx)], dtype=np.int8))
        np.save(d / "phenotype.npy", np.asarray(task.y_tt[np.sort(idx)], dtype=np.float32))
    return dirs


def write_configs(args, shard_dirs, eps, rep, run_dir: Path):
    eps_s = "inf" if math.isinf(eps) else f"{eps:g}"
    server = {
        "client_configs": {
            "train_configs": {
                "trainer": "SiteDPMomentsTrainer",
                "trainer_path": str(HERE / "appfl" / "site_trainer.py"),
                "device": "cpu",
                "delta": args.delta,
            },
            "comm_configs": {"compressor_configs": {"enable_compression": False}},
        },
        "server_configs": {
            "num_clients": len(shard_dirs),
            "num_global_epochs": 1,
            "scheduler": "SyncScheduler",
            "scheduler_kwargs": {"same_init_model": True},
            "aggregator": "DPRidgeAggregator",
            "aggregator_path": str(HERE / "appfl" / "dp_ridge_aggregator.py"),
            "aggregator_kwargs": {
                "data_dir": str(args.data_dir.resolve()),
                "task": args.task,
                "sites": args.sites,
                "seed": args.seed,
                "n_snps": args.n_snps,
                "n_pcs": args.n_pcs,
                "noise_lambda": args.noise_lambda,
                "epsilon": eps_s,
                "rep": rep,
                "result_path": str(run_dir / "result.json"),
            },
            "device": "cpu",
            "logging_output_dirname": str(run_dir / "logs"),
            "logging_output_filename": "appfl_server",
        },
    }
    clients = {
        "clients": [
            {
                "client_id": d.name,
                "train_configs": {
                    "epsilon": eps_s,
                    "delta": args.delta,
                    # Matches prototype.py's draw so the two runs are comparable. A real
                    # site would leave this unset and draw fresh randomness.
                    "noise_seed": 1000 * rep + i,
                    "logging_output_dirname": str(run_dir / "logs"),
                    "logging_output_filename": f"appfl_{d.name}",
                },
                "data_configs": {
                    "dataset_path": str(HERE / "appfl" / "site_dataset.py"),
                    "dataset_name": "get_dataset",
                    "dataset_kwargs": {"data_dir": str(d), "site_id": d.name},
                },
            }
            for i, d in enumerate(shard_dirs)
        ]
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(server), run_dir / "server.yaml")
    OmegaConf.save(OmegaConf.create(clients), run_dir / "clients.yaml")
    return run_dir / "server.yaml", run_dir / "clients.yaml"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--task", default="SCC")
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
    args = p.parse_args()

    from appfl_bio_suite.core.drivers import serial_driver

    task = proto.load_task(args.data_dir, args.task)
    shard_dirs = cut_shards(task, args.sites, args.seed, args.shards / args.task)
    del task
    print(f"[{args.task}] {len(shard_dirs)} site shards under {args.shards / args.task}")

    rows = []
    for eps in (float(e) for e in args.epsilons):
        for rep in range(1 if math.isinf(eps) else args.reps):
            run_dir = args.out / args.task / f"eps-{eps:g}" / f"rep-{rep}"
            server, clients = write_configs(args, shard_dirs, eps, rep, run_dir)
            code = serial_driver.main(
                ["--server-config", str(server), "--client-config", str(clients)]
            )
            if code != 0:
                raise SystemExit(f"APPFL run failed for eps={eps} rep={rep}")
            row = json.loads((run_dir / "result.json").read_text())
            rows.append(row)
            key = "accuracy" if "accuracy" in row else "pearson_r"
            print(
                f"  appfl eps={eps:>5} rep={rep}  {key}={row[key]:.4f}  "
                f"mia_auc={row['mia_auc']:.4f}  upload={row['upload_bytes_per_site']} B"
            )

    out = args.out / f"{args.task}.json"
    out.write_text(json.dumps({"task": args.task, "runs": rows}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
