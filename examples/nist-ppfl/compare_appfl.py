#!/usr/bin/env python
"""Check that the APPFL runs reproduce the single-process prototype, run for run."""

import json
import sys
from pathlib import Path

proto_dir, appfl_dir = Path(sys.argv[1]), Path(sys.argv[2])
worst = 0.0
for task in sys.argv[3:]:
    proto = json.loads((proto_dir / f"{task}.json").read_text())
    appfl = json.loads((appfl_dir / f"{task}.json").read_text())
    key = "accuracy" if proto["classification"] else "pearson_r"
    ref = {(r["epsilon"], r["rep"]): r for r in proto["runs"] if r["method"] == "fedstats"}
    for row in appfl["runs"]:
        eps = float(row["epsilon"])
        p = ref[(eps, row["rep"])]
        diffs = {k: abs(row[k] - p[k]) for k in (key, "mia_auc", "mia_tpr_at_1pct_fpr")}
        worst = max(worst, *diffs.values())
        print(
            f"{task} eps={eps:<5} rep={row['rep']}  {key}: appfl {row[key]:.6f} "
            f"prototype {p[key]:.6f}  max |diff| {max(diffs.values()):.1e}"
        )
print(f"largest difference across all runs and metrics: {worst:.1e}")
