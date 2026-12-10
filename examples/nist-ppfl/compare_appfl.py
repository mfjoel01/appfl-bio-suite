#!/usr/bin/env python
"""Check that the APPFL runs reproduce the single-process prototype, run for run.

python compare_appfl.py <prototype results dir> <appfl results dir> SCC YLD
"""

import json
import sys
from pathlib import Path

METRICS = ("mia_auc", "mia_tpr_at_1pct_fpr", "mia_tpr_at_10pct_fpr")


def main():
    proto_dir, appfl_dir = Path(sys.argv[1]), Path(sys.argv[2])
    worst = {}
    for task in sys.argv[3:]:
        proto = json.loads((proto_dir / f"{task}.json").read_text())
        appfl = json.loads((appfl_dir / f"{task}.json").read_text())
        key = "accuracy" if proto["classification"] else "pearson_r"
        ref = {(r["method"], float(r["epsilon"]), r["rep"]): r for r in proto["runs"]}
        for row in sorted(appfl["runs"], key=lambda r: (r["method"], float(r["epsilon"]))):
            m, eps = row["method"], float(row["epsilon"])
            p = ref[(m, eps, row["rep"])]
            diff = max(abs(row[k] - p[k]) for k in (key, *METRICS))
            worst[m] = max(worst.get(m, 0.0), diff)
            print(
                f"{task} {m:8s} eps={eps:<5} rep={row['rep']}  {key}: appfl {row[key]:.6f} "
                f"prototype {p[key]:.6f}  max |diff| {diff:.1e}"
            )
    for m, w in worst.items():
        print(f"{m}: largest difference across runs and metrics {w:.1e}")
    return 0 if all(w < 1e-9 for w in worst.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
