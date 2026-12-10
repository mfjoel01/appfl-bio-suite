#!/usr/bin/env python
"""Utility and membership-inference exposure against epsilon, from prototype.py output."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"fedstats": "#257de0", "dpsgd": "#f47230"}
LABELS = {
    "fedstats": "One-round DP summaries (public-data basis), 1 round",
    "dpsgd": "DP-SGD FedAvg on all SNPs, 5 rounds",
}
SHORT = {"fedstats": "summaries", "dpsgd": "DP-SGD"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
UTILITY = {True: ("accuracy", "Test accuracy"), False: ("pearson_r", "Test Pearson r")}
TASK_NAMES = {"SCC": "Seed coat color (20 classes)", "YLD": "Yield (continuous)"}


def summarise(runs, method, key):
    rows = [r for r in runs if r["method"] == method]
    finite = sorted({float(r["epsilon"]) for r in rows if not math.isinf(float(r["epsilon"]))})
    mean = [np.mean([r[key] for r in rows if float(r["epsilon"]) == e]) for e in finite]
    sd = [np.std([r[key] for r in rows if float(r["epsilon"]) == e]) for e in finite]
    inf = [r[key] for r in rows if math.isinf(float(r["epsilon"]))]
    return np.array(finite), np.array(mean), np.array(sd), (float(np.mean(inf)) if inf else None)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10], labels=["0.5", "1", "2", "5", "10"])
    ax.minorticks_off()
    ax.set_xlabel("Privacy budget ε (δ = 1e-5), lower is more private", color=INK2, fontsize=9)


def panel(ax, res, key, ylabel, refs, label_no_dp=True):
    for method in ("fedstats", "dpsgd"):
        eps, mean, sd, inf = summarise(res["runs"], method, key)
        if not len(eps):
            continue
        c = COLORS[method]
        ax.fill_between(eps, mean - sd, mean + sd, color=c, alpha=0.15, linewidth=0)
        ax.plot(
            eps,
            mean,
            color=c,
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=LABELS[method],
        )
        if inf is not None:
            ax.axhline(inf, color=c, linewidth=1, linestyle=(0, (4, 3)))
            if label_no_dp:
                below = method == "dpsgd"
                left = below
                ax.annotate(
                    f"{SHORT[method]}, no DP",
                    (0.0 if left else 1.0, inf),
                    xycoords=("axes fraction", "data"),
                    xytext=(4 if left else -2, -10 if below else 3),
                    textcoords="offset points",
                    ha="left" if left else "right",
                    color=INK2,
                    fontsize=8,
                )
    for y, text, *rest in refs:
        below = bool(rest and rest[0])
        ax.axhline(y, color=INK2, linewidth=1, linestyle=(0, (1, 2)))
        ax.annotate(
            text,
            (1.0, y),
            xycoords=("axes fraction", "data"),
            xytext=(-2, -11 if below else 3),
            textcoords="offset points",
            ha="right",
            color=INK2,
            fontsize=8,
        )
    ax.set_ylabel(ylabel, color=INK, fontsize=10)
    style(ax)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    results = [json.loads(r.read_text()) for r in args.results]

    fig, axes = plt.subplots(len(results), 2, figsize=(11, 3.6 * len(results)), squeeze=False)
    for row, res in zip(axes, results, strict=True):
        key, ylabel = UTILITY[res["classification"]]
        refs = (
            [(res["majority_class_accuracy"], "majority class")]
            if res["classification"]
            else [(0.0, "no signal")]
        )
        panel(row[0], res, key, ylabel, refs)
        panel(
            row[1],
            res,
            "mia_auc",
            "Membership-inference AUC",
            [(0.5, "chance", True)],
            label_no_dp=False,
        )
        row[1].set_ylim(0.4, 1.0)
        title = TASK_NAMES.get(res["task"], res["task"])
        row[0].set_title(f"{title}: utility", loc="left", color=INK, fontsize=11)
        row[1].set_title(f"{title}: attack success", loc="left", color=INK, fontsize=11)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9, labelcolor=INK
    )
    r0 = results[0]
    fig.text(
        0.01,
        0.005,
        "NIST PPFL soybean benchmark (doi:10.18434/mds2-4229). "
        + ("Both methods run as APPFL federations, " if "appfl" in r0.get("driver", "") else "")
        + f"{r0['sites']} sites, 30% of records held for test. "
        "Dashed: same method without noise.\n"
        "Attack: loss threshold, training members vs an equal number of NIST holdout "
        "non-members. Bands: ±1 SD over 3 noise draws.",
        color=INK2,
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
