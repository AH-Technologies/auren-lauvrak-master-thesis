#!/usr/bin/env python3
"""Plot the time-series eval results.

Reads `results/eval_timeseries/summary.parquet` and produces a grid of
plots: rows = dataset, cols = prompt variant. Each subplot shows greedy
accuracy and pass@1-avg curves for every model.

Run after the eval finishes (or iterate freely — this script never touches
the raw outputs):

    python scripts/rlvr/plot_eval_timeseries.py \
        --summary results/eval_timeseries/summary.parquet \
        --output results/eval_timeseries/plots
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATASETS = ("math500", "aime24", "gpqa")
VARIANTS = ("chat_suffix", "chat_plain", "bare")
METRICS = (
    ("acc_greedy", "Greedy accuracy"),
    ("pass1_avg", "Sample-avg pass@1 (avg over n)"),
    ("pass8", "Pass@8"),
)


def plot_grid(summary: pd.DataFrame, metric: str, title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(
        len(DATASETS), len(VARIANTS), figsize=(4.5 * len(VARIANTS), 3.6 * len(DATASETS)),
        sharex=True,
    )
    if len(DATASETS) == 1:
        axes = [axes]
    models = sorted(summary["model"].unique())
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color_for = {m: palette[i % len(palette)] for i, m in enumerate(models)}

    for r, ds in enumerate(DATASETS):
        for c, var in enumerate(VARIANTS):
            ax = axes[r][c] if len(DATASETS) > 1 else axes[c]
            sub = summary[(summary["dataset"] == ds) & (summary["variant"] == var)]
            for m in models:
                line = sub[sub["model"] == m].sort_values("step")
                if line.empty or line[metric].isna().all():
                    continue
                ax.plot(
                    line["step"], line[metric] * 100,
                    marker="o", label=m, color=color_for[m],
                )
            if r == 0:
                ax.set_title(var)
            if c == 0:
                ax.set_ylabel(f"{ds}\n{title} (%)")
            if r == len(DATASETS) - 1:
                ax.set_xlabel("training step")
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 100)

    # One legend at the bottom of the figure
    handles, labels = [], []
    for c in range(len(VARIANTS)):
        ax = axes[0][c] if len(DATASETS) > 1 else axes[c]
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4),
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, y=1.00, fontsize=14)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=140)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/eval_timeseries/summary.parquet", type=Path)
    ap.add_argument("--output", default="results/eval_timeseries/plots", type=Path)
    args = ap.parse_args()

    summary = pd.read_parquet(args.summary)
    print(f"Loaded {len(summary)} rows from {args.summary}")
    print(summary.to_string(index=False))

    for metric, title in METRICS:
        plot_grid(summary, metric, title, args.output / f"{metric}.png")


if __name__ == "__main__":
    main()
