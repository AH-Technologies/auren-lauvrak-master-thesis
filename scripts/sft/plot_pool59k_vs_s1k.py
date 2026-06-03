"""Pool59K selection-training results vs s1K baseline on the s1-paper benchmark suite.

Plots pool59k top_k cells across 4 strategies (air_eap, ifd, air_retrieval,
base_loss) in both directions, against:
  - the paper-recipe full s1K × 5ep (the winning baseline)
  - the untrained Qwen2.5-32B-Instruct base model (lower bound)

Outputs three plot variants to thesis_results/sft/pool59k/:
  - pool59k_vs_s1k.png            (4 panels: MATH500 + AIME24 + GPQA + Avg)
  - pool59k_vs_s1k_benches.png    (3 panels: MATH500 + AIME24 + GPQA)
  - pool59k_vs_s1k_avg.png        (1 panel:  Avg only)

Plus pool59k_vs_s1k.json with the raw aggregated numbers.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
S1BENCH = ROOT / "eval_results" / "s1bench"
# `thesis_results/` is the curated-final-plots dir (tracked in git, unlike
# `results/` which is the gitignored working-artifacts dir).
OUT_BASE = ROOT / "thesis_results" / "s1" / "pool59k" / "pool59k_vs_s1k.png"
OUT_JSON = ROOT / "thesis_results" / "s1" / "pool59k" / "pool59k_vs_s1k.json"

METRICS = [
    ("math500", "MATH500"),
    ("aime24", "AIME24"),
    ("gpqa", "GPQA Diamond"),
    ("avg", "Avg (MATH500+AIME24+GPQA)/3"),
]

STRATEGIES = ("air_eap", "ifd", "air_retrieval", "base_loss")
DIRECTIONS = ("top", "bottom")
MODE = "top_k"

# Display-name overrides — internal keys match eval-JSON tags, but the
# x-axis renders the publication-facing label. air_eap → air_reasoning
# since the EAP-IG-correctness variant didn't pan out and we're treating
# this as "the" AIR reasoning strategy.
STRATEGY_LABELS = {"air_eap": "air_reasoning"}
DIRECTION_COLOR = {"top": "#4c72b0", "bottom": "#c44e52"}  # blue / red

SUPTITLE = "Pool59K top_k selection strategies vs s1K baseline"


def load_result(tag):
    p = S1BENCH / f"{tag}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text()).get("results", {})
    out = {k: r.get(k, {}).get("accuracy") for k in ("math500", "aime24", "gpqa")}
    if all(v is not None for v in out.values()):
        out["avg"] = sum(out.values()) / 3
    return out


def _make_plot(metrics, out_path, cells, paper_baseline, untrained):
    """Render a plot for the given metrics subset.

    Numeric values in baseline legend entries are only included on the
    single-panel Avg variant — on multi-panel variants the legend is
    shared across panels, so a single embedded number would be accurate
    on only one of them and misleading on the rest.
    """
    n = len(metrics)
    avg_only = (n == 1)
    fig, axes = plt.subplots(
        1, n, figsize=(max(5.5, 4 * n), 5),
        sharey=False, squeeze=False,
    )
    axes = axes[0]

    x = np.arange(len(STRATEGIES))
    width = 0.42

    for ax_idx, (ax, (metric, title)) in enumerate(zip(axes, metrics)):
        visible_values = []
        for i, direc in enumerate(DIRECTIONS):
            vals, present = [], []
            for s in STRATEGIES:
                row = cells[(s, direc)]
                if row is None or metric not in row:
                    vals.append(0.0); present.append(False)
                else:
                    vals.append(row[metric]); present.append(True)
                    visible_values.append(row[metric])
            offset = (i - (len(DIRECTIONS) - 1) / 2) * width
            bars = ax.bar(
                x + offset, vals, width,
                label=direc, color=DIRECTION_COLOR[direc],
            )
            for b, v, ok in zip(bars, vals, present):
                if ok:
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}",
                            ha="center", va="bottom", fontsize=8)
                else:
                    ax.text(b.get_x() + b.get_width() / 2, 1.0, "—",
                            ha="center", va="bottom", fontsize=8, color="#888")

        # Reference horizontal lines. Include the numeric value in the
        # legend label only on the avg-only variant — multi-panel legends
        # are shared and a single embedded number would be misleading.
        def _baseline_label(name: str, v: float | None) -> str:
            return f"{name} ({v:.1f})" if (avg_only and v is not None) else name

        if paper_baseline and metric in paper_baseline:
            v = paper_baseline[metric]
            ax.axhline(v, color="black", linestyle="--", linewidth=1.2,
                       label=_baseline_label("full s1K × 5ep paper", v))
            visible_values.append(v)
        if untrained and metric in untrained:
            v = untrained[metric]
            ax.axhline(v, color="firebrick", linestyle="-", linewidth=1,
                       label=_baseline_label("untrained base", v))
            visible_values.append(v)

        # Per-panel y-range zoomed to the visible data (cluster the bars).
        if visible_values:
            lo, hi = min(visible_values), max(visible_values)
            span = hi - lo
            pad_lo = max(2, 0.08 * span)
            pad_hi = max(4, 0.18 * span)   # room for value labels
            ax.set_ylim(max(0, lo - pad_lo), min(100, hi + pad_hi))

        ax.set_xticks(x)
        ax.set_xticklabels(
            [STRATEGY_LABELS.get(s, s) for s in STRATEGIES],
            fontsize=12,
        )
        ax.tick_params(axis="y", labelsize=11)
        # Bench name is already in the per-panel title; share the y-axis
        # *meaning* via one label on the leftmost panel only.
        if ax_idx == 0:
            ax.set_ylabel("pass@1 accuracy (%)", fontsize=13)
        ax.set_title(title, fontsize=14)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=min(5, max(1, len(handles))), fontsize=12,
               bbox_to_anchor=(0.5, -0.04), frameon=False)
    fig.suptitle(SUPTITLE, y=1.02, fontsize=16)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Wrote {out_path}")


def main():
    cells = {}
    for strat in STRATEGIES:
        for direc in DIRECTIONS:
            cells[(strat, direc)] = load_result(f"pool59k_{MODE}_{strat}_{direc}")

    paper_baseline = load_result("full_1k_5ep")
    untrained = load_result("baseline_untrained")

    _make_plot(METRICS, OUT_BASE, cells, paper_baseline, untrained)
    _make_plot(METRICS[:-1], OUT_BASE.with_stem(OUT_BASE.stem + "_benches"),
               cells, paper_baseline, untrained)
    _make_plot(METRICS[-1:], OUT_BASE.with_stem(OUT_BASE.stem + "_avg"),
               cells, paper_baseline, untrained)

    OUT_JSON.write_text(json.dumps({
        "cells": {f"{s}|{d}": cells[(s, d)] for (s, d) in cells},
        "paper_baseline": paper_baseline,
        "untrained": untrained,
    }, indent=2))
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
