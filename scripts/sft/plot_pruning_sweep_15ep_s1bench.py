"""Plot the 15-epoch promotion sweep on the s1-paper benchmark suite.

Reads the eval JSONs in eval_results/s1bench/ and writes three plot
variants to thesis_results/sft/pruning_sweep/ (the thirds-based 15ep
promotion sweep on s1K; sibling experiments live in pool59k/):

  - pruning_sweep_15ep_s1bench.png           (4 panels: MATH500 + AIME24 + GPQA + Avg)
  - pruning_sweep_15ep_s1bench_benches.png   (3 panels: MATH500 + AIME24 + GPQA)
  - pruning_sweep_15ep_s1bench_avg.png       (1 panel:  Avg only)

Plus pruning_sweep_15ep_s1bench.json with the aggregated raw numbers.

Structure (same across variants):
  - Per-cell bars for the strategy × position pairs, coloured by position
    (blue=top, orange=middle, green=bottom).
  - Three reference lines per panel:
      * untrained Qwen2.5-32B-Instruct (firebrick solid)
      * 3-sample random-baseline mean over sweep_random_{a,b,c} (gray dotted)
      * paper-faithful full_1k_5ep (black dashed)
  - Per-panel y-axis is zoomed to the visible data (clusters the bars rather
    than starting at 0). Bars are visually broken — interpret height
    *differences* across cells within a panel, not absolute height.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
S1BENCH_DIR = ROOT / "eval_results" / "s1bench"
RESULTS = ROOT / "thesis_results" / "s1" / "pruning_sweep" / "pruning_sweep_15ep_s1bench.json"
OUT_BASE = ROOT / "thesis_results" / "s1" / "pruning_sweep" / "pruning_sweep_15ep_s1bench.png"

POSITIONS = ["top", "middle", "bottom"]
POS_COLORS = {"top": "#4c72b0", "middle": "#e6c200", "bottom": "#c44e52"}
METRICS = [
    ("math500", "MATH500"),
    ("aime24", "AIME24"),
    ("gpqa", "GPQA Diamond"),
    ("avg", "Avg (MATH500+AIME24+GPQA)/3"),
]

STRATEGIES = [
    "air_eap",
    "air_retrieval",
    "base_logprob_mean",
    "base_loss",
    "ifd",
    "response_length",
    "skill_count",
    "skill_coverage",
]

# Display-name overrides — internal keys stay as eval-JSON tags, but the
# x-axis renders the publication-facing label. air_eap → air_reasoning
# since the EAP-IG-correctness variant didn't pan out and we're treating
# this as "the" AIR reasoning strategy.
STRATEGY_LABELS = {"air_eap": "air_reasoning"}

# Random baseline cells (3-sample disjoint partition of s1K), averaged.
RANDOM_TAGS = ["sweep_random_n333", "sweep_random_b_n333", "sweep_random_c_n334"]

SUPTITLE = "S1K promotion sweep (n=333, 15 epochs)"


def _load_results(tag: str) -> dict[str, float]:
    """Return {math500, aime24, gpqa, avg} for one cell."""
    path = S1BENCH_DIR / f"{tag}.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text()).get("results", {})
    out = {}
    for k in ("math500", "aime24", "gpqa"):
        v = raw.get(k, {}).get("accuracy")
        if v is not None:
            out[k] = float(v)
    if all(k in out for k in ("math500", "aime24", "gpqa")):
        out["avg"] = sum(out[k] for k in ("math500", "aime24", "gpqa")) / 3
    return out


def _aggregate() -> dict:
    rows = []
    for s in STRATEGIES:
        for p in POSITIONS:
            tag = f"sweep_{s}_{p}"
            r = _load_results(tag)
            if r:
                rows.append({"strategy": s, "position": p, **r})

    out = {
        "cells": rows,
        "random_samples": [_load_results(t) for t in RANDOM_TAGS],
        "full_1k_5ep": _load_results("full_1k_5ep"),
        "untrained": _load_results("baseline_untrained"),
    }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(out, indent=2))
    return out


def _avg_over(samples, key):
    vals = [s[key] for s in samples if key in s]
    return sum(vals) / len(vals) if vals else None


def _make_plot(metrics: list[tuple[str, str]], out_path: Path, data: dict) -> None:
    """Render a plot for the given metrics subset.

    Bar value labels and numeric values in baseline legend entries are only
    drawn on the single-panel Avg variant — on the multi-panel variants
    there are 24 bars per panel which makes per-bar text labels overlap.
    """
    rows = data["cells"]
    by_key = {(r["strategy"], r["position"]): r for r in rows}
    rand_samples = [r for r in data["random_samples"] if r]
    full = data.get("full_1k_5ep") or {}
    untr = data.get("untrained") or {}

    n = len(metrics)
    avg_only = (n == 1)
    fig, axes = plt.subplots(
        1, n,
        figsize=(max(5.5, 2.4 + 1.5 * len(STRATEGIES) * n / 3), 5),
        sharey=False, squeeze=False,
    )
    axes = axes[0]

    x = np.arange(len(STRATEGIES))
    width = 0.27

    for ax_idx, (ax, (metric, title)) in enumerate(zip(axes, metrics)):
        visible_values: list[float] = []
        for i, pos in enumerate(POSITIONS):
            vals: list[float] = []
            present: list[bool] = []
            for s in STRATEGIES:
                row = by_key.get((s, pos))
                if row is None or metric not in row:
                    vals.append(0.0)
                    present.append(False)
                else:
                    vals.append(row[metric])
                    present.append(True)
                    visible_values.append(row[metric])
            offset = (i - (len(POSITIONS) - 1) / 2) * width
            bars = ax.bar(x + offset, vals, width, label=pos, color=POS_COLORS[pos])
            if avg_only:
                for b, v, ok in zip(bars, vals, present):
                    if ok:
                        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}",
                                ha="center", va="bottom", fontsize=8)
                    else:
                        ax.text(b.get_x() + b.get_width() / 2, 0.5, "—",
                                ha="center", va="bottom", fontsize=8, color="#888")

        # Baseline labels: include numeric values only on the avg-only plot,
        # where the bars also carry numeric labels — keeps the avg variant
        # internally consistent. Multi-panel variants leave numbers off
        # because the values they'd show are correct for one panel only.
        def _baseline_label(name: str, v: float | None) -> str:
            return f"{name} ({v:.1f})" if (avg_only and v is not None) else name

        v_untr = untr.get(metric)
        if v_untr is not None:
            ax.axhline(v_untr, color="firebrick", linestyle="-", linewidth=1,
                       label=_baseline_label("untrained base", v_untr))
            visible_values.append(v_untr)
        v_rand = _avg_over(rand_samples, metric)
        if v_rand is not None:
            # Dash-dot (not dotted) to distinguish from the dotted gridlines.
            ax.axhline(v_rand, color="gray", linestyle="-.", linewidth=1.3,
                       label=_baseline_label("3-sample random mean", v_rand))
            visible_values.append(v_rand)
        v_full = full.get(metric)
        if v_full is not None:
            ax.axhline(v_full, color="black", linestyle="--", linewidth=1,
                       label=_baseline_label("full_1k_5ep paper recipe", v_full))
            visible_values.append(v_full)

        # Per-panel y-range zoomed to the visible data so per-cell differences
        # are readable. Bars are visually broken — interpret height
        # *differences* within a panel, not absolute height.
        if visible_values:
            lo, hi = min(visible_values), max(visible_values)
            span = hi - lo
            pad_lo = max(2, 0.08 * span)
            pad_hi = max(4, 0.18 * span)   # extra room for value labels
            ax.set_ylim(max(0, lo - pad_lo), min(100, hi + pad_hi))

        ax.set_xticks(x)
        ax.set_xticklabels(
            [STRATEGY_LABELS.get(s, s) for s in STRATEGIES],
            rotation=20, ha="right", fontsize=12,
        )
        ax.tick_params(axis="y", labelsize=11)
        # Bench name is already in the per-panel title; share the y-axis
        # *meaning* via one label on the leftmost panel only. (Each panel
        # still has its own y-range — auto-zoom from `visible_values`.)
        if ax_idx == 0:
            ax.set_ylabel("pass@1 accuracy (%)", fontsize=13)
        ax.set_title(title, fontsize=14)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=min(6, max(1, len(handles))), fontsize=12,
               bbox_to_anchor=(0.5, -0.05), frameon=False)
    fig.suptitle(SUPTITLE, y=1.02, fontsize=16)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Wrote {out_path}")


def main():
    data = _aggregate()
    # Three variants: all 4 panels, 3-bench (no Avg), Avg-only
    _make_plot(METRICS, OUT_BASE, data)
    _make_plot(METRICS[:-1], OUT_BASE.with_stem(OUT_BASE.stem + "_benches"), data)
    _make_plot(METRICS[-1:], OUT_BASE.with_stem(OUT_BASE.stem + "_avg"), data)


if __name__ == "__main__":
    main()
