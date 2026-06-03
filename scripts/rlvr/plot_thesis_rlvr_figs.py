#!/usr/bin/env python3
"""Thesis-quality RLVR figures.

Produces (PDFs go to --output-dir, PNGs are made downstream by pdftoppm):

  - fig_headline_pass1.pdf       — pass@1 vs step, 4 models × 3 datasets × 2 suffix variants
  - fig_noent_probe_pass1.pdf    — pass@1 vs step, pi1/pi13 ± entropy bonus
  - fig_noent_probe_pass1_pi1.pdf — pass@1 vs step, pi1 ± entropy bonus only
  - fig_suffix_probe_pass1.pdf   — pass@1 vs step, pi1 (trained w/ vs w/o CoT suffix)
  - fig_entropy_probe.pdf        — response-token entropy vs step, pi1/pi13 ± entropy bonus
  - fig_entropy_probe_pi1.pdf    — response-token entropy vs step, pi1 variants

Column headers: "evaluated with CoT suffix" / "evaluated without CoT suffix".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]

MODEL_PI1          = "grpo_pi1_math500_lr_increased_multi_val"
MODEL_PI13         = "grpo_pi13_math500_v2_rerun2"
MODEL_PI1_NOENT    = "grpo_pi1_math500_v2_noent"
MODEL_PI13_NOENT   = "grpo_pi13_math500_v2_noent"
MODEL_PI1_NOSUFFIX = "grpo_pi1_nosuffix_math500_v2"
MODEL_DSR_128      = "grpo_dsr_128_math500_v2"
MODEL_DSR_FULL     = "grpo_dsr_full_math500_v2_run2"
MODEL_BASE         = "qwen2_5_math_1_5b_base"

# Entropy attribution dump labels (different naming than parquet)
ENT_LABELS = {
    "pi1":           "pi1",
    "pi13":          "pi13",
    "pi1_noent":     "pi1_noent",
    "pi13_noent":    "pi13_noent",
    "pi1_nosuffix":  "pi1_nosuffix",
}

DATASETS = [("math500", "MATH500"),
            ("aime24",  "AIME24"),
            ("gpqa",    "GPQA Diamond")]

SUFFIX_VARIANTS = [("chat_suffix", "Evaluated with CoT suffix"),
                   ("chat_plain",  "Evaluated without CoT suffix")]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ----------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------

def _series_for_model(summary: pd.DataFrame, model: str, dataset: str,
                       variant: str, metric: str = "pass1_avg"):
    """Return sorted (steps, values) for one model/dataset/variant. Prepends
    base-model value at step 0 if available."""
    sub = summary[(summary["model"] == model)
                  & (summary["dataset"] == dataset)
                  & (summary["variant"] == variant)].sort_values("step")
    base = summary[(summary["model"] == MODEL_BASE)
                   & (summary["dataset"] == dataset)
                   & (summary["variant"] == variant)]
    steps, vals = [], []
    if not base.empty and not pd.isna(base[metric].iloc[0]):
        steps.append(0)
        vals.append(float(base[metric].iloc[0]))
    for _, row in sub.iterrows():
        if pd.isna(row[metric]):
            continue
        steps.append(int(row["step"]))
        vals.append(float(row[metric]))
    return steps, vals


def _entropy_series(label: str, variant: str):
    """Return (steps, mean_response_entropy) for label/variant from
    entropy_attribution_v2 dumps. Steps 100..800."""
    base = PROJECT / "results/reasoning_head_analysis/identification_thesis/entropy"
    steps, vals = [], []
    for step in [100, 200, 300, 400, 500, 600, 700, 800]:
        d = base / f"{label}_step{step}_{variant}" / f"{label}_step{step}_{variant}_entropy_attribution_v2.json"
        if not d.exists():
            continue
        with open(d) as f:
            data = json.load(f)
        steps.append(step)
        vals.append(float(data["mean_response_entropy"]))
    return steps, vals


# ----------------------------------------------------------------------
# Plot 1: headline pass@1 (DSR-sub-128 removed)
# ----------------------------------------------------------------------

HEADLINE_MODELS = [
    (MODEL_PI1,      r"$\pi_1$",     "#d62728", "o"),
    (MODEL_PI13,     r"$\pi_{13}$",  "#e6a700", "s"),
    (MODEL_DSR_FULL, "DSR-sub-1.2k", "#2ca02c", "^"),
]


def plot_headline_pass1(summary: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(8.5, 9.0), sharex=True, sharey="row")
    ylims = [(0, 1.0), (0, 0.3), (0, 0.3)]
    for r, ((ds_key, ds_label), ylim) in enumerate(zip(DATASETS, ylims)):
        for c, (vkey, vlabel) in enumerate(SUFFIX_VARIANTS):
            ax = axes[r, c]
            for model, lbl, color, marker in HEADLINE_MODELS:
                steps, vals = _series_for_model(summary, model, ds_key, vkey)
                if not steps:
                    continue
                ax.plot(steps, vals, color=color, marker=marker,
                        markersize=4.5, linewidth=1.8, label=lbl)
            if r == 0:
                ax.set_title(vlabel, fontweight="bold")
            if r == len(DATASETS) - 1:
                ax.set_xlabel("Training step")
            if c == 0:
                ax.set_ylabel(f"{ds_label}\npass@1")
            ax.set_ylim(*ylim)
    handles = [plt.Line2D([], [], color=c, marker=m, linewidth=1.8, markersize=5, label=lbl)
               for _, lbl, c, m in HEADLINE_MODELS]
    fig.legend(handles=handles, loc="lower center", ncol=len(HEADLINE_MODELS),
               bbox_to_anchor=(0.5, -0.01), frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_headline_pass1_math500(summary: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), sharey=True)
    for c, (vkey, vlabel) in enumerate(SUFFIX_VARIANTS):
        ax = axes[c]
        for model, lbl, color, marker in HEADLINE_MODELS:
            steps, vals = _series_for_model(summary, model, "math500", vkey)
            if not steps:
                continue
            ax.plot(steps, vals, color=color, marker=marker,
                    markersize=4.5, linewidth=1.8, label=lbl)
        ax.set_title(vlabel, fontweight="bold")
        ax.set_xlabel("Training step")
        if c == 0:
            ax.set_ylabel("MATH500 pass@1")
        ax.set_ylim(0, 1.0)
    handles = [plt.Line2D([], [], color=c, marker=m, linewidth=1.8, markersize=5, label=lbl)
               for _, lbl, c, m in HEADLINE_MODELS]
    fig.legend(handles=handles, loc="lower center", ncol=len(HEADLINE_MODELS),
               bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


# ----------------------------------------------------------------------
# Plot 2: noent probe pass@1 (pi1/pi13 ± entropy)
# ----------------------------------------------------------------------

def _pass1_grid(summary: pd.DataFrame, lines, ylims, out_path: Path) -> None:
    """lines: list of (model, label, color, linestyle, marker)."""
    fig, axes = plt.subplots(3, 2, figsize=(8.5, 9.0), sharex=True, sharey="row")
    for r, ((ds_key, ds_label), ylim) in enumerate(zip(DATASETS, ylims)):
        for c, (vkey, vlabel) in enumerate(SUFFIX_VARIANTS):
            ax = axes[r, c]
            for model, lbl, color, ls, marker in lines:
                steps, vals = _series_for_model(summary, model, ds_key, vkey)
                if not steps:
                    continue
                ax.plot(steps, vals, color=color, marker=marker, linestyle=ls,
                        markersize=4.5, linewidth=1.8, label=lbl)
            if r == 0:
                ax.set_title(vlabel, fontweight="bold")
            if r == len(DATASETS) - 1:
                ax.set_xlabel("Training step")
            if c == 0:
                ax.set_ylabel(f"{ds_label}\npass@1")
            ax.set_ylim(*ylim)
    handles = [plt.Line2D([], [], color=c, marker=m, linestyle=ls,
                           linewidth=1.8, markersize=5, label=lbl)
               for _, lbl, c, ls, m in lines]
    fig.legend(handles=handles, loc="lower center", ncol=len(lines),
               bbox_to_anchor=(0.5, -0.01), frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def _pass1_math500(summary: pd.DataFrame, lines, out_path: Path) -> None:
    """Single-row MATH500-only variant. lines: (model, label, color, linestyle, marker)."""
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), sharey=True)
    for c, (vkey, vlabel) in enumerate(SUFFIX_VARIANTS):
        ax = axes[c]
        for model, lbl, color, ls, marker in lines:
            steps, vals = _series_for_model(summary, model, "math500", vkey)
            if not steps:
                continue
            ax.plot(steps, vals, color=color, marker=marker, linestyle=ls,
                    markersize=4.5, linewidth=1.8, label=lbl)
        ax.set_title(vlabel, fontweight="bold")
        ax.set_xlabel("Training step")
        if c == 0:
            ax.set_ylabel("MATH500 pass@1")
        ax.set_ylim(0, 1.0)
    handles = [plt.Line2D([], [], color=c, marker=m, linestyle=ls,
                           linewidth=1.8, markersize=5, label=lbl)
               for _, lbl, c, ls, m in lines]
    fig.legend(handles=handles, loc="lower center", ncol=len(lines),
               bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_noent_probe_pass1(summary: pd.DataFrame, out_path: Path) -> None:
    lines = [
        (MODEL_PI1,        r"$\pi_1$",                "#d62728", "-",  "o"),
        (MODEL_PI1_NOENT,  r"$\pi_1$ (no entropy)",   "#d62728", "--", "s"),
        (MODEL_PI13,       r"$\pi_{13}$",             "#2ca02c", "-",  "^"),
        (MODEL_PI13_NOENT, r"$\pi_{13}$ (no entropy)","#2ca02c", "--", "D"),
    ]
    _pass1_grid(summary, lines, [(0, 1.0), (0, 0.3), (0, 0.3)], out_path)


NOENT_PROBE_PI1_LINES = [
    (MODEL_PI1,       r"$\pi_1$",              "#d62728", "-", "o"),
    (MODEL_PI1_NOENT, r"$\pi_1$ (no entropy)", "#1f77b4", "-", "s"),
]

SUFFIX_PROBE_LINES = [
    (MODEL_PI1,          r"$\pi_1$",                 "#d62728", "-", "o"),
    (MODEL_PI1_NOSUFFIX, r"$\pi_1$ (no CoT suffix)", "#1f77b4", "-", "s"),
]


def plot_noent_probe_pass1_pi1(summary: pd.DataFrame, out_path: Path) -> None:
    _pass1_grid(summary, NOENT_PROBE_PI1_LINES, [(0, 1.0), (0, 0.3), (0, 0.3)], out_path)


def plot_noent_probe_pass1_pi1_math500(summary: pd.DataFrame, out_path: Path) -> None:
    _pass1_math500(summary, NOENT_PROBE_PI1_LINES, out_path)


def plot_suffix_probe_pass1(summary: pd.DataFrame, out_path: Path) -> None:
    _pass1_grid(summary, SUFFIX_PROBE_LINES, [(0, 1.0), (0, 0.3), (0, 0.3)], out_path)


def plot_suffix_probe_pass1_math500(summary: pd.DataFrame, out_path: Path) -> None:
    _pass1_math500(summary, SUFFIX_PROBE_LINES, out_path)


# ----------------------------------------------------------------------
# Plot 5/6: entropy probes
# ----------------------------------------------------------------------

def _entropy_grid(lines, out_path: Path) -> None:
    """lines: list of (ent_label, display_label, color, linestyle, marker).
    Left panel = chat_suffix, right = chat_plain. Per-panel y autoscale."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for c, (vkey, vlabel) in enumerate(SUFFIX_VARIANTS):
        ax = axes[c]
        for lbl_key, disp, color, ls, marker in lines:
            steps, vals = _entropy_series(lbl_key, vkey)
            if not steps:
                continue
            ax.plot(steps, vals, color=color, marker=marker, linestyle=ls,
                    markersize=4.5, linewidth=1.8, label=disp)
        ax.set_title(vlabel, fontweight="bold")
        ax.set_xlabel("Training step")
        ax.set_ylabel("Response-token entropy (nats)")
    handles = [plt.Line2D([], [], color=c, marker=m, linestyle=ls,
                           linewidth=1.8, markersize=5, label=lbl)
               for _, lbl, c, ls, m in lines]
    fig.legend(handles=handles, loc="lower center", ncol=len(lines),
               bbox_to_anchor=(0.5, -0.04), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_entropy_probe(out_path: Path) -> None:
    lines = [
        ("pi1",        r"$\pi_1$",                 "#d62728", "-",  "o"),
        ("pi1_noent",  r"$\pi_1$ (no entropy)",    "#d62728", "--", "s"),
        ("pi13",       r"$\pi_{13}$",              "#2ca02c", "-",  "^"),
        ("pi13_noent", r"$\pi_{13}$ (no entropy)", "#2ca02c", "--", "D"),
    ]
    _entropy_grid(lines, out_path)


def plot_entropy_probe_pi1(out_path: Path) -> None:
    lines = [
        ("pi1",          r"$\pi_1$",                 "#d62728", "-", "o"),
        ("pi1_noent",    r"$\pi_1$ (no entropy)",    "#1f77b4", "-", "s"),
        ("pi1_nosuffix", r"$\pi_1$ (no CoT suffix)", "#2ca02c", "-", "^"),
    ]
    _entropy_grid(lines, out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=PROJECT / "results/eval_timeseries/summary.parquet",
                    type=Path)
    ap.add_argument("--output-dir", default=PROJECT / "results/eval_timeseries/thesis",
                    type=Path)
    args = ap.parse_args()

    summary = pd.read_parquet(args.summary)

    plot_headline_pass1(summary, args.output_dir / "fig_headline_pass1.pdf")
    plot_headline_pass1_math500(summary, args.output_dir / "fig_headline_pass1_math500.pdf")
    plot_noent_probe_pass1(summary, args.output_dir / "fig_noent_probe_pass1.pdf")
    plot_noent_probe_pass1_pi1(summary, args.output_dir / "fig_noent_probe_pass1_pi1.pdf")
    plot_noent_probe_pass1_pi1_math500(summary, args.output_dir / "fig_noent_probe_pass1_pi1_math500.pdf")
    plot_suffix_probe_pass1(summary, args.output_dir / "fig_suffix_probe_pass1.pdf")
    plot_suffix_probe_pass1_math500(summary, args.output_dir / "fig_suffix_probe_pass1_math500.pdf")
    plot_entropy_probe(args.output_dir / "fig_entropy_probe.pdf")
    plot_entropy_probe_pi1(args.output_dir / "fig_entropy_probe_pi1.pdf")


if __name__ == "__main__":
    main()
