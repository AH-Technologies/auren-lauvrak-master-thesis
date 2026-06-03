#!/usr/bin/env python3
"""Thesis-quality heatmap of per-head entropy attribution.

Reads entropy_attribution_v2 JSONs for pi1 and dsr_full at step 800 and
emits a 1×2 panel: rows = layer, cols = head, colour = signed entropy
attribution (+ drove response-entropy up, − drove it down).

Each panel uses a TwoSlopeNorm centred at 0, with vmin = panel.min() and
vmax = panel.max(). That means within every panel the strongest positive
head is fully red and the strongest negative head is fully blue, so the
top heads in both directions are directly comparable across panels.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

ARMS = [
    ("results/reasoning_head_analysis/entropy_attribution/v2/"
     "pi1_step800_chat_suffix_entropy_attribution_v2.json",
     r"$\pi_1$ — step 800"),
    ("results/reasoning_head_analysis/entropy_attribution/v2/"
     "dsr_full_step800_chat_suffix_entropy_attribution_v2.json",
     "DSR-sub-1.2k — step 800"),
]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_head_grid(path: str):
    d = json.loads(Path(path).read_text())
    head_scores = d["head_scores"]
    n_layers = max(int(re.match(r"L(\d+)\.", k).group(1)) for k in head_scores) + 1
    n_heads = max(int(re.match(r"L\d+\.H(\d+)", k).group(1)) for k in head_scores) + 1
    H = np.zeros((n_layers, n_heads), dtype=float)
    for k, v in head_scores.items():
        m = re.match(r"L(\d+)\.H(\d+)", k)
        H[int(m.group(1)), int(m.group(2))] = v
    return {
        "H": H,
        "mean_H": d["mean_response_entropy"],
        "n_prompts": d["n_prompts"],
        "variant": d.get("prompt_variant", "chat_suffix"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-pdf", default="results/eval_timeseries/thesis/"
                    "fig_entropy_heads_pi1_vs_dsr.pdf", type=Path)
    args = ap.parse_args()

    panels = [(load_head_grid(p), label) for p, label in ARMS]

    # Layout: each panel paired with its own colorbar between/after it.
    # Numbers go above (+vmax) and below (−vmax) each colorbar to dodge
    # crowding the adjacent heatmap.
    #   [ax_left=pi1]  [cax_left]  [ax_right=dsr_full]  [cax_right]
    fig = plt.figure(figsize=(7.5, 6.4))
    gs = fig.add_gridspec(
        1, 4,
        width_ratios=[1.0, 0.05, 1.0, 0.05],
        wspace=0.30,
        left=0.10, right=0.94, top=0.82, bottom=0.09,
    )
    ax_left   = fig.add_subplot(gs[0, 0])
    cax_left  = fig.add_subplot(gs[0, 1])
    ax_right  = fig.add_subplot(gs[0, 2], sharey=ax_left)
    cax_right = fig.add_subplot(gs[0, 3])
    axes = [(ax_left, cax_left), (ax_right, cax_right)]

    for (ax, cax), (panel, label) in zip(axes, panels):
        H = panel["H"]
        # Symmetric scale per panel: vmax = max(|H|). SymLogNorm makes the
        # log scale outside a small linear band near 0, so mid-range cells
        # get visible colour while the symmetric extremes still saturate.
        vmax = float(np.abs(H).max())
        linthresh = vmax * 0.05
        norm = mcolors.SymLogNorm(linthresh=linthresh, linscale=0.5,
                                  vmin=-vmax, vmax=vmax, base=10)
        im = ax.imshow(H, cmap="RdBu_r", norm=norm,
                       aspect="auto", interpolation="nearest")
        ax.set_title(label, fontweight="bold", pad=6)
        ax.set_xlabel("Head")
        ax.set_ylabel("Layer" if ax is ax_left else "")
        ax.set_xticks(np.arange(H.shape[1]))
        ax.set_yticks(np.arange(0, H.shape[0], 2))

        # Minor ticks → thin gridlines between cells.
        ax.set_xticks(np.arange(H.shape[1]) - 0.5, minor=True)
        ax.set_yticks(np.arange(H.shape[0]) - 0.5, minor=True)
        ax.grid(which="minor", color="#888888", linewidth=0.3, alpha=0.6)
        ax.tick_params(which="minor", length=0)

        fig.colorbar(im, cax=cax)
        # Labels above (+vmax) and below (−vmax) the colorbar so they don't
        # spill into the adjacent heatmap panel.
        prec = max(2, int(np.ceil(-np.log10(vmax))) + 1)
        cax.set_yticks([])
        cax.text(0.5, 1.015, f"+{vmax:.{prec}f}", transform=cax.transAxes,
                 ha="center", va="bottom", fontsize=8)
        cax.text(0.5, -0.015, f"−{vmax:.{prec}f}", transform=cax.transAxes,
                 ha="center", va="top", fontsize=8)

    plt.setp(axes[1][0].get_yticklabels(), visible=False)

    fig.suptitle("Per-head entropy attribution",
                 fontsize=12, fontweight="bold", y=0.94)
    args.output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {args.output_pdf}")


if __name__ == "__main__":
    main()
