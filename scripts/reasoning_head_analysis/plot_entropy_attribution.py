"""Render a per-(layer, head) heatmap of entropy-attribution scores from one
or more entropy_attribution.py JSON outputs. If multiple JSON files are
given, also render a per-checkpoint side-by-side comparison.

Usage:
  python scripts/reasoning_head_analysis/plot_entropy_attribution.py \\
      --in results/.../entropy_attribution/pi13_step700_entropy_attribution.json \\
      --in results/.../entropy_attribution/pi1_step800_entropy_attribution.json \\
      --output results/.../entropy_attribution/comparison.png
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["text.parse_math"] = False


def load(path):
    with open(path) as f:
        d = json.load(f)
    head_scores = d["head_scores"]
    n_layers = max(int(re.match(r"L(\d+)\.", k).group(1)) for k in head_scores) + 1
    n_heads = max(int(re.match(r"L\d+\.H(\d+)", k).group(1)) for k in head_scores) + 1
    H = np.zeros((n_layers, n_heads))
    for k, v in head_scores.items():
        m = re.match(r"L(\d+)\.H(\d+)", k)
        L, h = int(m.group(1)), int(m.group(2))
        H[L, h] = v
    mlp = np.zeros(n_layers)
    for k, v in d.get("mlp_scores", {}).items():
        m = re.match(r"L(\d+)\.MLP", k)
        if m:
            mlp[int(m.group(1))] = v
    return {
        "label": d["label"],
        "head_scores": H,
        "mlp_scores": mlp,
        "mean_entropy": d["mean_entropy_at_last_position"],
        "n_prompts": d["n_prompts"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inputs", action="append", required=True,
                   help="entropy_attribution JSON (repeatable)")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    panels = [load(path) for path in args.inputs]

    # Use a symmetric color scale around 0 (positive = drove H up; negative = down)
    vmax = max(np.abs(p["head_scores"]).max() for p in panels)

    n = len(panels)
    fig, axes = plt.subplots(2, n, figsize=(5 * n + 1, 11),
                             gridspec_kw={"height_ratios": [4, 1]},
                             squeeze=False)

    for i, panel in enumerate(panels):
        ax = axes[0][i]
        im = ax.imshow(panel["head_scores"], cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       aspect="auto", interpolation="nearest")
        ax.set_title(f"{panel['label']}\nmean H = {panel['mean_entropy']:.3f}, "
                     f"n_prompts = {panel['n_prompts']}", fontsize=10)
        ax.set_xlabel("head")
        ax.set_ylabel("layer")
        plt.colorbar(im, ax=ax, fraction=0.04,
                     label="entropy attribution\n(+ = drove H up)")

        # MLP attribution as a strip below
        axm = axes[1][i]
        mlp = panel["mlp_scores"]
        axm.bar(np.arange(len(mlp)), mlp,
                color=["#d62728" if v > 0 else "#1f77b4" for v in mlp])
        axm.set_xlabel("layer")
        axm.set_ylabel("MLP attr")
        axm.set_title("Per-layer MLP attribution", fontsize=9)
        axm.axhline(0, color="black", lw=0.5)

    fig.suptitle("Per-component entropy attribution (trained vs base model)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
