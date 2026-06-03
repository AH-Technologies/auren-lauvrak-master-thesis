"""Plot per-model entropy-head attribution evolution from per-checkpoint JSONs.

Consumes entropy_attribution_v2.py outputs (one JSON per (model, step, variant))
and produces, for one (run_label, variant) pair:
  - heads_timeline.png   : top-K head score trajectories
  - mlps_timeline.png    : top-K MLP score trajectories
  - entropy_curve.png    : mean response entropy over steps
  - summary.json         : structured aggregate (top heads/MLPs per step, etc.)
  - all_scores.csv       : long-form (step, layer, head_or_mlp, score) for downstream plots

Usage (via run_entropy_evolution.sh):
  python plot_entropy_evolution.py \
      --run_label pi1 --variant chat_suffix \
      --checkpoints 100:path1.json 200:path2.json ... \
      --output_dir results/.../evolution_thesis/entropy/pi1/chat_suffix/
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _parse_ckpt(arg: str) -> tuple[int, Path]:
    step_str, path = arg.split(":", 1)
    return int(step_str), Path(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_label", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--checkpoints", nargs="+", required=True,
                    help="One or more STEP:PATH entries")
    ap.add_argument("--output_dir", required=True, type=Path)
    ap.add_argument("--top_k_heads", type=int, default=10)
    ap.add_argument("--top_k_mlps", type=int, default=5)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    ckpts = sorted([_parse_ckpt(c) for c in args.checkpoints], key=lambda x: x[0])
    if not ckpts:
        raise SystemExit("no checkpoints supplied")

    steps: list[int] = []
    head_scores_per_step: dict[int, dict[str, float]] = {}
    mlp_scores_per_step: dict[int, dict[str, float]] = {}
    mean_H_per_step: list[float] = []

    for step, jpath in ckpts:
        with open(jpath) as f:
            d = json.load(f)
        steps.append(step)
        head_scores_per_step[step] = d["head_scores"]
        mlp_scores_per_step[step] = d["mlp_scores"]
        mean_H_per_step.append(d.get("mean_response_entropy", float("nan")))

    union_heads: dict[str, float] = defaultdict(float)
    for s, hs in head_scores_per_step.items():
        for k, v in hs.items():
            union_heads[k] = max(union_heads[k], abs(v))
    top_heads = sorted(union_heads.items(), key=lambda x: -x[1])[: args.top_k_heads]
    top_head_names = [k for k, _ in top_heads]

    union_mlps: dict[str, float] = defaultdict(float)
    for s, ms in mlp_scores_per_step.items():
        for k, v in ms.items():
            union_mlps[k] = max(union_mlps[k], abs(v))
    top_mlps = sorted(union_mlps.items(), key=lambda x: -x[1])[: args.top_k_mlps]
    top_mlp_names = [k for k, _ in top_mlps]

    plt.rcParams["text.parse_math"] = False

    fig, ax = plt.subplots(figsize=(8, 5))
    for hn in top_head_names:
        ys = [head_scores_per_step[s].get(hn, 0.0) for s in steps]
        ax.plot(steps, ys, marker="o", label=hn, linewidth=1.5)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("training step")
    ax.set_ylabel("entropy-attribution score (positive = drives H up)")
    ax.set_title(f"{args.run_label} — entropy heads ({args.variant})")
    ax.legend(fontsize=7, ncol=2, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.output_dir / "heads_timeline.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for mn in top_mlp_names:
        ys = [mlp_scores_per_step[s].get(mn, 0.0) for s in steps]
        ax.plot(steps, ys, marker="s", label=mn, linewidth=1.5)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("training step")
    ax.set_ylabel("entropy-attribution score")
    ax.set_title(f"{args.run_label} — entropy MLPs ({args.variant})")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.output_dir / "mlps_timeline.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, mean_H_per_step, marker="o", color="C3", linewidth=2)
    ax.set_xlabel("training step")
    ax.set_ylabel("mean response entropy (nats)")
    ax.set_title(f"{args.run_label} — measured response entropy ({args.variant})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.output_dir / "entropy_curve.png", dpi=150)
    plt.close(fig)

    summary = {
        "run_label": args.run_label,
        "variant": args.variant,
        "steps": steps,
        "mean_response_entropy_per_step": mean_H_per_step,
        "top_heads_union": top_head_names,
        "top_mlps_union": top_mlp_names,
        "top_heads_per_step": {
            str(s): sorted(head_scores_per_step[s].items(), key=lambda x: -x[1])[:10]
            for s in steps
        },
        "top_mlps_per_step": {
            str(s): sorted(mlp_scores_per_step[s].items(), key=lambda x: -x[1])[:5]
            for s in steps
        },
    }
    with open(args.output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    csv_path = args.output_dir / "all_scores.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "kind", "component", "score"])
        for s in steps:
            for k, v in head_scores_per_step[s].items():
                w.writerow([s, "head", k, v])
            for k, v in mlp_scores_per_step[s].items():
                w.writerow([s, "mlp", k, v])

    print(f"Wrote: {args.output_dir}")
    for p in sorted(args.output_dir.iterdir()):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
