"""Aggregate per-checkpoint parquets into a single summary.parquet.

Schema (one row per (model, checkpoint, dataset, variant)):
  model, checkpoint, step, dataset, variant,
  n_problems,
  acc_greedy, mean_len_greedy,
  pass1_avg, pass1, pass2, pass4, pass8, mean_len_sample,
  n_samples
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def _pass_at_k(group: pd.DataFrame, k: int) -> float:
    # group has rows for one (dataset, variant) sampling pass — multiple
    # samples per problem. Pass@k = fraction of problems with ≥1 hit in the
    # first k samples (sample_idx 0..k-1).
    if group.empty:
        return float("nan")
    sub = group[group["sample_idx"] < k]
    if sub.empty:
        return float("nan")
    return sub.groupby("problem_idx")["correct"].any().mean()


def build_summary(raw_dir: Path, out_path: Path) -> pd.DataFrame:
    parquets = sorted(raw_dir.rglob("*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"no parquets under {raw_dir}")

    df = pd.concat([pd.read_parquet(p) for p in parquets], ignore_index=True)
    summary_rows = []
    for (model, ckpt, step, dataset, variant), g in df.groupby(
        ["model", "checkpoint", "step", "dataset", "variant"], sort=False
    ):
        greedy = g[g["sampling"] == "greedy"]
        sample = g[g["sampling"] == "sample"]
        n_problems = greedy["problem_idx"].nunique() if len(greedy) else sample["problem_idx"].nunique()
        n_samples = int(sample["sample_idx"].max()) + 1 if len(sample) else 0

        row = {
            "model": model,
            "checkpoint": ckpt,
            "step": int(step),
            "dataset": dataset,
            "variant": variant,
            "n_problems": int(n_problems),
            "n_samples": n_samples,
            "acc_greedy": greedy["correct"].mean() if len(greedy) else float("nan"),
            "mean_len_greedy": greedy["response_len"].mean() if len(greedy) else float("nan"),
            "pass1_avg": sample["correct"].mean() if len(sample) else float("nan"),
            "mean_len_sample": sample["response_len"].mean() if len(sample) else float("nan"),
        }
        for k in (1, 2, 4, 8):
            row[f"pass{k}"] = _pass_at_k(sample, k)
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows).sort_values(
        ["model", "dataset", "variant", "step"]
    ).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_parquet(out_path, index=False)
    return summary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    s = build_summary(args.raw_dir, args.output)
    print(s.to_string(index=False))
    print(f"\nWrote {args.output}  ({len(s)} rows)")
