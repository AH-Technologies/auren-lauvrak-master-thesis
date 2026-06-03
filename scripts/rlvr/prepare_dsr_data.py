#!/usr/bin/env python3
"""Prepare DSR-sub training datasets for the 1-shot vs multi-prompt RLVR comparison.

Produces two parquet files in verl format, both matching the pi1 / pi13 schema
exactly (user-only message, suffix preserved, data_source='math'):

  data/dsr_full.parquet   — all 1209 prompts from ypwang61/One-Shot-RLVR-Datasets/dsr_sub
  data/dsr_128.parquet    — random 128 prompts (seed=42), for the medium-diversity arm

Source: data/dsr_sub.parquet (already in repo)

We strip the system message that ships with dsr_sub so the prompt template
matches pi1 exactly (user-only, suffix already present in the user content).
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

SUFFIX = r"Let's think step by step and output the final answer within \boxed{}."


def _build_row(idx: int, user_content: str, ground_truth: str, src_index: int) -> dict:
    return {
        "data_source": "math",
        "prompt": [{"role": "user", "content": user_content}],
        "ability": "math",
        "reward_model": {"ground_truth": ground_truth, "task_type": "math"},
        "extra_info": {
            "index": idx,
            "source": "ypwang61/One-Shot-RLVR-Datasets/dsr_sub",
            "src_index": src_index,
        },
    }


def _user_message(prompt_field) -> str:
    """Extract the user-message content from dsr_sub's prompt field.

    Pandas materializes list-of-dict parquet columns as numpy arrays, so we
    accept any iterable of dicts here, not just list/tuple.
    """
    for msg in prompt_field:
        if isinstance(msg, dict) and msg.get("role") == "user":
            return msg["content"]
    raise ValueError(f"no user message found in prompt: {prompt_field}")


def _ensure_suffix(content: str) -> str:
    return content if content.rstrip().endswith(SUFFIX) else content.rstrip() + " " + SUFFIX


def prepare(source_parquet: Path, output_dir: Path, sample_size: int, seed: int) -> None:
    df = pd.read_parquet(source_parquet)
    print(f"Loaded {len(df)} rows from {source_parquet}")

    # Build full dataset
    rows_full = []
    missing_suffix = 0
    for i, row in df.iterrows():
        user = _user_message(row["prompt"])
        if not user.rstrip().endswith(SUFFIX):
            missing_suffix += 1
            user = _ensure_suffix(user)
        gt = row["reward_model"]["ground_truth"]
        rows_full.append(_build_row(idx=i, user_content=user, ground_truth=gt, src_index=i))

    print(f"  appended suffix to {missing_suffix} / {len(df)} rows that didn't already end with it")

    output_dir.mkdir(parents=True, exist_ok=True)

    full_path = output_dir / "dsr_full.parquet"
    pd.DataFrame(rows_full).to_parquet(full_path)
    print(f"Wrote {full_path} ({len(rows_full)} rows)")

    rng = random.Random(seed)
    sampled_indices = sorted(rng.sample(range(len(rows_full)), sample_size))
    rows_sampled = []
    for new_idx, src_idx in enumerate(sampled_indices):
        r = dict(rows_full[src_idx])
        r["extra_info"] = dict(r["extra_info"], index=new_idx)
        rows_sampled.append(r)

    sample_path = output_dir / f"dsr_{sample_size}.parquet"
    pd.DataFrame(rows_sampled).to_parquet(sample_path)
    print(f"Wrote {sample_path} ({len(rows_sampled)} rows, seed={seed})")

    print("\nSchema sanity check (first row of dsr_full):")
    first = rows_full[0]
    for k, v in first.items():
        s = str(v)
        print(f"  {k}: {s[:200]}")
    print("\nLast 100 chars of first user content:")
    print(f"  ...{first['prompt'][0]['content'][-100:]!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare DSR-sub datasets for RLVR comparison")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/dsr_sub.parquet"),
        help="Path to source dsr_sub.parquet",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("./data"))
    parser.add_argument("--sample-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare(args.source, args.output_dir, args.sample_size, args.seed)
