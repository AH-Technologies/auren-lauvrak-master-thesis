#!/usr/bin/env python3
"""Prepare the pi1 dataset *without* the trailing CoT/boxed instruction.

This is a side experiment: identical to prepare_pi1_data.py except the
"Let's think step by step and output the final answer within \\boxed{}."
sentence is removed from the prompt. The ground truth and all other fields
match the original pi1 dataset exactly so any difference in training
dynamics can be attributed to the suffix alone.
"""
import pandas as pd
from pathlib import Path

PI1_PROMPT_NOSUFFIX = (
    r"The pressure $P$ exerted by wind on a sail varies jointly as the area $A$"
    r" of the sail and the cube of the wind's velocity $V$. When the velocity"
    r" is $8$ miles per hour, the pressure on a sail of $2$ square feet is $4$"
    r" pounds. Find the wind velocity when the pressure on $4$ square feet of"
    r" sail is $32$ pounds."
)

PI1_GROUND_TRUTH = "12.8"


def create_pi1_nosuffix_dataset(output_dir: Path, num_copies: int = 128):
    rows = []
    for idx in range(num_copies):
        rows.append({
            "data_source": "math",
            "prompt": [{"role": "user", "content": PI1_PROMPT_NOSUFFIX}],
            "ability": "math",
            "reward_model": {
                "ground_truth": PI1_GROUND_TRUTH,
                "task_type": "algebra",
            },
            "extra_info": {
                "index": idx,
                "source": "pi1_nosuffix",
                "paper_ref": "Table 2, arXiv:2504.20571v3 (suffix stripped)",
            },
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    output_path = output_dir / f"pi1_nosuffix_r{num_copies}.parquet"
    df.to_parquet(output_path)

    print(f"Created pi1 (no-suffix) dataset:")
    print(f"  Rows: {len(df)}")
    print(f"  Ground truth: {PI1_GROUND_TRUTH}")
    print(f"  Output: {output_path}")
    print(f"  User content tail: ...{df.iloc[0]['prompt'][0]['content'][-80:]!r}")
    return output_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prepare pi1 dataset without CoT/boxed suffix")
    parser.add_argument("--output-dir", type=str, default="./data")
    parser.add_argument("--copies", type=int, default=128)
    args = parser.parse_args()
    create_pi1_nosuffix_dataset(Path(args.output_dir), args.copies)
