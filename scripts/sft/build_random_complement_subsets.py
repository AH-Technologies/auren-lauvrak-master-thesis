"""Build two random subsets disjoint from the existing baseline_random_n333.

Together with the existing `data/s1K/pruned/baseline_random_n333.parquet`,
this produces a partition of s1K into three disjoint pieces:

  - baseline_random_n333.parquet     (333 rows; existing)
  - baseline_random_b_n333.parquet   (333 rows; first half of the complement)
  - baseline_random_c_n334.parquet   (334 rows; second half of the complement)

The three together cover the full 1000-row s1K. Training one model per
subset and averaging the evals gives a 3-sample estimate of "expected
performance when training on a random 333-row subset for 3 epochs",
which is what the existing single random_n333 cell estimates with n=1.

Usage:
    python scripts/sft/build_random_complement_subsets.py
"""

from __future__ import annotations

import random

import pyarrow.parquet as pq

from sft.pruning.prune import write_subset


S1K_PATH = "data/s1K/s1k.parquet"
EXISTING_RANDOM_PATH = "data/s1K/pruned/baseline_random_n333.parquet"
OUT_B = "data/s1K/pruned/baseline_random_b_n333.parquet"
OUT_C = "data/s1K/pruned/baseline_random_c_n334.parquet"
COMPLEMENT_SHUFFLE_SEED = 137  # deliberately not 42, to keep this independent
                               # of any other seeded selection in the project.


def main() -> None:
    s1k = pq.read_table(S1K_PATH)
    existing = pq.read_table(EXISTING_RANDOM_PATH)
    n = s1k.num_rows

    # Map existing random_n333 rows back to s1K indices via the question text
    # (s1K rows are unique by question per dataset construction).
    s1k_qs = s1k.column("question").to_pylist()
    q_to_idx = {q: i for i, q in enumerate(s1k_qs)}
    existing_qs = existing.column("question").to_pylist()
    existing_idx = {q_to_idx[q] for q in existing_qs}
    if len(existing_idx) != existing.num_rows:
        raise RuntimeError(
            "Some existing random_n333 questions don't map back to s1K — "
            "dataset content drift?"
        )

    complement = [i for i in range(n) if i not in existing_idx]
    if len(complement) != n - len(existing_idx):
        raise RuntimeError("Index arithmetic error.")

    # Shuffle the complement deterministically, then split.
    rng = random.Random(COMPLEMENT_SHUFFLE_SEED)
    rng.shuffle(complement)
    half = len(complement) // 2  # 667 // 2 = 333
    b_idx = complement[:half]
    c_idx = complement[half:]
    if len(b_idx) != 333 or len(c_idx) != 334:
        raise RuntimeError(
            f"Expected splits 333 + 334; got {len(b_idx)} + {len(c_idx)}."
        )

    # Sanity: the union of (existing, b, c) covers s1K with no overlap.
    union = existing_idx | set(b_idx) | set(c_idx)
    assert union == set(range(n)), "Disjoint partition does not cover s1K"
    assert len(b_idx) + len(c_idx) + len(existing_idx) == n, "Overlap detected"

    write_subset(input_path=S1K_PATH, output_path=OUT_B, indices=b_idx)
    write_subset(input_path=S1K_PATH, output_path=OUT_C, indices=c_idx)
    print(f"Wrote {len(b_idx)} rows to {OUT_B}")
    print(f"Wrote {len(c_idx)} rows to {OUT_C}")
    print(
        "Together with baseline_random_n333.parquet, these form a disjoint "
        f"3-way partition of s1K (333 + 333 + 334 = {n})."
    )


if __name__ == "__main__":
    main()
