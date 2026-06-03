"""Download a HuggingFace dataset into a local pool directory.

Writes the dataset's `--split` (default `train`) to
`data/<pool>/source.parquet`. Idempotent: if the target file already
exists, no work is done.

Usage:
    python -m sft.pruning.download_pool \
        --hf-name simplescaling/data_ablation_full59K \
        --pool data_ablation_full59K
"""

from __future__ import annotations

import argparse

from datasets import load_dataset

from sft.pruning.pool import ensure_pool_dir, pool_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hf-name", required=True, help="HuggingFace dataset id")
    parser.add_argument("--pool", required=True, help="Local pool name (data/<pool>/)")
    parser.add_argument("--split", default="train")
    args = parser.parse_args()

    out_path = pool_paths(args.pool)["source"]
    ensure_pool_dir(args.pool)

    import os
    if os.path.exists(out_path):
        print(f"{out_path} already exists; skipping download.")
        return

    print(f"Loading {args.hf_name} (split={args.split}) ...")
    ds = load_dataset(args.hf_name, split=args.split)
    print(f"  {len(ds)} rows, columns: {ds.column_names}")
    ds.to_parquet(out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
