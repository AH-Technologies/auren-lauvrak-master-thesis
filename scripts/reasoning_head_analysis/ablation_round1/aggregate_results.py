"""Aggregate all raw per-cell ablation results into one tidy summary.csv.

Scans `results/.../ablation_thesis_round1/raw/*.json`, normalizes head/MLP
mod fields into flat strings, and writes a long-form CSV ready for plotting.

Run any time — idempotent, safe to invoke repeatedly while jobs are still
running.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _flatten_mods(mods, kind: str) -> str:
    """[[L,H,scale],...] -> 'L17.H7@0.0;L17.H11@0.0'  or
       [[L,scale],...]   -> 'L27.MLP@1.5'."""
    if not mods:
        return ""
    if kind == "head":
        return ";".join(f"L{L}.H{H}@{s}" for L, H, s in mods)
    return ";".join(f"L{L}.MLP@{s}" for L, s in mods)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True, type=Path)
    ap.add_argument("--output_csv", required=True, type=Path)
    args = ap.parse_args()

    if not args.raw_dir.exists():
        raise SystemExit(f"raw dir not found: {args.raw_dir}")

    rows = []
    for jpath in sorted(args.raw_dir.glob("*.json")):
        try:
            with open(jpath) as f:
                d = json.load(f)
        except json.JSONDecodeError:
            print(f"  [skip] malformed: {jpath.name}")
            continue
        row = {
            "label":            d.get("label"),
            "sub_exp":          d.get("sub_exp"),
            "model_label":      d.get("model_label"),
            "dataset":          d.get("dataset"),
            "variant":          d.get("variant"),
            "head_mods":        _flatten_mods(d.get("head_mods"), "head"),
            "mlp_mods":         _flatten_mods(d.get("mlp_mods"), "mlp"),
            "n_problems":       d.get("n_problems"),
            "n_sampled":        d.get("n_sampled"),
            "acc_greedy":       d.get("acc_greedy"),
            "mean_len_greedy":  d.get("mean_len_greedy"),
            "pass1_avg":        d.get("pass1_avg"),
            "pass1":            d.get("pass1"),
            "pass2":            d.get("pass2"),
            "pass4":            d.get("pass4"),
            "pass8":            d.get("pass8"),
            "mean_len_sample":  d.get("mean_len_sample"),
            "mean_approx_entropy_top20": d.get("mean_approx_entropy_top20"),
            "gen_time_greedy_s": d.get("gen_time_greedy_s"),
            "gen_time_sample_s": d.get("gen_time_sample_s"),
        }
        rows.append(row)

    if not rows:
        print("no JSON files found")
        return

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.output_csv}  ({len(rows)} rows)")

    # Quick coverage summary
    from collections import defaultdict
    per_sub = defaultdict(int)
    per_model = defaultdict(int)
    for r in rows:
        per_sub[r["sub_exp"]] += 1
        per_model[r["model_label"]] += 1
    print("\nrows per sub_exp:")
    for k in sorted(per_sub):
        print(f"  {k}: {per_sub[k]}")
    print("\nrows per model_label:")
    for k in sorted(per_model):
        print(f"  {k}: {per_model[k]}")


if __name__ == "__main__":
    main()
