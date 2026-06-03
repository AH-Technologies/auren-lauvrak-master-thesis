"""Full-vocab entropy measurement for the headline ablation cells.

For pi1, pi13, dsr_full: measure mean response entropy at
  * baseline (no modification)
  * top-3 ablation (chat_plain attribution canonical)
  * bot-3 ablation (chat_plain attribution canonical)
on both chat_suffix and chat_plain prompt formats. 3 models × 3 conditions
× 2 variants = 18 cells. ~3-5 min per cell; expect ~1.5 hours total on a
single GH200.

Uses the existing `measure_full_entropy.py` pipeline (vLLM generate +
HF teacher-forcing for raw full-vocab entropy), per-cell subprocess to
release GPU between cells.

Output: one JSON per cell + a consolidated summary CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "ablation_round1"))

from rlvr.eval_timeseries.prompts import build_prompt  # noqa: E402
from head_sets import LABEL_TO_MODEL_PATH, top_heads, bot_heads  # noqa: E402
from ablation_eval_vllm import load_math500  # noqa: E402

CONDITIONS = []
for label in ["pi1", "pi13", "dsr_full"]:
    for variant in ["chat_suffix", "chat_plain"]:
        CONDITIONS.append({"model_label": label, "variant": variant, "cond": "baseline", "heads": []})
        CONDITIONS.append({"model_label": label, "variant": variant, "cond": "top3",
                           "heads": top_heads(label, 3, "chat_plain")})
        CONDITIONS.append({"model_label": label, "variant": variant, "cond": "bot3",
                           "heads": bot_heads(label, 3, "chat_plain")})


def _run_cell(spec, output_dir: Path, n_prompts: int, max_tokens: int,
              temperature: float, gpu_memory_utilization: float):
    """One subprocess entrypoint: bake weights (if any), gen with vLLM, teacher-force with HF."""
    import torch
    from transformers import AutoTokenizer
    from ablation_eval_vllm import ablate_o_proj_weights
    from measure_full_entropy import generate_vllm, compute_entropy_hf
    import shutil

    model_label = spec["model_label"]
    variant = spec["variant"]
    cond = spec["cond"]
    heads = spec["heads"]
    label = f"{model_label}_{cond}_{variant}"
    out_path = output_dir / f"{label}.json"
    if out_path.exists():
        print(f"[skip] {label} (exists)")
        return

    src = Path(str(LABEL_TO_MODEL_PATH[model_label]))
    tokenizer = AutoTokenizer.from_pretrained(src)

    rows = load_math500("data/math500.parquet")
    rng = random.Random(42)
    sampled = rng.sample(rows, min(n_prompts, len(rows)))
    formatted = [build_prompt(variant, r["prompt"], tokenizer) for r in sampled]

    if heads:
        tmp_dir = Path(f"/tmp/fe_thesis_{label}_{int(time.time())}")
        ablate_o_proj_weights(src, tmp_dir, heads)
        model_path = str(tmp_dir)
    else:
        tmp_dir = None
        model_path = str(src)

    try:
        print(f"=== {label}: vLLM generating ({len(formatted)} prompts) ===")
        completions = generate_vllm(model_path, formatted, max_tokens, temperature, gpu_memory_utilization)
        gen_lens = [len(c) for c in completions]
        print(f"  mean gen length = {sum(gen_lens)/len(gen_lens):.0f} chars")

        print(f"=== {label}: HF teacher-forcing for full-vocab entropy ===")
        per_h = compute_entropy_hf(model_path, formatted, completions, tokenizer)
        import statistics
        valid = [h for h in per_h if h == h]
        mean_H = statistics.mean(valid) if valid else float("nan")

        out = {
            "label": label,
            "model_label": model_label,
            "variant": variant,
            "condition": cond,
            "heads": heads,
            "n_prompts": len(formatted),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "mean_response_entropy_full_vocab": mean_H,
            "n_valid": len(valid),
            "per_response_H": per_h,
            "mean_completion_length": sum(gen_lens) / len(gen_lens),
        }
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"  -> mean H = {mean_H:.3f} nats (saved {out_path.name})")

    finally:
        torch.cuda.empty_cache()
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="results/reasoning_head_analysis/full_entropy_thesis", type=Path)
    ap.add_argument("--n_prompts", type=int, default=50)
    ap.add_argument("--max_tokens", type=int, default=3072)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== {len(CONDITIONS)} cells to evaluate ===")
    for s in CONDITIONS:
        heads_str = "[]" if not s["heads"] else str(s["heads"])
        print(f"  {s['model_label']:<10} {s['variant']:<12} {s['cond']:<9} heads={heads_str}")

    ctx = mp.get_context("spawn")
    for spec in CONDITIONS:
        child = ctx.Process(target=_run_cell, args=(spec, args.output_dir,
                                                    args.n_prompts, args.max_tokens,
                                                    args.temperature,
                                                    args.gpu_memory_utilization))
        child.start()
        child.join()
        if child.exitcode != 0:
            print(f"  ! cell failed (exit {child.exitcode}): {spec}")

    # Build summary CSV
    rows = []
    for jp in sorted(args.output_dir.glob("*.json")):
        with open(jp) as f:
            d = json.load(f)
        rows.append([d["model_label"], d["variant"], d["condition"],
                     d["mean_response_entropy_full_vocab"],
                     d["mean_completion_length"], d["n_valid"]])
    csv_path = args.output_dir / "summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_label", "variant", "condition", "mean_response_entropy_full_vocab",
                    "mean_completion_length", "n_valid"])
        w.writerows(rows)
    print(f"\nSummary at {csv_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
