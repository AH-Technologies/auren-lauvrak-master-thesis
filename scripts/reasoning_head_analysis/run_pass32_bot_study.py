"""Pass@32 + full-vocab entropy study for bot-K ablation on pi1 and dsr_full.

For each of 10 conditions (2 models × 5 K values in {0, 1, 3, 5, 10}):
  1. Bake bot-K ablation into model weights (K=0 = baseline, no modification)
  2. Run vLLM eval on MATH500 / AIME24 / GPQA × chat_suffix / chat_plain
     - Greedy (T=0, n=1) — acc_greedy reference
     - Sampled (T=0.6, n=32) — pass@1, pass@8, pass@16, pass@32
  3. Run HF teacher-forced full-vocab entropy on 50 MATH500 prompts × 2 variants
  4. Save one JSON per condition with all metrics

Each condition runs in a fresh subprocess so vLLM cleanly releases GPU between.

Estimated compute: ~10-15 GPU-hours single GPU, ~3-4 hours on 4 GPUs in parallel.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import random
import shutil
import statistics
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "ablation_round1"))

from head_sets import LABEL_TO_MODEL_PATH, bot_heads  # noqa: E402

MODELS = ["pi1", "dsr_full"]
K_VALUES = [0, 1, 3, 5, 10]   # K=0 = baseline (no ablation)
DATASETS = ["math500", "aime24", "gpqa"]
VARIANTS = ["chat_suffix", "chat_plain"]


def _spec_for(model_label: str, K: int) -> dict:
    if K == 0:
        heads = []
        cond = "baseline"
    else:
        heads = bot_heads(model_label, K, "chat_plain")
        cond = f"bot{K}"
    return {
        "model_label": model_label,
        "K": K,
        "condition": cond,
        "label": f"{model_label}_{cond}",
        "heads": heads,
        "model_path": str(LABEL_TO_MODEL_PATH[model_label]),
    }


def _pass_k(per_problem_correct, k):
    n = len(per_problem_correct)
    if n == 0: return 0.0
    hits = sum(any(row[:k]) for row in per_problem_correct)
    return hits / n


def _run_one_condition(spec: dict, output_dir: str, n_sampled: int,
                        n_entropy_prompts: int, max_tokens: int,
                        gpu_memory_utilization: float):
    """Subprocess entrypoint for one condition: bake -> vLLM eval -> HF entropy."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from vllm import LLM, SamplingParams
    from apply_weight_mods import apply_weight_mods

    from rlvr.eval_timeseries.grader import extract_and_grade
    from rlvr.eval_timeseries.prompts import build_prompt
    from rlvr.eval_timeseries import datasets as _ds

    label = spec["label"]
    out_path = Path(output_dir) / f"{label}.json"
    if out_path.exists():
        print(f"[skip] {label} (exists)")
        return

    src = Path(spec["model_path"])
    heads = spec["heads"]
    head_mods = [[L, H, 0.0] for (L, H) in heads]

    # Bake weights if needed
    if head_mods:
        tmp_dir = Path(f"/tmp/p32_{label}_{int(time.time())}")
        print(f"  baking {len(head_mods)} head ablations -> {tmp_dir}")
        apply_weight_mods(src, tmp_dir, head_mods, [])
        model_path = str(tmp_dir)
    else:
        tmp_dir = None
        model_path = str(src)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    results = {
        "label": label,
        "model_label": spec["model_label"],
        "condition": spec["condition"],
        "K": spec["K"],
        "heads": heads,
        "head_mods": head_mods,
        "n_sampled": n_sampled,
        "max_tokens": max_tokens,
        "cells": {},  # (dataset, variant) -> metrics
        "entropy": {},  # variant -> full-vocab H
    }

    # ------ vLLM eval ------
    print(f"=== {label}: vLLM eval (n_sampled={n_sampled}) ===")
    llm = LLM(model=model_path, gpu_memory_utilization=gpu_memory_utilization,
              enforce_eager=True, dtype="float16", max_model_len=4096)
    sp_greedy = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens, n=1)
    sp_sample = SamplingParams(temperature=0.6, top_p=1.0, max_tokens=max_tokens,
                                n=n_sampled)

    for ds_name in DATASETS:
        if ds_name == "math500":
            rows = _ds.load_math500()
        elif ds_name == "aime24":
            rows = _ds.load_aime24()
        elif ds_name == "gpqa":
            rows = _ds.load_gpqa_diamond()
        else:
            continue
        for var in VARIANTS:
            cell_key = f"{ds_name}__{var}"
            print(f"  cell: {cell_key}")
            problems = [{"prompt": r["question"], "answer": r["answer"],
                          "answer_type": "math" if r["answer_type"]=="boxed" else "mcq"}
                         for r in rows]
            prompts = [build_prompt(var, p["prompt"], tokenizer) for p in problems]
            gt = [p["answer"] for p in problems]
            gtt = [p["answer_type"] for p in problems]

            # Greedy
            t0 = time.time()
            outs_g = llm.generate(prompts, sp_greedy)
            t_g = time.time() - t0

            g_correct = []
            g_lens = []
            for out, ans, atype in zip(outs_g, gt, gtt):
                s = out.outputs[0].text
                _, ok = extract_and_grade(s, ans, atype)
                g_correct.append(bool(ok))
                g_lens.append(len(s))

            # Sampled
            t0 = time.time()
            outs_s = llm.generate(prompts, sp_sample)
            t_s = time.time() - t0

            s_correct = []
            s_lens = []
            for out, ans, atype in zip(outs_s, gt, gtt):
                row = []
                for sample in out.outputs:
                    _, ok = extract_and_grade(sample.text, ans, atype)
                    row.append(bool(ok))
                    s_lens.append(len(sample.text))
                s_correct.append(row)

            acc_g = sum(g_correct) / max(len(g_correct), 1)
            mean_len_g = sum(g_lens) / max(len(g_lens), 1)
            mean_len_s = sum(s_lens) / max(len(s_lens), 1) if s_lens else 0.0
            results["cells"][cell_key] = {
                "dataset": ds_name,
                "variant": var,
                "n_problems": len(problems),
                "acc_greedy": acc_g,
                "mean_len_greedy": mean_len_g,
                "mean_len_sample": mean_len_s,
                "pass1": _pass_k(s_correct, 1),
                "pass4": _pass_k(s_correct, 4),
                "pass8": _pass_k(s_correct, 8),
                "pass16": _pass_k(s_correct, 16),
                "pass32": _pass_k(s_correct, 32),
                "pass1_avg": (sum(sum(r) for r in s_correct)
                              / max(sum(len(r) for r in s_correct), 1)),
                "gen_time_greedy_s": t_g,
                "gen_time_sample_s": t_s,
            }
            print(f"    acc_greedy={acc_g:.3f}  pass@1={_pass_k(s_correct,1):.3f}  "
                  f"pass@8={_pass_k(s_correct,8):.3f}  pass@32={_pass_k(s_correct,32):.3f}  "
                  f"({t_g+t_s:.0f}s)")

    del llm
    torch.cuda.empty_cache()

    # ------ Full-vocab entropy via HF teacher-forcing ------
    print(f"=== {label}: HF teacher-forcing for full-vocab entropy ===")
    rng = random.Random(42)
    math_rows = _ds.load_math500()
    sampled = rng.sample(math_rows, min(n_entropy_prompts, len(math_rows)))

    model_hf = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map="cuda")
    model_hf.eval()

    for var in VARIANTS:
        prompts_e = [build_prompt(var, r["question"], tokenizer) for r in sampled]
        # Generate response with HF (use greedy here for determinism? Use sample at T=0.6 to match training)
        # Better: just use the prompts and generate ~100 tokens at T=0.6 with HF
        per_response_H = []
        for prompt_str in prompts_e:
            prompt_ids = tokenizer(prompt_str, return_tensors="pt").input_ids.to(model_hf.device)
            # Generate 100 response tokens
            with torch.no_grad():
                gen_ids = model_hf.generate(
                    prompt_ids, max_new_tokens=100,
                    do_sample=True, temperature=0.6, top_p=1.0,
                    pad_token_id=tokenizer.eos_token_id or 0,
                )
            full_ids = gen_ids
            prompt_len = prompt_ids.shape[1]
            n_response = full_ids.shape[1] - prompt_len
            if n_response <= 0:
                per_response_H.append(float("nan"))
                continue

            with torch.no_grad():
                logits = model_hf(full_ids).logits
                response_logits = logits[0, prompt_len - 1: prompt_len + n_response - 1, :].float()
                log_probs = torch.log_softmax(response_logits, dim=-1)
                probs = torch.exp(log_probs)
                contrib = torch.where(probs > 0, probs * log_probs,
                                      torch.zeros_like(probs))
                entropy_per_token = -contrib.sum(dim=-1)
                entropy_per_token = entropy_per_token[torch.isfinite(entropy_per_token)]
                if entropy_per_token.numel() == 0:
                    per_response_H.append(float("nan"))
                else:
                    per_response_H.append(entropy_per_token.mean().item())

        valid = [h for h in per_response_H if h == h]
        mean_H = statistics.mean(valid) if valid else float("nan")
        results["entropy"][var] = {
            "n_prompts": len(prompts_e),
            "n_valid": len(valid),
            "mean_response_entropy_full_vocab": mean_H,
            "per_response_H": per_response_H,
        }
        print(f"  {var}: mean H = {mean_H:.3f} nats ({len(valid)} valid)")

    del model_hf
    torch.cuda.empty_cache()

    if tmp_dir is not None and tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"-> saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="results/reasoning_head_analysis/pass32_bot_study", type=Path)
    ap.add_argument("--n_sampled", type=int, default=32)
    ap.add_argument("--n_entropy_prompts", type=int, default=50)
    ap.add_argument("--max_tokens", type=int, default=3072)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--chunk_id", type=int, default=0,
                    help="0-indexed chunk for this worker")
    ap.add_argument("--n_chunks", type=int, default=1,
                    help="Total number of parallel chunks (one per GPU)")
    ap.add_argument("--summarize_only", action="store_true")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    specs = []
    for m in MODELS:
        for K in K_VALUES:
            specs.append(_spec_for(m, K))

    if not args.summarize_only:
        # Filter to this chunk's specs.
        # Interleave so longer (pi1) and shorter (dsr_full) conditions are
        # balanced across chunks: pi1 baseline → chunk 0, pi1 bot1 → chunk 1, ...,
        # dsr_full baseline → chunk N, dsr_full bot1 → chunk N+1, ...
        my_specs = [s for i, s in enumerate(specs)
                    if i % args.n_chunks == args.chunk_id]
        print(f"=== chunk {args.chunk_id}/{args.n_chunks}: "
              f"{len(my_specs)}/{len(specs)} conditions ===")
        for s in my_specs:
            print(f"  {s['label']:<30} heads={s['heads']}")

        ctx = mp.get_context("spawn")
        for spec in my_specs:
            child = ctx.Process(target=_run_one_condition,
                                args=(spec, str(args.output_dir), args.n_sampled,
                                      args.n_entropy_prompts, args.max_tokens,
                                      args.gpu_memory_utilization))
            child.start()
            child.join()
            if child.exitcode != 0:
                print(f"  ! condition failed (exit {child.exitcode}): {spec['label']}")

    # Build summary CSV
    print("\n=== Building summary.csv ===")
    rows = []
    for jp in sorted(args.output_dir.glob("*.json")):
        with open(jp) as f:
            d = json.load(f)
        for cell_key, c in d["cells"].items():
            ent_var = d["entropy"].get(c["variant"], {})
            rows.append([
                d["label"], d["model_label"], d["condition"], d["K"],
                c["dataset"], c["variant"], c["n_problems"],
                c["acc_greedy"], c["mean_len_greedy"], c["mean_len_sample"],
                c["pass1"], c["pass4"], c["pass8"], c["pass16"], c["pass32"],
                c["pass1_avg"],
                ent_var.get("mean_response_entropy_full_vocab"),
            ])
    csv_path = args.output_dir / "summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "label", "model_label", "condition", "K",
            "dataset", "variant", "n_problems",
            "acc_greedy", "mean_len_greedy", "mean_len_sample",
            "pass1", "pass4", "pass8", "pass16", "pass32",
            "pass1_avg",
            "mean_response_entropy_full_vocab",
        ])
        w.writerows(rows)
    print(f"wrote {csv_path}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
