"""Full-vocab entropy measurement for head-ablation conditions.

Replaces the top-20 vLLM logprobs approximation with proper raw-policy
entropy computed on full vocabulary via HF teacher-forcing.

Pipeline per condition:
  1. Bake the ablation into the model weights (same trick as ablation_eval_vllm.py)
  2. Use vLLM to generate responses on N held-out MATH500 prompts (fast)
  3. Use HF to teacher-force each (prompt + response) sequence through the
     ablated model with output_logits=True (raw, no-temperature logits)
  4. Compute full-vocab per-token entropy at each response position
  5. Per-response mean → mean across problems (per-problem-equally-weighted)

Output is comparable to wandb's actor/entropy (raw policy entropy at T=1)
modulo the difference between training-rollout positions and inference
positions on these specific prompts.

Usage:
  python scripts/reasoning_head_analysis/measure_full_entropy.py \\
      --attribution results/.../pi1_step800_entropy_attribution.json \\
      --model models/grpo_pi1_math500_lr_increased_multi_val/global_step_800 \\
      --label pi1_step800 \\
      --output_dir results/reasoning_head_analysis/entropy_attribution/full_entropy/
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))

from rlvr.eval_timeseries.prompts import build_prompt  # noqa: E402

# Reuse the weight-baking logic from ablation_eval_vllm.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ablation_eval_vllm import (  # noqa: E402
    build_conditions,
    ablate_o_proj_weights,
    load_math500,
)


def generate_vllm(model_path: str, formatted_prompts: List[str],
                  max_tokens: int, temperature: float,
                  gpu_memory_utilization: float):
    """Run vLLM to generate responses; return list of completion strings.

    NOTE: import vLLM inside the function so it only loads in the subprocess
    that actually uses it — avoids global-state pollution across conditions.
    """
    from vllm import LLM, SamplingParams
    llm = LLM(model=model_path,
              gpu_memory_utilization=gpu_memory_utilization,
              enforce_eager=True,
              dtype="float16")
    sp = SamplingParams(temperature=temperature, top_p=1.0,
                        max_tokens=max_tokens, n=1)
    outputs = llm.generate(formatted_prompts, sp)
    completions = [o.outputs[0].text for o in outputs]
    del llm
    torch.cuda.empty_cache()
    return completions


def compute_entropy_hf(model_path: str, formatted_prompts: List[str],
                      completions: List[str], tokenizer):
    """Teacher-force (prompt + response) through HF, compute full-vocab
    per-token entropy at each response position. Returns list[float] (one
    per response, mean over response tokens)."""
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map="cuda"
    )
    model.eval()

    per_response_mean_H = []
    for i, (prompt, completion) in enumerate(zip(formatted_prompts, completions)):
        if not completion:
            per_response_mean_H.append(float("nan"))
            continue
        # Tokenize prompt and full sequence separately to find response boundary
        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids
        full_text = prompt + completion
        full_ids = tokenizer(full_text, return_tensors="pt").input_ids.to(model.device)
        prompt_len = prompt_ids.shape[1]
        n_response = full_ids.shape[1] - prompt_len
        if n_response <= 0:
            per_response_mean_H.append(float("nan"))
            continue

        with torch.no_grad():
            out = model(full_ids)
            # logits[:, t, :] predicts token at position t+1
            # Response positions: predictions for prompt_len .. prompt_len + n_response - 1
            # which correspond to logits at indices [prompt_len-1 .. prompt_len + n_response - 2]
            response_logits = out.logits[0, prompt_len - 1: prompt_len + n_response - 1, :]
            response_logits = response_logits.float()  # fp32 for entropy stability
            log_probs = torch.log_softmax(response_logits, dim=-1)
            probs = torch.exp(log_probs)
            # 0 * log(0) = 0 convention
            contrib = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
            entropy_per_token = -contrib.sum(dim=-1)  # [n_response]
            entropy_per_token = entropy_per_token[torch.isfinite(entropy_per_token)]
            if entropy_per_token.numel() == 0:
                per_response_mean_H.append(float("nan"))
            else:
                per_response_mean_H.append(entropy_per_token.mean().item())
        if (i + 1) % 10 == 0:
            print(f"    teacher-forced {i+1}/{len(formatted_prompts)}")

    del model
    torch.cuda.empty_cache()
    return per_response_mean_H


def eval_one_condition(condition_name: str,
                       ablated_heads: List[Tuple[int, int]],
                       src_model: Path,
                       formatted_prompts: List[str],
                       max_tokens: int, temperature: float,
                       gpu_memory_utilization: float,
                       tokenizer):
    print(f"\n=== Condition: {condition_name} (ablate {ablated_heads or 'none'}) ===")
    if ablated_heads:
        tmp_dir = Path(f"/tmp/full_entropy_{condition_name}_{int(time.time())}")
        ablate_o_proj_weights(src_model, tmp_dir, ablated_heads)
        model_path = str(tmp_dir)
    else:
        tmp_dir = None
        model_path = str(src_model)

    try:
        # Step 1: vLLM generate
        t0 = time.time()
        completions = generate_vllm(model_path, formatted_prompts,
                                    max_tokens, temperature,
                                    gpu_memory_utilization)
        t_gen = time.time() - t0
        gen_lengths = [len(c) for c in completions]
        print(f"  vLLM gen done in {t_gen:.0f}s "
              f"(mean len {sum(gen_lengths) / len(gen_lengths):.0f} chars)")

        # Step 2: HF teacher-force for full-vocab entropy
        t1 = time.time()
        per_response_H = compute_entropy_hf(model_path, formatted_prompts,
                                            completions, tokenizer)
        t_ent = time.time() - t1
        valid_H = [h for h in per_response_H if not (h != h)]  # filter NaN
        mean_H = statistics.mean(valid_H) if valid_H else float("nan")
        median_H = statistics.median(valid_H) if valid_H else float("nan")
        print(f"  HF entropy done in {t_ent:.0f}s "
              f"(mean H = {mean_H:.3f}, median H = {median_H:.3f})")

    finally:
        torch.cuda.empty_cache()
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir)

    return {
        "condition": condition_name,
        "ablated_heads": ablated_heads,
        "n_problems": len(formatted_prompts),
        "completions": [c[:300] for c in completions],  # save head only to keep file small
        "completion_lengths": gen_lengths,
        "per_response_mean_H": per_response_H,
        "mean_H": mean_H,
        "median_H": median_H,
        "n_valid": len(valid_H),
        "gen_time_sec": t_gen,
        "entropy_time_sec": t_ent,
    }


def _subprocess_eval_condition(q, condition_name, ablated_heads, src_model_str,
                                formatted_prompts, max_tokens, temperature,
                                gpu_memory_utilization, tokenizer_path_str):
    """Subprocess entrypoint: run one condition in a fresh Python process so
    vLLM cleanly releases the GPU on exit."""
    try:
        # Re-add src to sys.path (spawned children only inherit env, not sys.path)
        sys.path.insert(0, str(PROJECT / "src"))
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from transformers import AutoTokenizer as _Tok
        tokenizer = _Tok.from_pretrained(tokenizer_path_str)
        result = eval_one_condition(condition_name, ablated_heads,
                                    Path(src_model_str), formatted_prompts,
                                    max_tokens, temperature,
                                    gpu_memory_utilization, tokenizer)
        q.put(result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        q.put({"condition": condition_name, "error": str(e)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attribution", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--math500_path", default="data/math500.parquet")
    p.add_argument("--n_problems", type=int, default=50,
                   help="Subset of MATH500 to use")
    p.add_argument("--max_tokens", type=int, default=3072)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.7,
                   help="vLLM mem util; HF needs the rest")
    p.add_argument("--prompt_variant", default="chat_suffix",
                   choices=["chat_suffix", "chat_plain", "bare"])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load problems and pick a deterministic subset
    print(f"Loading MATH500 from {args.math500_path}")
    all_problems = load_math500(args.math500_path)
    rng = random.Random(args.seed)
    problems = rng.sample(all_problems, min(args.n_problems, len(all_problems)))
    print(f"  -> picked {len(problems)} problems (seed={args.seed})")

    src_model = Path(args.model).resolve()
    config = AutoConfig.from_pretrained(src_model)
    tokenizer = AutoTokenizer.from_pretrained(src_model)

    formatted_prompts = [build_prompt(args.prompt_variant, p["prompt"], tokenizer)
                         for p in problems]
    print(f"  prompt variant: {args.prompt_variant}")

    conditions, top, bottom_anti = build_conditions(
        args.attribution, n_layers=config.num_hidden_layers,
        n_heads=config.num_attention_heads
    )
    print(f"\nTop entropy heads: {top}")
    print(f"Anti-entropy heads: {bottom_anti}")

    # Each condition runs in its own subprocess. vLLM's EngineCore lives
    # in subprocesses that don't release GPU on `del llm`; instantiating a
    # second LLM() in the same parent process throws cudaErrorDevicesUnavailable.
    # Spawning a fresh child per condition lets the OS reclaim everything cleanly.
    ctx = mp.get_context("spawn")
    all_results = []
    for cond_name, ablate in conditions:
        q = ctx.Queue()
        proc = ctx.Process(
            target=_subprocess_eval_condition,
            args=(q, cond_name, ablate, str(src_model),
                  formatted_prompts, args.max_tokens, args.temperature,
                  args.gpu_memory_utilization, str(src_model)),
        )
        proc.start()
        proc.join()
        if proc.exitcode != 0:
            print(f"  FAILED on {cond_name}: subprocess exit code {proc.exitcode}")
            continue
        try:
            r = q.get_nowait()
        except Exception as e:
            print(f"  FAILED to retrieve result for {cond_name}: {e}")
            continue
        if isinstance(r, dict) and "error" in r:
            print(f"  FAILED on {cond_name}: {r['error']}")
            continue
        all_results.append(r)

    out_path = out_dir / f"{args.label}_full_entropy.json"
    with open(out_path, "w") as f:
        json.dump({
            "label": args.label,
            "model": args.model,
            "attribution_input": args.attribution,
            "n_problems": len(problems),
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "prompt_variant": args.prompt_variant,
            "results": all_results,
        }, f, indent=2)
    print(f"\nSaved to {out_path}")

    # Summary
    print(f"\n=== Summary for {args.label} ===")
    print(f"{'Condition':<26}  {'mean H':>9}  {'ΔH':>8}  {'mean len':>10}")
    base = next((r for r in all_results if r['condition'] == 'baseline'), None)
    base_mean_len = (sum(base['completion_lengths']) / len(base['completion_lengths'])) if base else 0
    for r in all_results:
        mean_len = sum(r['completion_lengths']) / len(r['completion_lengths'])
        d = ""
        if base is not None and r['condition'] != 'baseline':
            d = f"  ({r['mean_H'] - base['mean_H']:+.3f})"
        print(f"  {r['condition']:<24}  {r['mean_H']:>9.3f}  {d:>9}  "
              f"{mean_len:>10.0f}")


if __name__ == "__main__":
    main()
