"""Fast MATH500 evaluation of head-ablated models, using vLLM.

Trick: instead of using forward-hooks to ablate heads (slow with HF generate
and incompatible with vLLM's CUDA graphs), we **bake the ablation into the
model weights** by zeroing the columns of every layer's o_proj corresponding
to the ablated head. This is mathematically identical to ablating the head
at the residual stream:

   attn_out_layer = z_concat @ o_proj.T
   z_concat shape: [..., n_heads * head_dim]
   o_proj.weight shape: [hidden_size, n_heads * head_dim]

   To remove head h, zero columns h*head_dim:(h+1)*head_dim of o_proj.weight.
   Then z_concat[..., h*head_dim:(h+1)*head_dim] @ zero = 0  ✓

For each ablation condition we:
  1. Snapshot the trained model into a temp dir
  2. Load + edit + save the safetensors
  3. Run vLLM eval on MATH500 (full 500 problems)
  4. Compute pass@1 and mean response length
  5. Cleanup the temp dir

Reuses the existing eval_timeseries grader.

Usage:
  python scripts/reasoning_head_analysis/ablation_eval_vllm.py \\
      --attribution results/.../pi1_step800_entropy_attribution.json \\
      --model models/grpo_pi1_math500_lr_increased_multi_val/global_step_800 \\
      --label pi1_step800 \\
      --output_dir results/reasoning_head_analysis/entropy_attribution/eval_vllm/
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer
from vllm import LLM, SamplingParams

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))

from rlvr.eval_timeseries.grader import extract_and_grade  # noqa: E402
from rlvr.eval_timeseries.prompts import build_prompt  # noqa: E402


# ─── Conditions ─────────────────────────────────────────────────────────

def build_conditions(attribution_path: str, k_top: int = 5,
                     k_random: int = 5, k_anti: int = 3,
                     seed: int = 42, n_layers: int = 28, n_heads: int = 12
                     ) -> List[Tuple[str, List[Tuple[int, int]]]]:
    with open(attribution_path) as f:
        d = json.load(f)
    head_scores = [((int(k.split(".")[0][1:]), int(k.split(".")[1][1:])), v)
                   for k, v in d["head_scores"].items()]
    head_scores.sort(key=lambda x: -x[1])
    top = [h for h, _ in head_scores[:k_top]]
    bottom_anti = [h for h, _ in head_scores[-k_anti:]]
    rng = random.Random(seed)
    excluded = set(top) | set(bottom_anti)
    available = [(L, h) for L in range(n_layers) for h in range(n_heads)
                 if (L, h) not in excluded]
    random_set = rng.sample(available, k_random)
    return [
        ("baseline", []),
        ("ablate_top1", top[:1]),
        ("ablate_top3", top[:3]),
        ("ablate_top5", top[:5]),
        (f"ablate_random{k_random}", random_set),
        (f"ablate_antientropy_top{k_anti}", bottom_anti),
    ], top, bottom_anti


# ─── Weight ablation ─────────────────────────────────────────────────────

def ablate_o_proj_weights(src_dir: Path, dst_dir: Path,
                          ablated_heads: List[Tuple[int, int]]):
    """Copy the model from src_dir to dst_dir, with ablated head columns
    zeroed in every layer's self_attn.o_proj.weight."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    config = AutoConfig.from_pretrained(src_dir)
    n_heads_total = config.num_attention_heads
    head_dim = config.hidden_size // n_heads_total

    # Copy non-weight files (config, tokenizer, etc.)
    for f in src_dir.iterdir():
        if f.suffix in (".safetensors",):
            continue
        if f.is_file():
            shutil.copy(f, dst_dir / f.name)

    # Load all safetensors, modify the o_proj weights, save
    for st_file in sorted(src_dir.glob("*.safetensors")):
        tensors = {}
        with safe_open(str(st_file), framework="pt") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                if "self_attn.o_proj.weight" in key:
                    # Identify the layer index from the key
                    # Qwen2 keys look like: model.layers.{L}.self_attn.o_proj.weight
                    layer_str = key.split("model.layers.")[1].split(".")[0]
                    layer = int(layer_str)
                    heads_in_this_layer = [h for (L, h) in ablated_heads if L == layer]
                    if heads_in_this_layer:
                        t = t.clone()  # make sure we own it
                        for h in heads_in_this_layer:
                            t[:, h * head_dim:(h + 1) * head_dim] = 0
                tensors[key] = t
        save_file(tensors, str(dst_dir / st_file.name))


# ─── Eval ────────────────────────────────────────────────────────────────

def load_math500(path: str = "data/math500.parquet"):
    """Returns list of {prompt, answer}."""
    import pandas as pd
    df = pd.read_parquet(path)
    out = []
    for row in df.itertuples():
        # verl-format parquet: prompt is a list[dict] with role/content; reward_model dict has ground_truth
        prompt_field = row.prompt
        if isinstance(prompt_field, (list, tuple)) or hasattr(prompt_field, "__iter__"):
            for msg in prompt_field:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    prompt_text = msg["content"]
                    break
            else:
                prompt_text = str(prompt_field)
        else:
            prompt_text = str(prompt_field)
        gt = row.reward_model.get("ground_truth") if isinstance(row.reward_model, dict) else None
        out.append({"prompt": prompt_text, "answer": gt})
    return out


def eval_one_condition(condition_name: str, ablated_heads: List[Tuple[int, int]],
                       src_model: Path, problems: list,
                       max_tokens: int, temperature: float, n_samples: int,
                       gpu_memory_utilization: float, prompt_variant: str):
    """Build temp model, run vLLM eval, return summary dict."""
    print(f"\n=== Condition: {condition_name} (ablate {[(L, h) for L, h in ablated_heads] or 'none'}) ===")
    t0 = time.time()
    if ablated_heads:
        tmp_dir = Path(f"/tmp/ablation_eval_{condition_name}_{int(time.time())}")
        ablate_o_proj_weights(src_model, tmp_dir, ablated_heads)
        model_path = str(tmp_dir)
    else:
        tmp_dir = None
        model_path = str(src_model)
    print(f"  model dir: {model_path}  ({time.time()-t0:.1f}s prep)")

    try:
        # Apply tokenizer chat template per the requested variant
        # (chat_suffix matches pi1 training format; chat_plain is the bare
        # MATH500 question with chat template; bare = no system prompt)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        formatted_prompts = [build_prompt(prompt_variant, p["prompt"], tokenizer)
                             for p in problems]
        if formatted_prompts:
            print(f"  prompt example (last 250 chars):\n    "
                  f"{formatted_prompts[0][-250:]!r}")

        llm = LLM(model=model_path,
                  gpu_memory_utilization=gpu_memory_utilization,
                  enforce_eager=True,  # keep numerics matched
                  dtype="float16")
        # logprobs=20: vLLM returns top-20 token logprobs per position. We use
        # this to compute approximate entropy. For sharp distributions (low H)
        # the top-20 captures essentially all probability, so the approximation
        # is tight. For very flat distributions (H near uniform-vocab max ~11.9)
        # the top-20 entropy saturates near log(20)≈3.0, so we lose precision
        # in the exploded regime — but we can still see the *direction* of the
        # ablation effect (ablation flattens vs sharpens the distribution).
        sp = SamplingParams(temperature=temperature, top_p=1.0,
                            max_tokens=max_tokens, n=n_samples,
                            logprobs=20)

        gt_answers = [p["answer"] for p in problems]
        t1 = time.time()
        outputs = llm.generate(formatted_prompts, sp)
        gen_time = time.time() - t1

        # Grade + compute approximate per-token entropy
        import math as _math
        per_problem_correct = []
        per_problem_lengths = []
        per_problem_entropies = []
        for out, gt in zip(outputs, gt_answers):
            sample_correct = []
            sample_lengths = []
            sample_entropies = []
            for sample in out.outputs:
                txt = sample.text
                _extracted, is_correct = extract_and_grade(txt, gt, "math")
                sample_correct.append(bool(is_correct))
                sample_lengths.append(len(txt))
                # Approximate entropy from top-20 logprobs at each token
                if sample.logprobs:
                    h_per_token = []
                    for step_lp in sample.logprobs:
                        if not step_lp:
                            continue
                        # step_lp: dict {token_id: Logprob(logprob, ...)}
                        lps = [v.logprob for v in step_lp.values()]
                        # convert to entropy (using these as if they were a
                        # full distribution — sums of exp(lp) ~= 1 for sharp)
                        ps = [_math.exp(lp) for lp in lps]
                        h = -sum(p * lp for p, lp in zip(ps, lps) if p > 0)
                        h_per_token.append(h)
                    if h_per_token:
                        sample_entropies.append(sum(h_per_token) / len(h_per_token))
            per_problem_correct.append(sample_correct)
            per_problem_lengths.append(sample_lengths)
            per_problem_entropies.append(sample_entropies)

        # Aggregate
        n_problems = len(per_problem_correct)
        n_per = len(per_problem_correct[0]) if per_problem_correct else 1
        total_correct = sum(sum(row) for row in per_problem_correct)
        total = sum(len(row) for row in per_problem_correct)

        def pass_k(k):
            k = min(k, n_per)
            hits = sum(any(row[:k]) for row in per_problem_correct)
            return hits / max(n_problems, 1)

        all_lengths = [L for sub in per_problem_lengths for L in sub]
        all_entropies = [h for sub in per_problem_entropies for h in sub]
        result = {
            "condition": condition_name,
            "ablated_heads": ablated_heads,
            "n_problems": n_problems,
            "n_samples": n_per,
            "pass1_avg": total_correct / max(total, 1),
            "pass1": pass_k(1),
            "pass2": pass_k(2),
            "pass4": pass_k(4),
            "pass8": pass_k(8),
            "mean_length_chars": sum(all_lengths) / max(len(all_lengths), 1),
            "median_length_chars": sorted(all_lengths)[len(all_lengths) // 2] if all_lengths else 0,
            "max_length_chars": max(all_lengths) if all_lengths else 0,
            "mean_approx_entropy_top20": (sum(all_entropies) / len(all_entropies)) if all_entropies else float("nan"),
            "gen_time_sec": gen_time,
        }
        print(f"  -> pass@1={result['pass1']:.3f}, "
              f"pass1_avg={result['pass1_avg']:.3f}, "
              f"mean_H≈={result['mean_approx_entropy_top20']:.3f} (top20), "
              f"mean_len={result['mean_length_chars']:.0f} chars  "
              f"(gen took {gen_time:.0f}s)")
    finally:
        # Free vLLM resources
        try:
            del llm
        except Exception:
            pass
        torch.cuda.empty_cache()
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir)

    return result


# ─── Main ────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attribution", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--math500_path", default="data/math500.parquet")
    p.add_argument("--max_tokens", type=int, default=3072)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--n_samples", type=int, default=1)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--max_problems", type=int, default=None,
                   help="Cap number of MATH500 problems (smoke test)")
    p.add_argument("--prompt_variant", default="chat_suffix",
                   choices=["chat_suffix", "chat_plain", "bare"],
                   help="chat_suffix matches pi1 training; chat_plain = just template")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load problems
    print(f"Loading MATH500 from {args.math500_path}")
    problems = load_math500(args.math500_path)
    if args.max_problems:
        problems = problems[:args.max_problems]
    print(f"  -> {len(problems)} problems")

    # Build conditions
    src_model = Path(args.model).resolve()
    config = AutoConfig.from_pretrained(src_model)
    conditions, top, bottom_anti = build_conditions(
        args.attribution, n_layers=config.num_hidden_layers,
        n_heads=config.num_attention_heads
    )
    print(f"\nTop entropy heads: {top}")
    print(f"Anti-entropy heads: {bottom_anti}")

    all_results = []
    for cond_name, ablate in conditions:
        try:
            r = eval_one_condition(cond_name, ablate, src_model, problems,
                                   args.max_tokens, args.temperature,
                                   args.n_samples, args.gpu_memory_utilization,
                                   args.prompt_variant)
            all_results.append(r)
        except Exception as e:
            print(f"  FAILED on {cond_name}: {e}")
            import traceback; traceback.print_exc()

    out_path = out_dir / f"{args.label}_ablation_eval.json"
    with open(out_path, "w") as f:
        json.dump({
            "label": args.label,
            "model": args.model,
            "attribution_input": args.attribution,
            "n_problems": len(problems),
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "n_samples": args.n_samples,
            "prompt_variant": args.prompt_variant,
            "results": all_results,
        }, f, indent=2)
    print(f"\nSaved to {out_path}")

    # Summary
    print(f"\n=== Summary for {args.label} ===")
    print(f"{'Condition':<26}  {'pass@1':>7}  {'pass1_avg':>10}  {'mean H≈':>9}  {'mean len':>10}")
    base = next((r for r in all_results if r['condition'] == 'baseline'), None)
    for r in all_results:
        d = ""
        if base is not None and r['condition'] != 'baseline':
            d = f"  (Δacc={r['pass1'] - base['pass1']:+.3f}, ΔH={r['mean_approx_entropy_top20'] - base['mean_approx_entropy_top20']:+.3f})"
        print(f"  {r['condition']:<24}  {r['pass1']:>7.3f}  "
              f"{r['pass1_avg']:>10.3f}  {r['mean_approx_entropy_top20']:>9.3f}  "
              f"{r['mean_length_chars']:>10.0f}{d}")


if __name__ == "__main__":
    main()
