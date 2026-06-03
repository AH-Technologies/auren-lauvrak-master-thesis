"""Position-averaged + chat-template aware entropy attribution.

Improvements over v1 (entropy_attribution.py):
  1. Applies the tokenizer chat template (matches verl training format)
  2. Optionally appends the pi1 training suffix (--prompt_variant chat_suffix)
  3. Generates a real response and attributes over MULTIPLE response positions
     instead of just the last prompt token
  4. Outputs per-component attribution averaged across rollout positions —
     much more representative of the head's role during inference

Pipeline per prompt:
  1. Apply chat template (chat_suffix or chat_plain)
  2. Generate ~100 response tokens with the trained model (HF, T=0.6 sampling)
  3. Cache base activations on full (prompt + response) sequence
  4. Forward trained on (prompt + response), retain grads on per-component outputs
  5. Compute entropy at each response position, sum
  6. Backward through summed entropy
  7. Per-component attribution = (grad × (a_trained - a_base)).sum()
     This integrates contribution to entropy across all rollout positions.

Usage:
  python scripts/reasoning_head_analysis/entropy_attribution_v2.py \\
      --trained_model models/grpo_pi1_math500_lr_increased_multi_val/global_step_800 \\
      --label pi1_step800_chat_suffix \\
      --prompt_variant chat_suffix \\
      --output_dir results/reasoning_head_analysis/entropy_attribution/v2/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import transformer_lens as tl
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rlvr.eval_timeseries.prompts import build_prompt  # noqa: E402
from measure_ablation_entropy import DEFAULT_PROMPTS  # noqa: E402
from ablation_eval_vllm import load_math500  # noqa: E402


def load_model(checkpoint_path: str, base_template: str = "Qwen/Qwen2.5-1.5B"):
    hf = AutoModelForCausalLM.from_pretrained(checkpoint_path, torch_dtype=torch.float16)
    model = tl.HookedTransformer.from_pretrained(
        base_template, hf_model=hf, device="cuda",
        fold_ln=False, center_writing_weights=False, center_unembed=False,
        dtype=torch.float16,
    )
    model.set_use_attn_result(True)
    return model


def hook_names_for(model) -> List[str]:
    names = []
    for L in range(model.cfg.n_layers):
        names.append(f"blocks.{L}.attn.hook_result")
        names.append(f"blocks.{L}.hook_mlp_out")
    return names


def cache_base_activations(base, tokens, hook_names):
    with torch.no_grad():
        _, cache = base.run_with_cache(tokens, names_filter=hook_names)
    return {n: cache[n].detach().float() for n in hook_names}


def generate_response(trained, prompt_str, n_response_tokens, temperature):
    """Use TL's generate to produce a response from the trained model.

    NB: TL's generate runs under torch.inference_mode() internally; the
    resulting tensor cannot be used in a backward pass. We clone it to
    break the inference-mode taint before the gradient-tracking forward.
    """
    prompt_tokens = trained.to_tokens(prompt_str)
    with torch.no_grad():
        full_tokens = trained.generate(
            prompt_tokens, max_new_tokens=n_response_tokens,
            temperature=temperature, top_p=1.0,
            verbose=False, return_type="tokens",
        )
    return prompt_tokens.clone(), full_tokens.clone()


def attribute_one_prompt(trained, base_acts, full_tokens, prompt_len,
                          hook_names):
    """Attribute over response positions. Returns (head_scores, mlp_scores, mean_H)."""
    saved = {}

    def make_hook(name):
        def hook_fn(act, hook):
            act.retain_grad()
            saved[name] = act
            return act
        return hook_fn

    fwd_hooks = [(name, make_hook(name)) for name in hook_names]

    # Forward through trained with grad tracking
    logits = trained.run_with_hooks(full_tokens, fwd_hooks=fwd_hooks)

    # Compute entropy at each response position (positions prompt_len .. end-1
    # predict tokens at prompt_len+1 .. end). Use logits at indices
    # prompt_len-1 .. end-2 — these are the response-token predictions.
    # For our purposes, sum entropy over the response prediction positions.
    n_total = full_tokens.shape[1]
    n_response = n_total - prompt_len
    # logits shape: [batch=1, seq, vocab]
    # response prediction logits: indices [prompt_len-1 .. prompt_len + n_response - 2]
    response_logits = logits[0, prompt_len - 1: prompt_len - 1 + n_response, :].float()
    log_probs = torch.log_softmax(response_logits, dim=-1)
    probs = torch.exp(log_probs)
    contrib = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
    entropy_per_pos = -contrib.sum(dim=-1)  # [n_response]
    H_total = entropy_per_pos.sum()  # scalar — sum across all response positions
    mean_H = entropy_per_pos.mean().item()

    trained.zero_grad(set_to_none=True)
    H_total.backward()

    head_scores: Dict[Tuple[int, int], float] = {}
    mlp_scores: Dict[int, float] = {}

    for name, act in saved.items():
        grad = act.grad
        if grad is None:
            continue
        diff = act.detach().float() - base_acts[name]
        prod = grad.float() * diff
        if "attn.hook_result" in name:
            layer = int(name.split(".")[1])
            per_head = prod.sum(dim=(0, 1, 3))  # [n_heads]
            for h in range(per_head.shape[0]):
                head_scores[(layer, h)] = per_head[h].item()
        elif "hook_mlp_out" in name:
            layer = int(name.split(".")[1])
            mlp_scores[layer] = prod.sum().item()

    # Normalize by n_response so attribution is "per-token mean" not "summed"
    head_scores = {k: v / n_response for k, v in head_scores.items()}
    mlp_scores = {k: v / n_response for k, v in mlp_scores.items()}
    return head_scores, mlp_scores, mean_H, n_response


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="Qwen/Qwen2.5-Math-1.5B")
    p.add_argument("--trained_model", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--n_prompts", type=int, default=50)
    p.add_argument("--prompts_source", default="math500",
                   choices=["math500", "default20"],
                   help="math500 = sample N from data/math500.parquet (default); "
                        "default20 = use the 20 hand-picked DEFAULT_PROMPTS")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_response_tokens", type=int, default=100,
                   help="Number of tokens to generate and attribute over")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--prompt_variant", default="chat_suffix",
                   choices=["chat_suffix", "chat_plain", "bare"])
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading base: {args.base_model}")
    base = load_model(args.base_model)
    print(f"Loading trained: {args.trained_model}")
    trained = load_model(args.trained_model)
    tokenizer = trained.tokenizer

    hook_names = hook_names_for(trained)

    if args.prompts_source == "math500":
        all_problems = load_math500("data/math500.parquet")
        import random as _rng
        rng = _rng.Random(args.seed)
        sampled = rng.sample(all_problems, min(args.n_prompts, len(all_problems)))
        # MATH500 prompts are bare questions (no boxed suffix). build_prompt
        # adds the suffix when prompt_variant=chat_suffix.
        prompts_stripped = [p["prompt"] for p in sampled]
        print(f"Sampled {len(prompts_stripped)} problems from MATH500 (seed={args.seed})")
    else:
        prompts = DEFAULT_PROMPTS[:args.n_prompts]
        SUFFIX = " Let's think step by step and output the final answer within \\boxed{}."
        prompts_stripped = [p.replace(SUFFIX, "").rstrip() for p in prompts]
        print(f"Using {len(prompts_stripped)} hand-picked DEFAULT_PROMPTS")

    formatted_prompts = [build_prompt(args.prompt_variant, p, tokenizer)
                         for p in prompts_stripped]
    print(f"Variant: {args.prompt_variant}, n_response={args.n_response_tokens}")
    print(f"Example prompt (last 200 chars):\n  {formatted_prompts[0][-200:]!r}")

    head_scores_agg: Dict[Tuple[int, int], List[float]] = {}
    mlp_scores_agg: Dict[int, List[float]] = {}
    H_values: List[float] = []
    n_response_values: List[int] = []

    for i, prompt_str in enumerate(formatted_prompts):
        print(f"  prompt {i+1}/{len(formatted_prompts)} ...", flush=True)
        prompt_tokens, full_tokens = generate_response(
            trained, prompt_str, args.n_response_tokens, args.temperature
        )
        prompt_len = prompt_tokens.shape[1]
        base_acts = cache_base_activations(base, full_tokens, hook_names)
        sc_h, sc_m, mean_H, n_resp = attribute_one_prompt(
            trained, base_acts, full_tokens, prompt_len, hook_names
        )
        H_values.append(mean_H)
        n_response_values.append(n_resp)
        for k, v in sc_h.items():
            head_scores_agg.setdefault(k, []).append(v)
        for k, v in sc_m.items():
            mlp_scores_agg.setdefault(k, []).append(v)
        del base_acts
        torch.cuda.empty_cache()

    head_means = {k: sum(vs) / len(vs) for k, vs in head_scores_agg.items()}
    mlp_means = {k: sum(vs) / len(vs) for k, vs in mlp_scores_agg.items()}
    sorted_heads = sorted(head_means.items(), key=lambda x: -x[1])
    sorted_mlps = sorted(mlp_means.items(), key=lambda x: -x[1])

    print("\n=== Top 15 entropy-driving heads (positive) ===")
    for (L, h), s in sorted_heads[:15]:
        print(f"  L{L:>2}.H{h:>2}: {s:+.4f}")
    print("\n=== Bottom 5 (most negative) ===")
    for (L, h), s in sorted_heads[-5:]:
        print(f"  L{L:>2}.H{h:>2}: {s:+.4f}")
    print("\n=== Top 5 entropy-driving MLPs ===")
    for L, s in sorted_mlps[:5]:
        print(f"  L{L:>2}.MLP: {s:+.4f}")
    print("\n=== Bottom 5 MLPs ===")
    for L, s in sorted_mlps[-5:]:
        print(f"  L{L:>2}.MLP: {s:+.4f}")

    out = {
        "label": args.label,
        "base_model": args.base_model,
        "trained_model": args.trained_model,
        "n_prompts": len(prompts_stripped),
        "n_response_tokens": args.n_response_tokens,
        "temperature": args.temperature,
        "prompt_variant": args.prompt_variant,
        "mean_response_entropy": sum(H_values) / len(H_values),
        "mean_n_response_actual": sum(n_response_values) / len(n_response_values),
        "head_scores": {f"L{k[0]}.H{k[1]}": v for k, v in head_means.items()},
        "mlp_scores": {f"L{k}.MLP": v for k, v in mlp_means.items()},
        "top_20_heads": [{"layer": k[0], "head": k[1], "score": s}
                         for k, s in sorted_heads[:20]],
        "bottom_10_heads": [{"layer": k[0], "head": k[1], "score": s}
                            for k, s in sorted_heads[-10:]],
        "top_5_mlps": [{"layer": k, "score": s} for k, s in sorted_mlps[:5]],
        "bottom_5_mlps": [{"layer": k, "score": s} for k, s in sorted_mlps[-5:]],
    }
    json_path = out_dir / f"{args.label}_entropy_attribution_v2.json"
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {json_path}")


if __name__ == "__main__":
    main()
