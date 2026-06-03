"""Re-measure pi1-arm full-vocab entropy across every checkpoint using
the full-length generation pipeline (vLLM gen up to max_tokens=3072 +
HF teacher-forcing).

Replaces the 100-token-response numbers used in the existing entropy
evolution plot for the 3 pi1-variant models.

Models: pi1, pi1_noent, pi1_nosuffix
Steps:  100, 200, ..., 800
Variants: chat_suffix, chat_plain

Output: results/reasoning_head_analysis/evolution_thesis/entropy_fullgen/{arm}/{variant}/summary.json
  with same {steps, mean_response_entropy_per_step} format as the existing
  pipeline so the plot script can consume it directly.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import statistics
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "ablation_round1"))

# arm_dir → model directory under models/
ARM_DIR_TO_MODEL = {
    "pi1":          "grpo_pi1_math500_lr_increased_multi_val",
    "pi1_noent":    "grpo_pi1_math500_v2_noent",
    "pi1_nosuffix": "grpo_pi1_nosuffix_math500_v2",
}
STEPS = [100, 200, 300, 400, 500, 600, 700, 800]
VARIANTS = ["chat_suffix", "chat_plain"]


def _run_cell(arm: str, step: int, variant: str, output_dir: str,
              n_prompts: int, max_tokens: int, temperature: float,
              gpu_memory_utilization: float):
    """Subprocess: load checkpoint, gen with vLLM, teacher-force with HF."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from vllm import LLM, SamplingParams
    from rlvr.eval_timeseries.prompts import build_prompt
    from rlvr.eval_timeseries import datasets as _ds

    model_dir = ARM_DIR_TO_MODEL[arm]
    model_path = str(PROJECT / "models" / model_dir / f"global_step_{step}")
    out_path = Path(output_dir) / arm / variant / f"step_{step}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"[skip] {arm}/step_{step}/{variant} (exists)")
        return

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    rng = random.Random(42)
    math_rows = _ds.load_math500()
    sampled = rng.sample(math_rows, min(n_prompts, len(math_rows)))
    formatted = [build_prompt(variant, r["question"], tokenizer) for r in sampled]

    print(f"=== {arm}/step_{step}/{variant}: vLLM gen ({len(formatted)} prompts) ===")
    llm = LLM(model=model_path, gpu_memory_utilization=gpu_memory_utilization,
              enforce_eager=True, dtype="float16", max_model_len=4096)
    sp = SamplingParams(temperature=temperature, top_p=1.0,
                        max_tokens=max_tokens, n=1)
    outs = llm.generate(formatted, sp)
    completions = [o.outputs[0].text for o in outs]
    mean_gen_len = sum(len(c) for c in completions) / max(len(completions), 1)
    print(f"  mean gen length = {mean_gen_len:.0f} chars")
    del llm
    torch.cuda.empty_cache()

    print(f"=== {arm}/step_{step}/{variant}: HF teacher-forcing ===")
    model_hf = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map="cuda")
    model_hf.eval()

    per_response_H = []
    for prompt_str, completion in zip(formatted, completions):
        if not completion:
            per_response_H.append(float("nan"))
            continue
        prompt_ids = tokenizer(prompt_str, return_tensors="pt").input_ids
        full_text = prompt_str + completion
        full_ids = tokenizer(full_text, return_tensors="pt").input_ids.to(model_hf.device)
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
            contrib = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
            entropy_per_token = -contrib.sum(dim=-1)
            entropy_per_token = entropy_per_token[torch.isfinite(entropy_per_token)]
            if entropy_per_token.numel() == 0:
                per_response_H.append(float("nan"))
            else:
                per_response_H.append(entropy_per_token.mean().item())

    valid = [h for h in per_response_H if h == h]
    mean_H = statistics.mean(valid) if valid else float("nan")
    print(f"  mean H = {mean_H:.3f} nats ({len(valid)} valid)")

    out = {
        "arm": arm, "step": step, "variant": variant,
        "n_prompts": len(formatted), "n_valid": len(valid),
        "max_tokens": max_tokens, "temperature": temperature,
        "mean_response_entropy_full_vocab": mean_H,
        "mean_completion_length_chars": mean_gen_len,
        "per_response_H": per_response_H,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  -> saved {out_path}")
    del model_hf
    torch.cuda.empty_cache()


def _build_summary(output_dir: Path):
    """Aggregate per-step JSONs into summary.json files matching the
    existing plot script's expected schema:
      {steps: [...], mean_response_entropy_per_step: [...]}
    """
    for arm in ARM_DIR_TO_MODEL:
        for variant in VARIANTS:
            vdir = output_dir / arm / variant
            if not vdir.exists():
                continue
            entries = []
            for sj in sorted(vdir.glob("step_*.json")):
                with open(sj) as f:
                    d = json.load(f)
                entries.append((d["step"], d["mean_response_entropy_full_vocab"]))
            entries.sort()
            if not entries:
                continue
            summary = {
                "arm": arm, "variant": variant,
                "steps": [e[0] for e in entries],
                "mean_response_entropy_per_step": [e[1] for e in entries],
            }
            with open(vdir / "summary.json", "w") as f:
                json.dump(summary, f, indent=2)
            print(f"  summary: {arm}/{variant} ({len(entries)} steps)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir",
                    default="results/reasoning_head_analysis/evolution_thesis/entropy_fullgen",
                    type=Path)
    ap.add_argument("--n_prompts", type=int, default=50)
    ap.add_argument("--max_tokens", type=int, default=3072)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--chunk_id", type=int, default=0)
    ap.add_argument("--n_chunks", type=int, default=1)
    ap.add_argument("--summarize_only", action="store_true")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cells = []
    for arm in ARM_DIR_TO_MODEL:
        for step in STEPS:
            for variant in VARIANTS:
                cells.append((arm, step, variant))

    if not args.summarize_only:
        my_cells = [c for i, c in enumerate(cells) if i % args.n_chunks == args.chunk_id]
        print(f"=== chunk {args.chunk_id}/{args.n_chunks}: {len(my_cells)}/{len(cells)} cells ===")
        ctx = mp.get_context("spawn")
        for arm, step, variant in my_cells:
            child = ctx.Process(target=_run_cell,
                                args=(arm, step, variant, str(args.output_dir),
                                      args.n_prompts, args.max_tokens, args.temperature,
                                      args.gpu_memory_utilization))
            child.start()
            child.join()
            if child.exitcode != 0:
                print(f"  ! cell failed (exit {child.exitcode}): {arm}/{step}/{variant}")

    print("\n=== Building per-arm summary.json files ===")
    _build_summary(args.output_dir)


if __name__ == "__main__":
    main()
