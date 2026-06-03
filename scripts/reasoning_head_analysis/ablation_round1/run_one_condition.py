"""Run one ablation/amplification condition end-to-end and write a JSON result.

Reads a single condition spec from stdin (one JSON object), applies the weight
modifications to a temp dir, runs vLLM over each (dataset, variant) cell with
both greedy (T=0, n=1) and sampled (T=0.6, n=N_SAMPLES) passes, and writes
one result JSON per cell into the output directory.

Spec schema (one condition = one JSON object):
{
  "sub_exp":     "A",                   # "A", "A_noise", "B", "C", "D", "E", "L27"
  "label":       "pi1_ablate_top3",     # unique condition name
  "model_label": "pi1",                 # head_sets.LABEL_TO_MODEL_PATH key
  "model_path":  "/abs/path/...",       # explicit path (overrides label)
  "head_mods":   [[L,H,scale], ...],    # head scaling
  "mlp_mods":    [[L,scale], ...],      # MLP scaling
  "datasets":    ["math500","aime24","gpqa"],
  "variants":    ["chat_suffix","chat_plain"],
  "n_sampled":   8,
  "temperature": 0.6,
  "max_tokens":  3072,
  "gpu_memory_utilization": 0.85,
  "output_dir":  "results/.../raw"
}

Output: one JSON file per (dataset, variant) at
  {output_dir}/{label}_{dataset}_{variant}.json

Idempotent: skips cells whose output already exists.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rlvr.eval_timeseries.grader import extract_and_grade  # noqa: E402
from rlvr.eval_timeseries.prompts import build_prompt  # noqa: E402
from rlvr.eval_timeseries import datasets as _ds  # noqa: E402
from apply_weight_mods import apply_weight_mods  # noqa: E402


def _load_dataset(name: str):
    if name == "math500":
        rows = _ds.load_math500()
    elif name == "aime24":
        rows = _ds.load_aime24()
    elif name in ("gpqa", "gpqa_diamond"):
        rows = _ds.load_gpqa_diamond()
    else:
        raise ValueError(f"unknown dataset {name}")
    out = []
    for r in rows:
        atype = "math" if r["answer_type"] == "boxed" else "mcq"
        out.append({"prompt": r["question"], "answer": r["answer"],
                    "answer_type": atype})
    return out


def _pass_k(per_problem_correct: list[list[bool]], k: int) -> float:
    """Fraction of problems with at least one correct in the first k samples."""
    n = len(per_problem_correct)
    if n == 0:
        return 0.0
    hits = sum(any(row[:k]) for row in per_problem_correct)
    return hits / n


def _generate_and_score(llm, prompts, gt_answers, gt_types, sampling_params):
    """Run one vLLM batch and compute per-problem correctness + lengths."""
    outputs = llm.generate(prompts, sampling_params)
    per_problem_correct = []
    per_problem_lengths = []
    per_problem_top20_entropies = []
    for out, gt, gt_type in zip(outputs, gt_answers, gt_types):
        sample_correct, sample_lengths, sample_top20 = [], [], []
        for sample in out.outputs:
            txt = sample.text
            _e, is_correct = extract_and_grade(txt, gt, gt_type)
            sample_correct.append(bool(is_correct))
            sample_lengths.append(len(txt))
            if sample.logprobs:
                h_per_token = []
                for step_lp in sample.logprobs:
                    if not step_lp:
                        continue
                    lps = [v.logprob for v in step_lp.values()]
                    ps = [math.exp(lp) for lp in lps]
                    h = -sum(p * lp for p, lp in zip(ps, lps) if p > 0)
                    h_per_token.append(h)
                if h_per_token:
                    sample_top20.append(sum(h_per_token) / len(h_per_token))
        per_problem_correct.append(sample_correct)
        per_problem_lengths.append(sample_lengths)
        per_problem_top20_entropies.append(sample_top20)
    return per_problem_correct, per_problem_lengths, per_problem_top20_entropies


def run_one_condition(spec: dict) -> None:
    out_dir = Path(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    label = spec["label"]

    # Decide which cells still need running
    cells_to_run = []
    for ds in spec["datasets"]:
        for var in spec["variants"]:
            target = out_dir / f"{label}_{ds}_{var}.json"
            if target.exists():
                print(f"[skip] {target.name} exists")
                continue
            cells_to_run.append((ds, var))
    if not cells_to_run:
        print(f"[skip] all cells already done for {label}")
        return

    # Apply weight modifications once → temp model dir
    src = Path(spec["model_path"]).resolve()
    head_mods = spec.get("head_mods", []) or []
    mlp_mods = spec.get("mlp_mods", []) or []
    if head_mods or mlp_mods:
        tmp_dir = Path(f"/tmp/abl_round1_{label}_{int(time.time())}")
        print(f"  building modified weights -> {tmp_dir}")
        apply_weight_mods(src, tmp_dir, head_mods, mlp_mods)
        model_path = str(tmp_dir)
    else:
        tmp_dir = None
        model_path = str(src)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        llm = LLM(model=model_path,
                  gpu_memory_utilization=spec.get("gpu_memory_utilization", 0.85),
                  enforce_eager=True, dtype="float16",
                  max_model_len=spec.get("max_model_len", 4096))

        n_sampled = int(spec.get("n_sampled", 8))
        max_tokens = int(spec.get("max_tokens", 3072))
        temperature = float(spec.get("temperature", 0.6))

        sp_greedy = SamplingParams(temperature=0.0, top_p=1.0,
                                   max_tokens=max_tokens, n=1, logprobs=20)
        sp_sample = SamplingParams(temperature=temperature, top_p=1.0,
                                   max_tokens=max_tokens, n=n_sampled,
                                   logprobs=20)

        for ds_name, var_name in cells_to_run:
            print(f"  cell: {ds_name} / {var_name}")
            problems = _load_dataset(ds_name)
            prompts = [build_prompt(var_name, p["prompt"], tokenizer)
                       for p in problems]
            gt = [p["answer"] for p in problems]
            gtt = [p["answer_type"] for p in problems]

            t0 = time.time()
            g_correct, g_lengths, _ = _generate_and_score(
                llm, prompts, gt, gtt, sp_greedy)
            t_greedy = time.time() - t0

            t0 = time.time()
            s_correct, s_lengths, s_top20 = _generate_and_score(
                llm, prompts, gt, gtt, sp_sample)
            t_sample = time.time() - t0

            n_problems = len(g_correct)
            acc_greedy = sum(row[0] for row in g_correct) / max(n_problems, 1)
            mean_len_greedy = (sum(L for sub in g_lengths for L in sub)
                               / max(sum(len(sub) for sub in g_lengths), 1))
            total_samples = sum(len(row) for row in s_correct)
            total_correct = sum(sum(row) for row in s_correct)
            mean_len_sample = (sum(L for sub in s_lengths for L in sub)
                               / max(sum(len(sub) for sub in s_lengths), 1))
            mean_h_top20 = (sum(h for sub in s_top20 for h in sub)
                            / max(sum(len(sub) for sub in s_top20), 1))

            result = {
                "label": label,
                "sub_exp": spec.get("sub_exp"),
                "model_label": spec.get("model_label"),
                "model_path": str(src),
                "dataset": ds_name,
                "variant": var_name,
                "head_mods": head_mods,
                "mlp_mods": mlp_mods,
                "n_problems": n_problems,
                "n_sampled": n_sampled,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "acc_greedy": acc_greedy,
                "mean_len_greedy": mean_len_greedy,
                "pass1_avg": total_correct / max(total_samples, 1),
                "pass1": _pass_k(s_correct, 1),
                "pass2": _pass_k(s_correct, 2),
                "pass4": _pass_k(s_correct, 4),
                "pass8": _pass_k(s_correct, 8),
                "mean_len_sample": mean_len_sample,
                "mean_approx_entropy_top20": mean_h_top20,
                "gen_time_greedy_s": t_greedy,
                "gen_time_sample_s": t_sample,
            }
            target = out_dir / f"{label}_{ds_name}_{var_name}.json"
            with open(target, "w") as f:
                json.dump(result, f, indent=2)
            print(f"    -> acc_greedy={acc_greedy:.3f} pass@1={result['pass1']:.3f} "
                  f"pass@8={result['pass8']:.3f} ({t_greedy+t_sample:.0f}s)")

    finally:
        try:
            del llm
        except Exception:
            pass
        torch.cuda.empty_cache()
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True,
                    help="Path to a JSON spec file (or '-' for stdin)")
    args = ap.parse_args()
    if args.spec == "-":
        spec = json.load(sys.stdin)
    else:
        with open(args.spec) as f:
            spec = json.load(f)
    run_one_condition(spec)


if __name__ == "__main__":
    main()
