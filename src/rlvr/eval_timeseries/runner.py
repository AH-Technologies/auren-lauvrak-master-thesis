"""Per-checkpoint eval loop.

`run_one_checkpoint` loads a vLLM instance for a single (model, checkpoint),
sweeps {dataset × variant × sampling_mode}, and writes one parquet of
per-(problem, sample) results.

Sampling modes:
  - greedy: temperature=0, n=1 (sample_idx=0, sampling='greedy')
  - sample: temperature=cfg.sample_temp, n=cfg.n_samples (sample_idx=0..n-1)

To keep responses readable for qualitative review without blowing up disk,
we store a response *tail* — longer for greedy (2500 chars), shorter for
each sampled rollout (1200 chars). Both are deterministic suffixes of the
full output, so qualitative scripts can grep across them.
"""
from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import pandas as pd
from transformers import AutoConfig, AutoTokenizer
from vllm import LLM, SamplingParams

from rlvr.eval_timeseries import datasets as _ds
from rlvr.eval_timeseries import prompts as _pr
from rlvr.eval_timeseries.grader import extract_and_grade


@dataclasses.dataclass
class EvalConfig:
    datasets: tuple[str, ...] = ("math500", "aime24", "gpqa")
    variants: tuple[str, ...] = ("chat_suffix", "chat_plain", "bare")
    max_tokens: int = 8192
    sample_temp: float = 0.6
    sample_top_p: float = 0.95
    n_samples: int = 8
    tp: int = 1
    gpu_memory_utilization: float = 0.9
    greedy_tail_chars: int = 2500
    sample_tail_chars: int = 1200
    max_samples_per_dataset: int | None = None  # for smoke tests


def _tail(text: str, n: int) -> str:
    return text[-n:] if len(text) > n else text


def _accuracies(per_sample_correct: list[list[bool]]) -> dict:
    """Compute pass@k metrics from a list-of-lists of per-sample correctness.

    Input: per_sample_correct[i] = [bool for each sample of problem i].
    Returns pass1_avg (sample-mean over all generations) and pass_k for
    k in {1, 2, 4, 8} where pass@k is the fraction of problems with at
    least one correct sample within the first k samples.
    """
    n_problems = len(per_sample_correct)
    if n_problems == 0:
        return {"pass1_avg": 0.0, "pass1": 0.0, "pass2": 0.0, "pass4": 0.0, "pass8": 0.0}
    n_per = len(per_sample_correct[0])

    def pass_k(k: int) -> float:
        k = min(k, n_per)
        hits = sum(any(row[:k]) for row in per_sample_correct)
        return hits / n_problems

    total_correct = sum(sum(row) for row in per_sample_correct)
    total = sum(len(row) for row in per_sample_correct)
    return {
        "pass1_avg": total_correct / max(total, 1),
        "pass1": pass_k(1),
        "pass2": pass_k(2),
        "pass4": pass_k(4),
        "pass8": pass_k(8),
    }


def run_one_checkpoint(
    model_name: str,
    model_path: str,
    checkpoint_label: str,
    step: int,
    output_dir: Path,
    config: EvalConfig,
    log: callable = print,
) -> Path:
    """Eval one checkpoint, write parquet, return its path.

    `model_name` is the friendly name we use to group rows. `model_path` is
    what we hand to vLLM (a local directory or HF id). `checkpoint_label` is
    the leaf directory name (e.g. 'global_step_400').
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{checkpoint_label}.parquet"

    log(f"[{model_name}/{checkpoint_label}] loading vLLM …")
    t_load = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # Clamp max_model_len to the model's trained context. pi1 models are
    # Qwen2.5-Math-1.5B which has max_position_embeddings=4096 — asking
    # vLLM for more raises a pydantic ValidationError. We also shrink
    # max_tokens so the prompt budget (max_model_len - max_tokens) stays
    # non-negative; if a prompt happens to be longer, the request is
    # rejected, which is the right failure mode.
    hf_cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model_cap = getattr(hf_cfg, "max_position_embeddings", None)
    wanted = config.max_tokens + 1024
    max_model_len = min(wanted, model_cap) if model_cap else wanted
    max_tokens = min(config.max_tokens, max_model_len - 512)
    if max_tokens != config.max_tokens:
        log(
            f"[{model_name}/{checkpoint_label}] clamped max_tokens "
            f"{config.max_tokens} → {max_tokens} (model cap {model_cap})"
        )

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        tensor_parallel_size=config.tp,
        gpu_memory_utilization=config.gpu_memory_utilization,
        max_model_len=max_model_len,
        enforce_eager=False,
        trust_remote_code=True,
        disable_custom_all_reduce=True,
    )
    log(f"[{model_name}/{checkpoint_label}] loaded in {time.time()-t_load:.0f}s")

    # Load all datasets once. Gated datasets (e.g. GPQA without HF token)
    # are reported and skipped — we don't want a single missing dataset to
    # tank an 8-checkpoint sweep.
    problems: dict[str, list[dict]] = {}
    for ds in config.datasets:
        try:
            problems[ds] = _ds.load(ds)
        except Exception as e:
            log(f"[{model_name}/{checkpoint_label}] SKIP dataset {ds}: {e}")
    if config.max_samples_per_dataset is not None:
        problems = {k: v[: config.max_samples_per_dataset] for k, v in problems.items()}
    for ds_name, probs in problems.items():
        log(f"[{model_name}/{checkpoint_label}] {ds_name}: {len(probs)} problems")

    rows: list[dict] = []

    for ds_name, probs in problems.items():
        for variant in config.variants:
            prompts = [_pr.build_prompt(variant, p["question"], tokenizer) for p in probs]

            # Greedy pass
            t0 = time.time()
            greedy_sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens)
            greedy_out = llm.generate(prompts, greedy_sp, use_tqdm=False)
            log(
                f"[{model_name}/{checkpoint_label}] {ds_name}/{variant} greedy "
                f"done in {time.time()-t0:.0f}s"
            )
            for i, out in enumerate(greedy_out):
                resp = out.outputs[0].text
                extracted, ok = extract_and_grade(resp, probs[i]["answer"], probs[i]["answer_type"])
                rows.append(
                    {
                        "model": model_name,
                        "checkpoint": checkpoint_label,
                        "step": step,
                        "dataset": ds_name,
                        "variant": variant,
                        "sampling": "greedy",
                        "sample_idx": 0,
                        "problem_idx": i,
                        "gold": probs[i]["answer"],
                        "extracted": extracted,
                        "correct": ok,
                        "response_len": len(resp),
                        "response_tail": _tail(resp, config.greedy_tail_chars),
                    }
                )

            # Sampling pass
            if config.n_samples > 0:
                t0 = time.time()
                sample_sp = SamplingParams(
                    temperature=config.sample_temp,
                    top_p=config.sample_top_p,
                    max_tokens=max_tokens,
                    n=config.n_samples,
                    seed=12345,
                )
                sample_out = llm.generate(prompts, sample_sp, use_tqdm=False)
                log(
                    f"[{model_name}/{checkpoint_label}] {ds_name}/{variant} "
                    f"sample n={config.n_samples} done in {time.time()-t0:.0f}s"
                )
                for i, out in enumerate(sample_out):
                    for s_idx, sub in enumerate(out.outputs):
                        resp = sub.text
                        extracted, ok = extract_and_grade(
                            resp, probs[i]["answer"], probs[i]["answer_type"]
                        )
                        rows.append(
                            {
                                "model": model_name,
                                "checkpoint": checkpoint_label,
                                "step": step,
                                "dataset": ds_name,
                                "variant": variant,
                                "sampling": "sample",
                                "sample_idx": s_idx,
                                "problem_idx": i,
                                "gold": probs[i]["answer"],
                                "extracted": extracted,
                                "correct": ok,
                                "response_len": len(resp),
                                "response_tail": _tail(resp, config.sample_tail_chars),
                            }
                        )

    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    log(f"[{model_name}/{checkpoint_label}] wrote {out_path} ({len(df)} rows)")

    # Help with GPU memory between checkpoints in case the worker keeps going.
    del llm
    try:
        import torch  # local import; not always present at module import time

        torch.cuda.empty_cache()
    except Exception:
        pass

    return out_path
