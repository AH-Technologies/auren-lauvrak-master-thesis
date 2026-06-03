#!/usr/bin/env python3
"""Multi-GPU dispatcher for the time-series eval.

One worker process per GPU. Each worker pulls (model, checkpoint) jobs from
a shared queue, loads vLLM on its pinned GPU, runs every (dataset × variant
× sampling) combination, writes a parquet, then moves on.

The dispatcher is the main process: it builds the job list, spawns workers,
waits, and at the end calls `summarize.build_summary` to produce the
flattened summary.parquet that the plot script consumes.

Usage:
    python scripts/rlvr/run_eval_timeseries.py \
        --models models/grpo_pi1_nosuffix_math500_v2 \
                 models/grpo_pi1_math500_lr_increased_multi_val \
        --output-dir results/eval_timeseries \
        --n-gpus 4 --n-samples 8 --max-tokens 8192
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import re
import sys
import traceback
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))


def _parse_step(checkpoint_name: str) -> int:
    """Extract integer step from a checkpoint dir name like 'global_step_400'."""
    m = re.search(r"(\d+)$", checkpoint_name)
    return int(m.group(1)) if m else -1


def _enumerate_jobs(model_dirs: list[Path]) -> list[dict]:
    """Find every {global_step_*} under each model dir."""
    jobs = []
    for mdir in model_dirs:
        if not mdir.exists():
            print(f"WARNING: {mdir} missing, skipping")
            continue
        for ckpt in sorted(mdir.iterdir()):
            if not ckpt.is_dir() or not (ckpt / "config.json").exists():
                continue
            jobs.append(
                {
                    "model_name": mdir.name,
                    "model_path": str(ckpt.resolve()),
                    "checkpoint_label": ckpt.name,
                    "step": _parse_step(ckpt.name),
                }
            )
    jobs.sort(key=lambda j: (j["model_name"], j["step"]))
    return jobs


def _child_run_one(gpu_id: int, job: dict, args_dict: dict) -> None:
    """Run exactly one checkpoint, then exit. Spawned per-job by `_worker`.

    Running in a fresh process is the cleanest way to make vLLM release the
    GPU: its EngineCore lives in a subprocess that survives `del llm` and
    `torch.cuda.empty_cache()`, so a second LLM() in the same parent fails
    with `cudaErrorDevicesUnavailable`. A short-lived child means the OS
    reclaims everything on exit.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # Re-add src to sys.path: this child is started via mp 'spawn' and only
    # inherits the parent's PYTHONPATH, not its sys.path additions.
    import sys as _sys
    from pathlib import Path as _Path
    _project = _Path(__file__).resolve().parents[2]
    _sys.path.insert(0, str(_project / "src"))

    from rlvr.eval_timeseries.runner import EvalConfig, run_one_checkpoint

    cfg = EvalConfig(
        datasets=tuple(args_dict["datasets"]),
        variants=tuple(args_dict["variants"]),
        max_tokens=args_dict["max_tokens"],
        sample_temp=args_dict["sample_temp"],
        sample_top_p=args_dict["sample_top_p"],
        n_samples=args_dict["n_samples"],
        tp=1,
        gpu_memory_utilization=args_dict["gpu_memory_utilization"],
        max_samples_per_dataset=args_dict["max_samples_per_dataset"],
    )
    out_dir = _Path(args_dict["output_dir"]) / "raw" / job["model_name"]
    run_one_checkpoint(
        model_name=job["model_name"],
        model_path=job["model_path"],
        checkpoint_label=job["checkpoint_label"],
        step=job["step"],
        output_dir=out_dir,
        config=cfg,
        log=print,
    )


def _worker(gpu_id: int, job_q: mp.Queue, args_dict: dict, log_q: mp.Queue) -> None:
    """A long-lived worker pinned to one GPU. Drains `job_q` until sentinel.

    For each job, fork a child that runs exactly one checkpoint and exits —
    this is what releases vLLM's GPU state between checkpoints.
    """
    def log(msg: str) -> None:
        log_q.put(f"[gpu{gpu_id}] {msg}")

    output_root = Path(args_dict["output_dir"]) / "raw"
    ctx = mp.get_context("spawn")

    while True:
        job = job_q.get()
        if job is None:
            log("done — exiting")
            return
        out_dir = output_root / job["model_name"]
        out_path = out_dir / f"{job['checkpoint_label']}.parquet"
        if not args_dict["overwrite"] and out_path.exists():
            log(f"skip {job['model_name']}/{job['checkpoint_label']} (exists)")
            continue

        log(f"start {job['model_name']}/{job['checkpoint_label']}")
        child = ctx.Process(target=_child_run_one, args=(gpu_id, job, args_dict))
        child.start()
        child.join()
        if child.exitcode != 0:
            log(
                f"FAILED on {job['model_name']}/{job['checkpoint_label']} "
                f"(child exit {child.exitcode}) — see slurm stderr for traceback"
            )
        else:
            log(f"finished {job['model_name']}/{job['checkpoint_label']}")


def _drain_logs(log_q: mp.Queue, n_workers: int) -> None:
    """Forward log lines to stdout until every worker signals completion."""
    sentinels_seen = 0
    while sentinels_seen < n_workers:
        msg = log_q.get()
        if msg == "__WORKER_DONE__":
            sentinels_seen += 1
            continue
        print(msg, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="Model directories")
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--n-gpus", type=int, default=4)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--sample-temp", type=float, default=0.6)
    ap.add_argument("--sample-top-p", type=float, default=0.95)
    ap.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.7,
        help="Lower than 0.9 since 4 workers may share a GPU's PCIe / driver caches.",
    )
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=["math500", "aime24", "gpqa"],
        choices=["math500", "aime24", "gpqa"],
    )
    ap.add_argument(
        "--variants",
        nargs="+",
        default=["chat_suffix", "chat_plain", "bare"],
        choices=["chat_suffix", "chat_plain", "bare"],
    )
    ap.add_argument(
        "--max-samples-per-dataset",
        type=int,
        default=None,
        help="Smoke-test cap; None = full datasets",
    )
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument(
        "--summarize-only",
        action="store_true",
        help="Skip eval; just rebuild summary.parquet from existing raw/.",
    )
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.summarize_only:
        model_dirs = [Path(m).resolve() for m in args.models]
        jobs = _enumerate_jobs(model_dirs)
        if not jobs:
            print("No checkpoints found.")
            sys.exit(1)
        print(f"Enumerated {len(jobs)} checkpoint jobs:")
        for j in jobs:
            print(f"  {j['model_name']}/{j['checkpoint_label']} (step {j['step']})")

        ctx = mp.get_context("spawn")
        job_q: mp.Queue = ctx.Queue()
        log_q: mp.Queue = ctx.Queue()
        for j in jobs:
            job_q.put(j)
        for _ in range(args.n_gpus):
            job_q.put(None)  # sentinel per worker

        args_dict = dict(
            datasets=args.datasets,
            variants=args.variants,
            max_tokens=args.max_tokens,
            sample_temp=args.sample_temp,
            sample_top_p=args.sample_top_p,
            n_samples=args.n_samples,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_samples_per_dataset=args.max_samples_per_dataset,
            output_dir=str(args.output_dir),
            overwrite=args.overwrite,
        )

        workers = []
        for gpu in range(args.n_gpus):
            p = ctx.Process(target=_worker, args=(gpu, job_q, args_dict, log_q))
            p.start()
            workers.append(p)

        # Drain logs while workers are alive. Workers don't post a sentinel
        # themselves, so we just stream until every worker has exited.
        try:
            while any(w.is_alive() for w in workers):
                try:
                    msg = log_q.get(timeout=1.0)
                    print(msg, flush=True)
                except Exception:
                    pass
            # Final drain
            while not log_q.empty():
                try:
                    print(log_q.get_nowait(), flush=True)
                except Exception:
                    break
        finally:
            for w in workers:
                w.join()

    # Build summary.parquet
    from rlvr.eval_timeseries.summarize import build_summary

    raw_dir = args.output_dir / "raw"
    summary_path = args.output_dir / "summary.parquet"
    if raw_dir.exists() and any(raw_dir.rglob("*.parquet")):
        summary = build_summary(raw_dir, summary_path)
        print(f"\nSummary ({len(summary)} rows) → {summary_path}")
    else:
        print(f"\nNo per-checkpoint parquets under {raw_dir}; skipping summary.")


if __name__ == "__main__":
    main()
