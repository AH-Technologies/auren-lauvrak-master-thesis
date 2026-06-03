"""Score s1K responses under a head-ablated reference model — produces the
per-row Δℓ signals for the `air_retrieval` and `air_eap` strategies.

Pipeline (analogous to `compute_base_nll.py`):

  1. Load `head_scores` from `data/attention_heads/head_importance_*_32b`,
     pick the top-δ heads.
  2. Load Qwen2.5-32B-Instruct under vLLM, snapshot original o_proj weights.
  3. Zero o_proj output columns for the chosen heads (reusing
     `reasoning_head_analysis.ablate_heads_v2_vllm.modify_weights_for_heads`
     with scale=0.0). The head's contribution to the residual stream becomes
     zero — strictly stronger than the AIR paper's "uniform attention"
     weakening, but reuses the partner's already-validated weight surgery.
  4. Run `prompt_logprobs=1` on the s1K (prompt + response) sequences and
     sum the response-token NLLs → ell_ref(x) per row.
  5. Read ell_base(x) from the precomputed conditional NLL parquet.
  6. Compute S_samp(x) = (ell_ref(x) - ell_base(x)) / ell_base(x).
  7. Write parquet to `data/s1K/s1k_air_<source>_d<perm>.parquet`.

The scoring is conditional (response | question) — same boundary as
`compute_base_nll --mode conditional`. We rely on the conditional base NLL
parquet existing; the screening slurm computes that as a separate step,
and this script will refuse to run otherwise.

Output schema: `{index, total_nll_ref, total_nll_base, delta_nll, s_samp}`.

Usage:
    python -m sft.pruning.compute_air_scores --source retrieval --mask-fraction 0.05
    python -m sft.pruning.compute_air_scores --source eap_ig    --mask-fraction 0.05
"""

from __future__ import annotations

import argparse
import functools
import os
import sys

# vLLM 0.12+ runs the model in a worker subprocess; `apply_model` sends our
# weight-surgery functions across via pickle, which the default msgpack
# encoder rejects. The partner's `ablate_heads_v2_vllm` sets this same flag
# at module load and it must be set *before* vllm is imported. (We inlined
# the helpers earlier; this is the matching env-var line.)
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from sft.pruning.air import (
    DEFAULT_EXCLUDED_LAYERS,
    HEAD_FILES,
    cache_path,
    load_head_scores,
    relative_loss_increase,
    select_top_heads,
)
from sft.pruning.compute_base_nll import (
    _build_pair,
    _extract_thinking,
    _score,
    _tokenize,
)
from sft.pruning.pool import pool_paths


# Worker callables live in `_air_workers` so they're importable by their
# real qualified name from the vLLM worker subprocess. If we defined them
# here, this module would be loaded as `__main__` (we run via `python -m`)
# and pickle's identity check during cross-process apply_model would fail.
from sft.pruning import _air_workers


def _save_original_weights(llm) -> int:
    """Snapshot every layer's o_proj weight inside the vLLM worker."""
    return llm.apply_model(_air_workers.save_originals)[0]


def _modify_weights_for_heads(
    llm, heads: list[tuple[int, int]], scale: float
) -> None:
    """Scale o_proj output columns for the given (layer, head) pairs.

    o_proj has shape (hidden_size, hidden_size); head h's contribution
    occupies columns [h*head_dim : (h+1)*head_dim]. scale=0.0 zeroes the
    head's contribution to the residual stream entirely.
    """
    if not heads or scale == 1.0:
        return
    layer_heads: dict[int, list[int]] = {}
    for layer_idx, head_idx in heads:
        layer_heads.setdefault(layer_idx, []).append(head_idx)
    bound = functools.partial(
        _air_workers.apply_scale, layer_heads=layer_heads, scale=scale
    )
    llm.apply_model(bound)


def _ensure_base_nll(path: str, n_rows: int, pool: str) -> pa.Table:
    if not os.path.exists(path):
        print(
            f"ERROR: {path} not found. Run "
            f"`python -m sft.pruning.compute_base_nll --pool {pool}` first — "
            "the AIR score requires the unmasked base NLL as denominator.",
            file=sys.stderr,
        )
        sys.exit(2)
    base = pq.read_table(path)
    if base.num_rows != n_rows:
        print(
            f"ERROR: {path} has {base.num_rows} rows but pool {pool!r} source "
            f"has {n_rows}; regenerate the base NLL parquet against the "
            "current source.",
            file=sys.stderr,
        )
        sys.exit(2)
    return base


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "AIR-Samp score precompute. One vLLM forward pass with the "
            "top-δ heads zeroed; writes per-row relative loss increase."
        )
    )
    parser.add_argument(
        "--source",
        choices=sorted(HEAD_FILES),
        required=True,
        help="Which head-importance file to mask from.",
    )
    parser.add_argument(
        "--mask-fraction",
        type=float,
        default=0.05,
        help="Fraction of heads to mask (top by score). 0.05 → 128 heads on Qwen2.5-32B.",
    )
    parser.add_argument(
        "--pool",
        default="s1k",
        help=(
            "Pool name (data/<pool>/...). Defaults to 's1k' which uses the "
            "legacy data/s1K/s1k_*.parquet paths."
        ),
    )
    parser.add_argument(
        "--input", default=None,
        help="Source parquet. Defaults to pool_paths(pool)['source'].",
    )
    parser.add_argument(
        "--base-nll",
        default=None,
        help=(
            "Conditional base-model NLL parquet from compute_base_nll. "
            "Defaults to pool_paths(pool)['base_nll']."
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Override output path (default: pool's "
            "air_<source>_d<perm>.parquet)."
        ),
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct")
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    parser.add_argument("--max-model-len", type=int, default=16384)
    args = parser.parse_args()

    if not (0.0 < args.mask_fraction < 1.0):
        parser.error("--mask-fraction must be in (0, 1).")

    paths = pool_paths(args.pool)
    if args.input is None:
        args.input = paths["source"]
    if args.base_nll is None:
        args.base_nll = paths["base_nll"]

    output_path = args.output or cache_path(
        args.source, args.mask_fraction, pool=args.pool
    )
    if os.path.exists(output_path):
        print(f"AIR parquet already exists at {output_path}; skipping.")
        return

    # ── Head selection ──────────────────────────────────────────────────
    head_scores = load_head_scores(args.source)
    n_layers, n_heads = head_scores.shape
    chosen = select_top_heads(head_scores, args.mask_fraction)
    eligible_total = (n_layers - len(DEFAULT_EXCLUDED_LAYERS)) * n_heads
    layers_used = sorted({L for L, _ in chosen})
    print(
        f"[air] source={args.source}  δ={args.mask_fraction}  "
        f"masking {len(chosen)} of {eligible_total} eligible heads  "
        f"(layers {sorted(DEFAULT_EXCLUDED_LAYERS)} excluded; "
        f"{len(layers_used)} distinct layers used, "
        f"first/last: {layers_used[0]}/{layers_used[-1]})"
    )

    # ── Tokenisation (mirrors compute_base_nll conditional pass) ────────
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    table = pq.read_table(args.input)
    n = table.num_rows
    base_nll = _ensure_base_nll(args.base_nll, n, args.pool)

    questions = table.column("question").to_pylist()
    solutions = table.column("solution").to_pylist()
    trajectories = table.column("thinking_trajectories").to_pylist()
    rows = [
        (questions[i], _extract_thinking(trajectories[i]), solutions[i])
        for i in range(n)
    ]
    print(f"Tokenising {n} examples (conditional) ...")
    combined, prompt_lens = _tokenize(
        rows, tokenizer, args.max_model_len, include_question=True
    )

    # ── Load vLLM, ablate, score ────────────────────────────────────────
    print(f"Loading {args.model} ...")
    llm = LLM(
        args.model,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        disable_custom_all_reduce=True,
    )

    n_saved = _save_original_weights(llm)
    print(f"Saved original o_proj weights for {n_saved} layers.")
    print(f"Zeroing o_proj columns for {len(chosen)} heads (scale=0.0) ...")
    _modify_weights_for_heads(llm, chosen, scale=0.0)

    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1)
    print(f"Scoring {n} examples under masked model ...")
    outputs = llm.generate(
        prompts=[{"prompt_token_ids": ids} for ids in combined],
        sampling_params=sp,
    )
    ref_table = _score(outputs, combined, prompt_lens)

    # ── Combine with base NLL → S_samp ──────────────────────────────────
    total_ref = ref_table.column("total_nll").to_pylist()
    total_base = base_nll.column("total_nll").to_pylist()
    delta = [float(r) - float(b) for r, b in zip(total_ref, total_base)]
    s_samp = relative_loss_increase(total_ref, total_base)

    out = pa.table({
        "index": list(range(n)),
        "total_nll_ref": total_ref,
        "total_nll_base": total_base,
        "delta_nll": delta,
        "s_samp": s_samp,
    })
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    pq.write_table(out, output_path)
    print(f"Wrote AIR scores to {output_path} ({n} rows)")
    print(
        f"  delta_nll: min={min(delta):.3g}  max={max(delta):.3g}  "
        f"mean={sum(delta) / n:.3g}"
    )
    print(
        f"  s_samp:    min={min(s_samp):.3g}  max={max(s_samp):.3g}  "
        f"mean={sum(s_samp) / n:.3g}"
    )


if __name__ == "__main__":
    main()
