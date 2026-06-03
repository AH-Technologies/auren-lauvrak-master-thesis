"""Shared core for the AIR-style screening strategies (`air_retrieval`,
`air_eap`).

AIR (Liu et al., 2025) scores a sample by how much its loss degrades when a
chosen set of attention heads is "weakened" relative to the base model. The
paper weakens heads by setting their attention pattern to uniform 1/N; we
instead **zero the corresponding o_proj output columns** (head's contribution
becomes zero), reusing the partner's already-validated vLLM weight-surgery
machinery in `reasoning_head_analysis.ablate_heads_v2_vllm`. This is a
strictly stronger intervention than the paper's, but the resulting Δℓ
signal is conceptually the same: "how much does this row depend on these
heads?"

Three strategies share this code, differing only in the head-importance file
they load:

  - `air_retrieval`        ← `data/attention_heads/head_importance_retrival_32b`
    (NIAH-derived retrieval heads — Wu et al. 2024 / paper exact recipe)
  - `air_eap`              ← `data/attention_heads/head_importance_eap_ig_32b`
    (EAP-IG circuit attribution on AIME — variant, not in paper)
  - `air_eap_correctness`  ← `data/attention_heads/head_importance_32b_eap_ig_correctness.pt`
    (EAP-IG with the correctness-conditioned target — second EAP-IG variant;
    top-5% set overlaps the AIME-CoT variant at only Jaccard≈0.31)

Mask fraction δ is configurable via the `S1_AIR_MASK_FRACTION` env var
(default 0.05, the paper value). Cache files embed the fraction in their
name so multiple δ values can coexist.

**Layer 0 is permanently excluded from the candidate pool.** Both
identification methods assign high scores to layer-0 heads (notably L0H0
in the EAP-IG file), but those heads are foundational rather than
reasoning-specific — they handle BOS / basic position / general low-level
transforms that downstream computation depends on. Ablating them
introduces generic disruption that confounds the reasoning-specific Δℓ
signal AIR is trying to capture. With layer 0 excluded, K is computed
from the *eligible* pool (63 × 40 = 2520 heads on Qwen2.5-32B) so δ=0.05
masks 126 heads.
"""

from __future__ import annotations

import os
from typing import Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from sft.pruning.pool import air_cache_path


HEAD_FILES = {
    "retrieval":          "data/attention_heads/head_importance_retrival_32b",
    "eap_ig":             "data/attention_heads/head_importance_eap_ig_32b",
    "eap_ig_correctness": "data/attention_heads/head_importance_32b_eap_ig_correctness.pt",
}

DEFAULT_MASK_FRACTION = 0.05
ENV_MASK_FRACTION = "S1_AIR_MASK_FRACTION"


def get_mask_fraction() -> float:
    """Read the active mask fraction from the environment (default 0.05)."""
    raw = os.environ.get(ENV_MASK_FRACTION)
    if raw is None or raw == "":
        return DEFAULT_MASK_FRACTION
    frac = float(raw)
    if not (0.0 < frac < 1.0):
        raise ValueError(
            f"{ENV_MASK_FRACTION}={raw!r} must lie in (0, 1)."
        )
    return frac


def cache_path(source: str, fraction: float, pool: str = "s1k") -> str:
    """Where the per-row AIR scores for (pool, source, δ) live.

    Resolves through `pool.air_cache_path` so cross-pool runs land in the
    pool's own directory (e.g. `data/data_ablation_full59K/air_eap_d050.parquet`).
    """
    if source not in HEAD_FILES:
        raise KeyError(f"Unknown AIR source {source!r}; expected {sorted(HEAD_FILES)}.")
    return air_cache_path(pool, source, fraction)


DEFAULT_EXCLUDED_LAYERS: tuple[int, ...] = (0,)


def select_top_heads(
    head_scores: torch.Tensor,
    fraction: float,
    exclude_layers: Iterable[int] = DEFAULT_EXCLUDED_LAYERS,
) -> list[tuple[int, int]]:
    """Pick the top `fraction` of heads by raw score, with `exclude_layers`
    dropped from both the candidate pool and the count.

    `head_scores` is a (n_layers, n_heads) tensor — both source files share
    that shape. K is computed from the *eligible* head count (after dropping
    `exclude_layers`), so δ=0.05 with layer 0 excluded picks 5% of
    63 × n_heads, not 5% of 64 × n_heads. Ties are broken deterministically
    by flat index (lower layer × head_dim positions first). Returns at least
    1 head even for very small fractions.
    """
    if head_scores.dim() != 2:
        raise ValueError(
            f"head_scores must be (n_layers, n_heads); got shape {tuple(head_scores.shape)}."
        )
    n_layers, n_heads = head_scores.shape
    excluded = {int(L) for L in exclude_layers}
    eligible_layers = [L for L in range(n_layers) if L not in excluded]
    if not eligible_layers:
        raise ValueError(
            f"All {n_layers} layers excluded by exclude_layers={sorted(excluded)}; "
            "no heads available to mask."
        )
    eligible_total = len(eligible_layers) * n_heads
    k = max(1, int(round(fraction * eligible_total)))

    # Push excluded layers below every real score so they can't enter the top-K,
    # regardless of how negative their actual scores might be.
    scores = head_scores.float().clone()
    for L in excluded:
        scores[L, :] = float("-inf")

    flat = scores.flatten()
    # `torch.topk` is unstable on ties; `argsort(stable)` gives deterministic
    # ordering by score-desc then flat-index-asc.
    order = torch.argsort(flat, descending=True, stable=True)
    chosen = order[:k].tolist()
    return [(int(idx // n_heads), int(idx % n_heads)) for idx in chosen]


def load_head_scores(source: str) -> torch.Tensor:
    """Load `head_scores` from a head-importance checkpoint."""
    path = HEAD_FILES[source]
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if "head_scores" not in obj:
        raise KeyError(
            f"{path} has no `head_scores` entry (keys: {list(obj.keys())})."
        )
    return obj["head_scores"]


def load_air_scores(table: pa.Table, source: str, pool: str = "s1k") -> list[float]:
    """Strategy-side loader: returns per-row S_samp for the active δ.

    Reads from `cache_path(source, get_mask_fraction(), pool)`. Errors loudly
    if the cache is missing — the caller is expected to run
    `compute_air_scores` in the slurm precompute step before any strategy
    invokes us.
    """
    fraction = get_mask_fraction()
    path = cache_path(source, fraction, pool=pool)
    try:
        tbl = pq.read_table(path)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"{path} not found. Run "
            f"`python -m sft.pruning.compute_air_scores --source {source} "
            f"--mask-fraction {fraction} --pool {pool}` to precompute first."
        ) from e
    if tbl.num_rows != table.num_rows:
        raise ValueError(
            f"{path} has {tbl.num_rows} rows but pool {pool!r} source has "
            f"{table.num_rows}; regenerate after any data update."
        )
    return [float(x) for x in tbl.column("s_samp").to_pylist()]


def relative_loss_increase(
    total_nll_ref: Iterable[float],
    total_nll_base: Iterable[float],
) -> list[float]:
    """AIR S_samp = (Σ ℓ_ref - Σ ℓ_base) / Σ ℓ_base, per row.

    `total_nll_*` are summed-over-answer-tokens NLLs (from
    `compute_base_nll`'s and `compute_air_scores`'s scoring conventions).
    Rows with zero base NLL fall back to 0.0 — they're degenerate (empty
    response) and we can't form a meaningful ratio.
    """
    out: list[float] = []
    for ref, base in zip(total_nll_ref, total_nll_base):
        if base <= 0:
            out.append(0.0)
        else:
            out.append((float(ref) - float(base)) / float(base))
    return out


__all__ = [
    "DEFAULT_EXCLUDED_LAYERS",
    "DEFAULT_MASK_FRACTION",
    "ENV_MASK_FRACTION",
    "HEAD_FILES",
    "cache_path",
    "get_mask_fraction",
    "load_air_scores",
    "load_head_scores",
    "relative_loss_increase",
    "select_top_heads",
]
