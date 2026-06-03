"""Per-sample scoring strategies for pruning selection.

Each strategy takes a source parquet table (and optionally a skills parquet
table, plus the pool name to resolve precompute paths) and returns one
float per row. The selection routine in `prune.py` sorts by this score and
applies the chosen mode (thirds, top-k, or s1-paper diversity).

Adding a new strategy:
1. Define `score_<name>(table, skills_table, pool="s1k") -> list[float]`.
2. Decorate it with `@register("<name>")`.
3. (Optional) Add it to the SCREEN_CELLS / SWEEP_CELLS / pool59k cell list
   in the relevant slurm script.

The scoring should be cheap. If a strategy needs precomputation (e.g.
base-model NLL or sentence embeddings), build a separate parquet first
and load it here — do not run expensive jobs from inside score_*. The
precompute path is resolved via `pool_paths(pool)` so the same strategy
works across pools.
"""

from __future__ import annotations

from typing import Callable

import pyarrow as pa

from sft.pruning.pool import pool_paths


ScoreFn = Callable[[pa.Table, pa.Table | None, str], list[float]]
_REGISTRY: dict[str, ScoreFn] = {}


def register(name: str) -> Callable[[ScoreFn], ScoreFn]:
    def deco(fn: ScoreFn) -> ScoreFn:
        if name in _REGISTRY:
            raise ValueError(f"Strategy '{name}' already registered")
        _REGISTRY[name] = fn
        return fn
    return deco


def get(name: str) -> ScoreFn:
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown strategy '{name}'. Registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name]


def names() -> list[str]:
    return sorted(_REGISTRY)


# ── Built-in strategies ───────────────────────────────────────────────────

@register("response_length")
def score_response_length(
    table: pa.Table, skills_table: pa.Table | None, pool: str = "s1k"
) -> list[float]:
    """Character length of the first thinking trajectory.

    Cheap proxy for response complexity / reasoning-trace difficulty.
    """
    trajectories = table.column("thinking_trajectories").to_pylist()
    return [float(len(t[0])) if t else 0.0 for t in trajectories]


@register("skill_count")
def score_skill_count(
    table: pa.Table, skills_table: pa.Table | None, pool: str = "s1k"
) -> list[float]:
    """Total salient math skill count across the 5 paper categories.

    Requires the skills parquet (only s1K has one tagged today) produced by
    sft.pruning.tag_skills. This is the same signal `skill_abundance_select`
    uses, exposed here for the thirds-split screening regime.
    """
    if skills_table is None:
        raise ValueError(
            "score_skill_count requires --skills (the pool's tagged skills "
            "parquet); s1K's lives at data/s1K/s1k_skills.parquet."
        )
    return [float(c) for c in skills_table.column("skill_count").to_pylist()]


def _load_base_nll_at(path: str, hint: str, table: pa.Table) -> pa.Table:
    """Load a base-NLL parquet and assert row alignment with the source."""
    import pyarrow.parquet as pq
    try:
        nll = pq.read_table(path)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"{path} not found. Run "
            f"`python -m sft.pruning.compute_base_nll {hint}` to precompute the "
            "base-model NLL signal first."
        ) from e
    if nll.num_rows != table.num_rows:
        raise ValueError(
            f"{path} has {nll.num_rows} rows but source has {table.num_rows}; "
            "regenerate the NLL parquet against the current source."
        )
    return nll


def _load_base_nll(table: pa.Table, pool: str) -> pa.Table:
    return _load_base_nll_at(
        pool_paths(pool)["base_nll"], f"--pool {pool}", table
    )


def _load_base_nll_response_only(table: pa.Table, pool: str) -> pa.Table:
    return _load_base_nll_at(
        pool_paths(pool)["base_nll_response_only"],
        f"--mode response_only --pool {pool}",
        table,
    )


@register("base_loss")
def score_base_loss(
    table: pa.Table, skills_table: pa.Table | None, pool: str = "s1k"
) -> list[float]:
    """Total negative log-likelihood of the SFT response under the untrained
    base model. High score = response is far from what the base model would
    naturally generate; the model has the most to learn from this example.

    Top of the screening partition picks the most "informative" / hardest
    examples; bottom picks the ones the base model already roughly produces.
    Scores are length-confounded by design — long traces accumulate more
    total NLL — see `base_logprob_mean` for the per-token version.
    """
    nll = _load_base_nll(table, pool)
    return [float(x) for x in nll.column("total_nll").to_pylist()]


@register("base_logprob_mean")
def score_base_logprob_mean(
    table: pa.Table, skills_table: pa.Table | None, pool: str = "s1k"
) -> list[float]:
    """Per-token mean log-probability of the SFT response under the untrained
    base model. Score = -mean_nll, so HIGH = each token is highly probable
    given context = the trace reads as smoothly extending from the base
    model's natural distribution.

    Top of the screening partition picks the most "coherent" / sustained-
    confidence reasoning traces; bottom picks the most surprising-token-by-
    token traces (unusual notation, stylistic outliers, dense unfamiliar
    formalism). Length-normalised by per-token averaging — distinct from
    `base_loss` even though both come from the same forward pass.
    """
    nll = _load_base_nll(table, pool)
    return [-float(x) for x in nll.column("mean_nll").to_pylist()]


@register("ifd")
def score_ifd(
    table: pa.Table, skills_table: pa.Table | None, pool: str = "s1k"
) -> list[float]:
    """Instruction-Following Difficulty (Cherry-LLM, Li et al., NAACL 2024).

    log(IFD) = mean_nll(response | question) - mean_nll(response).

    Both terms are mean per-token NLL of the response under the untrained
    base model — the conditional pass scores the response given the
    question; the response-only pass scores it without. Their difference
    cancels the length / style confound that makes raw `base_loss` mostly
    a length signal.

    HIGH score = the question barely lowers (or even raises) the response's
    perplexity = the base model can't infer this response from this question.
    These are the examples Cherry-LLM argues SFT actually moves the needle
    on. LOW score = the question strongly determines the response = the base
    model already does this. Top of the partition picks the harder mappings.

    Requires both base-NLL parquets in the pool's directory.
    """
    cond = _load_base_nll(table, pool).column("mean_nll").to_pylist()
    uncond = _load_base_nll_response_only(table, pool).column("mean_nll").to_pylist()
    return [float(c) - float(u) for c, u in zip(cond, uncond)]


@register("air_retrieval")
def score_air_retrieval(
    table: pa.Table, skills_table: pa.Table | None, pool: str = "s1k"
) -> list[float]:
    """AIR-Samp with retrieval-head masking (Liu et al., 2025, paper-faithful
    head set; we use o_proj zeroing rather than uniform-attention weakening).

    Score = (Σ ℓ_ref - Σ ℓ_base) / Σ ℓ_base on the response tokens, where
    ℓ_ref is the NLL with the top-δ retrieval heads ablated. HIGH = sample
    relies heavily on the retrieval mechanism (the masked model degrades
    most on it). Top of the partition picks retrieval-heavy rows.

    The fraction δ is read from `S1_AIR_MASK_FRACTION` (default 0.05). The
    cached parquet is per-(pool, source, δ); precompute via
    `python -m sft.pruning.compute_air_scores --source retrieval --pool <pool>`.
    Layer-0 heads are excluded from the candidate pool by default — see
    `sft.pruning.air` for rationale.
    """
    from sft.pruning.air import load_air_scores
    return load_air_scores(table, source="retrieval", pool=pool)


@register("air_eap")
def score_air_eap(
    table: pa.Table, skills_table: pa.Table | None, pool: str = "s1k"
) -> list[float]:
    """AIR-Samp variant with EAP-IG circuit-attribution heads (Hua et al.,
    2025) instead of retrieval heads. Same ablation + scoring as
    `air_retrieval` — only the head-importance source differs.

    HIGH = sample relies heavily on the AIME-derived reasoning circuit. Top
    of the partition picks circuit-engaged rows. Precompute via
    `python -m sft.pruning.compute_air_scores --source eap_ig --pool <pool>`.
    """
    from sft.pruning.air import load_air_scores
    return load_air_scores(table, source="eap_ig", pool=pool)


@register("air_eap_correctness")
def score_air_eap_correctness(
    table: pa.Table, skills_table: pa.Table | None, pool: str = "s1k"
) -> list[float]:
    """AIR-Samp variant with the correctness-conditioned EAP-IG head set —
    second EAP-IG attribution run, different target signal. Top-5% head set
    overlaps the AIME-CoT variant at Jaccard≈0.31, so this is a genuinely
    distinct partition rather than a noise check on `air_eap`. Precompute via
    `python -m s1.pruning.compute_air_scores --source eap_ig_correctness --pool <pool>`.
    """
    from s1.pruning.air import load_air_scores
    return load_air_scores(table, source="eap_ig_correctness", pool=pool)


@register("skill_coverage")
def score_skill_coverage(
    table: pa.Table, skills_table: pa.Table | None, pool: str = "s1k"
) -> list[float]:
    """Lazy-greedy facility-location ranking over Jaccard similarity of
    skill sets (paper-native categories).

    Where `skill_count` ranks rows individually by raw skill count, this
    ranks rows by their marginal contribution to coverage of the global
    skill space — the canonical diversity / coverage objective in the
    instruction-tuning data-selection literature.

    Score = -selection_order, so the row picked first by the greedy
    selector gets the highest score and lands in the top third. The full
    ranking is cached to the pool's `skill_coverage_rank.parquet` after
    the first call (sub-second on 1000 rows; cached for idempotency).
    """
    if skills_table is None:
        raise ValueError(
            "score_skill_coverage requires --skills (the pool's tagged "
            "skills parquet)."
        )
    from sft.pruning.skill_coverage import load_or_compute_ranking
    rank = load_or_compute_ranking(
        skills_table, cache_path=pool_paths(pool)["skill_coverage_rank"]
    )
    n = table.num_rows
    if len(rank) != n:
        raise ValueError(
            f"skill_coverage ranking has {len(rank)} entries but source has "
            f"{n} rows; delete the cached rank parquet and rerun."
        )
    scores = [0.0] * n
    for order, idx in enumerate(rank):
        scores[idx] = -float(order)
    return scores
