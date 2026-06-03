"""Subset selection for pruning.

Selection modes:
- random_select: uniform random without replacement, seeded
- skill_abundance_select: paper's rank-by-total-skill-count (Alibaba §4, App. C)
- screen_select: thirds-based screening — score by a registered strategy,
  sort, split into top/middle/bottom, return one third
- top_k_select: pure top-K (or bottom-K) of the strategy ranking
- s1div_select: s1-paper diversity recipe with the strategy's score
  replacing trace length as the within-domain weight

The thirds and top-K modes are deterministic; s1div is seeded.
Every selection routes through `domain.report_selection` for a quick
sanity log of the resulting cell's domain distribution and s1K overlap.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sft.pruning import strategies
from sft.pruning.domain import derive_domain_labels, report_selection
from sft.pruning.pool import pool_paths, quality_filter, safe_take


def random_select(pool_size: int, n: int, seed: int) -> list[int]:
    """Return n distinct indices in [0, pool_size) chosen uniformly, seeded.

    Order of returned indices is `random.sample`'s order (deterministic
    given the seed) and is the order used downstream.
    """
    if n > pool_size:
        raise ValueError(f"Cannot select {n} from pool of size {pool_size}")
    rng = random.Random(seed)
    return rng.sample(range(pool_size), n)


def skill_abundance_select(skills_path: str, n: int) -> list[int]:
    """Paper's selection rule: rank by total skill count DESC, break ties by
    index ASC, take top n. Reads the skills parquet produced by
    `sft.pruning.tag_skills.tag_dataset`.
    """
    table = pq.read_table(skills_path, columns=["index", "skill_count"])
    indices = table.column("index").to_pylist()
    counts = table.column("skill_count").to_pylist()
    pool_size = len(indices)
    if n > pool_size:
        raise ValueError(f"Cannot select {n} from pool of size {pool_size}")
    # Sort by (skill_count DESC, index ASC). Stable Python sort lets us do it
    # in two passes OR one key-function pass.
    ranked = sorted(
        zip(counts, indices), key=lambda pair: (-pair[0], pair[1])
    )
    return [idx for _, idx in ranked[:n]]


_POSITIONS = ("top", "middle", "bottom")
_DIRECTIONS = ("top", "bottom")
_DIV_WEIGHTINGS = ("softmax", "geometric_rank")


def partition_thirds(scores: list[float]) -> dict[str, list[int]]:
    """Sort indices by score DESC (ties broken by index ASC), split into thirds.

    Returns {"top": [...], "middle": [...], "bottom": [...]}. Each list has
    floor(len(scores)/3) entries. Any leftover (1 or 2 of the lowest-scored
    indices) is dropped — the three positions are always equal-sized.
    """
    n = len(scores)
    third = n // 3
    ranked = sorted(range(n), key=lambda i: (-scores[i], i))
    return {
        "top": ranked[:third],
        "middle": ranked[third : 2 * third],
        "bottom": ranked[2 * third : 3 * third],
    }


def _load_pool_tables(pool: str, input_path: str | None, skills_path: str | None) -> tuple[pa.Table, pa.Table | None]:
    """Resolve the pool's source + skills parquets and load them.

    `input_path` and `skills_path` override the pool defaults if provided.
    The skills table is optional — many strategies don't need it, and the
    59K pool doesn't have one.
    """
    paths = pool_paths(pool)
    src_path = input_path or paths["source"]
    sk_path = skills_path or paths["skills"]
    table = pq.read_table(src_path)
    skills_table = None
    if sk_path and Path(sk_path).exists():
        skills_table = pq.read_table(sk_path)
    return table, skills_table


def _score_pool(
    strategy: str,
    pool: str,
    input_path: str | None,
    skills_path: str | None,
    apply_quality_filter: bool = True,
) -> tuple[list[float], pa.Table, list[bool]]:
    """Score every row in the pool, optionally returning a quality-filter mask.

    When `apply_quality_filter` is True (default for non-s1k pools), the
    returned mask flags rows that pass the paper's stage-1 filter (see
    `pool.quality_filter`). Callers should AND this mask with their own
    candidate set so dropped rows never appear in the final selection.

    For backward compat, `apply_quality_filter=False` returns an all-True
    mask — useful for the s1K pool (already curated upstream) and for
    legacy callers that want all rows.
    """
    table, skills_table = _load_pool_tables(pool, input_path, skills_path)
    score_fn = strategies.get(strategy)
    scores = score_fn(table, skills_table, pool)
    if len(scores) != table.num_rows:
        raise ValueError(
            f"strategy {strategy!r} returned {len(scores)} scores for "
            f"{table.num_rows} rows in pool {pool!r}"
        )
    if apply_quality_filter:
        mask = quality_filter(table)
    else:
        mask = [True] * table.num_rows
    return scores, table, mask


def screen_select(
    strategy: str,
    position: str,
    n: int,
    input_path: str | None = None,
    skills_path: str | None = None,
    pool: str = "s1k",
    apply_quality_filter: bool | None = None,
) -> list[int]:
    """Score every row by `strategy`, split into thirds, return the requested
    position's first n indices.

    The full third has floor(pool_size/3) entries; n must not exceed that.
    Quality-filter defaults to off for s1K (already curated) and on for
    other pools.
    """
    if position not in _POSITIONS:
        raise ValueError(f"position must be one of {_POSITIONS}, got {position!r}")
    if apply_quality_filter is None:
        apply_quality_filter = pool != "s1k"
    scores, _, mask = _score_pool(
        strategy, pool, input_path, skills_path, apply_quality_filter
    )
    # Honour the mask by treating dropped rows as -inf so they sort to the bottom.
    if not all(mask):
        scores = [s if m else float("-inf") for s, m in zip(scores, mask)]
    third = partition_thirds(scores)[position]
    if n > len(third):
        raise ValueError(
            f"Cannot select {n} from a third of size {len(third)} (pool={len(scores)})"
        )
    return third[:n]


def top_k_select(
    strategy: str,
    k: int,
    direction: str,
    input_path: str | None = None,
    skills_path: str | None = None,
    pool: str = "s1k",
    apply_quality_filter: bool | None = None,
) -> list[int]:
    """Return the top-k or bottom-k row indices ranked by the strategy.

    direction='top' picks highest-score rows; direction='bottom' picks the
    lowest. Ties are broken by index ASC for determinism. Rows that fail
    the quality filter are excluded from both directions.
    """
    if direction not in _DIRECTIONS:
        raise ValueError(f"direction must be one of {_DIRECTIONS}, got {direction!r}")
    if apply_quality_filter is None:
        apply_quality_filter = pool != "s1k"
    scores, _, mask = _score_pool(
        strategy, pool, input_path, skills_path, apply_quality_filter
    )
    valid = [i for i, m in enumerate(mask) if m]
    if k > len(valid):
        raise ValueError(
            f"Cannot select {k} from {len(valid)} quality-passing rows "
            f"(pool size {len(scores)})"
        )
    if direction == "top":
        ranked = sorted(valid, key=lambda i: (-scores[i], i))
    else:
        ranked = sorted(valid, key=lambda i: (scores[i], i))
    return ranked[:k]


def s1div_select(
    strategy: str,
    k: int,
    direction: str,
    seed: int = 42,
    temperature: float = 1.0,
    weighting: str = "geometric_rank",
    domain_key: str = "source_type",
    input_path: str | None = None,
    skills_path: str | None = None,
    pool: str = "s1k",
    apply_quality_filter: bool | None = None,
) -> list[int]:
    """s1-paper diversity recipe with the strategy's score as within-domain weight.

    Iterates k times: pick a domain uniformly at random from the set of
    *non-exhausted* domains, then sample one row from that domain with
    probability proportional to the chosen weighting of the strategy score.

    Two within-domain weightings supported:

    - `geometric_rank` (default, paper-faithful) — weight = 2^(-rank)
      where rank=0 is the highest-scored unseen row in the domain. Matches
      `data/filter.ipynb` in github.com/simplescaling/s1 (their length-
      ranked picker, with our strategy score replacing trace length).
      Temperature is ignored.
    - `softmax` — weight = exp(score / T) (then normalised). Smoother
      than the paper's recipe; temperature controls sharpness.

    `direction='bottom'` negates scores so both weightings favour the
    lowest-scored rows.

    Domains where every row is already selected are dropped from the
    candidate set so the loop always terminates after exactly k picks
    (assuming Σ |domain| ≥ k, which we check up front).

    Returns the indices in selection order — useful for ablations that
    care about which row was picked first.
    """
    if direction not in _DIRECTIONS:
        raise ValueError(f"direction must be one of {_DIRECTIONS}, got {direction!r}")
    if weighting not in _DIV_WEIGHTINGS:
        raise ValueError(f"weighting must be one of {_DIV_WEIGHTINGS}, got {weighting!r}")
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if apply_quality_filter is None:
        apply_quality_filter = pool != "s1k"

    scores, table, mask = _score_pool(
        strategy, pool, input_path, skills_path, apply_quality_filter
    )
    scores_arr = np.asarray(scores, dtype=np.float64)
    if direction == "bottom":
        scores_arr = -scores_arr

    labels = derive_domain_labels(table, pool, domain_key=domain_key)
    domain_to_indices: dict[str, list[int]] = {}
    for i, d in enumerate(labels):
        if not mask[i]:
            continue
        domain_to_indices.setdefault(d, []).append(i)
    total_valid = sum(len(v) for v in domain_to_indices.values())
    if k > total_valid:
        raise ValueError(
            f"Cannot select {k} from {total_valid} quality-passing rows "
            f"across {len(domain_to_indices)} domains"
        )

    rng = np.random.default_rng(seed)
    selected: list[int] = []
    seen: set[int] = set()
    available_domains: dict[str, list[int]] = {
        d: list(idxs) for d, idxs in domain_to_indices.items()
    }
    domain_keys = sorted(available_domains)

    while len(selected) < k:
        if not domain_keys:
            raise RuntimeError(
                f"s1div_select ran out of candidates after {len(selected)} of "
                f"{k} picks (this should be unreachable given the size check)"
            )
        d = domain_keys[rng.integers(len(domain_keys))]
        candidates = [i for i in available_domains[d] if i not in seen]
        if not candidates:
            domain_keys.remove(d)
            available_domains.pop(d, None)
            continue
        cand_scores = scores_arr[candidates]
        if weighting == "geometric_rank":
            # rank 0 = highest-scored candidate; weight = 2^(-rank).
            # argsort(argsort(x)) gives ascending ranks; subtract from N-1 to
            # invert (so highest score gets rank 0). Paper-faithful.
            ranks = len(cand_scores) - 1 - np.argsort(np.argsort(cand_scores))
            weights = np.power(2.0, -ranks)
        else:  # softmax
            s = cand_scores - cand_scores.max()
            weights = np.exp(s / temperature)
        probs = weights / weights.sum()
        chosen = int(rng.choice(candidates, p=probs))
        selected.append(chosen)
        seen.add(chosen)
        # Lazy domain pruning: only update when next iteration finds it empty.

    return selected


def write_subset(input_path: str, output_path: str, indices: list[int]) -> None:
    """Write a parquet containing only the given row indices from input_path,
    preserving the order of `indices`. Uses `safe_take` so big-string pools
    (e.g. the 59K pool) don't trip the int32 offset overflow during take.
    """
    table = pq.read_table(input_path)
    subset = safe_take(table, indices)
    pq.write_table(subset, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a pruned subset for SFT."
    )
    parser.add_argument(
        "--strategy",
        required=True,
        help=(
            "'random', 'skill_abundance', or any registered ranking strategy "
            f"(see sft.pruning.strategies; current: {strategies.names()}). "
            "Ranking strategies require --select-mode + position/direction."
        ),
    )
    parser.add_argument("--n", type=int, default=None,
        help="Subset size for thirds / random / skill_abundance (use --k for top_k / s1div).")
    parser.add_argument("--k", type=int, default=None,
        help="Subset size for top_k / s1div selection modes.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--pool", default="s1k",
        help="Pool name (data/<pool>/...). Default 's1k' uses the legacy s1K paths.",
    )
    parser.add_argument(
        "--input", default=None,
        help="Override pool source parquet (default: pool_paths(pool)['source']).",
    )
    parser.add_argument(
        "--skills", default=None,
        help=(
            "Override pool skills parquet (default: pool_paths(pool)['skills']). "
            "Required for skill_abundance / skill_count / skill_coverage."
        ),
    )
    parser.add_argument(
        "--select-mode",
        choices=("thirds", "top_k", "s1div"),
        default="thirds",
        help=(
            "thirds: split sorted scores into top/middle/bottom and pick one. "
            "top_k: take the highest- (or lowest-) scored k rows. "
            "s1div: s1-paper diversity (uniform-domain × strategy-weighted)."
        ),
    )
    parser.add_argument(
        "--position",
        choices=_POSITIONS,
        default=None,
        help="thirds mode: which third to return.",
    )
    parser.add_argument(
        "--direction",
        choices=_DIRECTIONS,
        default=None,
        help="top_k / s1div mode: pick top (high-score) or bottom (low-score).",
    )
    parser.add_argument(
        "--temperature",
        type=float, default=1.0,
        help="s1div softmax temperature (ignored when --weighting=geometric_rank).",
    )
    parser.add_argument(
        "--weighting",
        choices=_DIV_WEIGHTINGS,
        default="geometric_rank",
        help=(
            "s1div within-domain weighting. geometric_rank (default) = "
            "2^(-rank), paper-faithful. softmax = exp(score / T)."
        ),
    )
    parser.add_argument(
        "--no-quality-filter",
        action="store_true",
        help=(
            "Disable the paper-faithful stage-1 quality filter "
            "(null solution + weird strings). Default: on for non-s1k pools, "
            "off for the curated s1K pool."
        ),
    )
    parser.add_argument(
        "--domain-key",
        choices=("source_type", "msc"),
        default="source_type",
        help=(
            "Domain taxonomy for s1div sampling. 'source_type' (default) "
            "buckets by the data source. 'msc' uses the paper's Mathematics "
            "Subject Classification (requires data/<pool>/msc_domains.parquet "
            "from sft.pruning.classify_msc)."
        ),
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--no-report", action="store_true",
        help="Skip the post-selection s1K-overlap and domain histogram print.",
    )
    args = parser.parse_args()
    apply_qf = None if not args.no_quality_filter else False

    paths = pool_paths(args.pool)
    src_path = args.input or paths["source"]

    if args.strategy == "random":
        if args.n is None:
            raise SystemExit("--strategy random requires --n")
        table = pq.read_table(src_path)
        indices = random_select(pool_size=table.num_rows, n=args.n, seed=args.seed)
    elif args.strategy == "skill_abundance":
        if args.n is None:
            raise SystemExit("--strategy skill_abundance requires --n")
        skills_path = args.skills or paths["skills"]
        indices = skill_abundance_select(skills_path, n=args.n)
    elif args.select_mode == "thirds":
        if args.position is None:
            raise SystemExit(
                f"--select-mode thirds requires --position {{top,middle,bottom}}"
            )
        if args.n is None:
            raise SystemExit("--select-mode thirds requires --n")
        indices = screen_select(
            strategy=args.strategy,
            position=args.position,
            n=args.n,
            input_path=args.input,
            skills_path=args.skills,
            pool=args.pool,
            apply_quality_filter=apply_qf,
        )
    elif args.select_mode == "top_k":
        if args.direction is None:
            raise SystemExit("--select-mode top_k requires --direction {top,bottom}")
        if args.k is None:
            raise SystemExit("--select-mode top_k requires --k")
        indices = top_k_select(
            strategy=args.strategy,
            k=args.k,
            direction=args.direction,
            input_path=args.input,
            skills_path=args.skills,
            pool=args.pool,
            apply_quality_filter=apply_qf,
        )
    elif args.select_mode == "s1div":
        if args.direction is None:
            raise SystemExit("--select-mode s1div requires --direction {top,bottom}")
        if args.k is None:
            raise SystemExit("--select-mode s1div requires --k")
        indices = s1div_select(
            strategy=args.strategy,
            k=args.k,
            direction=args.direction,
            seed=args.seed,
            temperature=args.temperature,
            weighting=args.weighting,
            domain_key=args.domain_key,
            input_path=args.input,
            skills_path=args.skills,
            pool=args.pool,
            apply_quality_filter=apply_qf,
        )
    else:
        raise SystemExit(f"unknown --select-mode {args.select_mode!r}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_subset(src_path, args.output, indices)

    if args.strategy == "random":
        tag = f"random/n={args.n}"
    elif args.strategy == "skill_abundance":
        tag = f"skill_abundance/n={args.n}"
    elif args.select_mode == "thirds":
        tag = f"{args.strategy}/{args.position}/n={args.n}"
    elif args.select_mode == "top_k":
        tag = f"{args.strategy}/{args.direction}/k={args.k}"
    elif args.select_mode == "s1div":
        tag = f"{args.strategy}/s1div/{args.direction}/k={args.k}/T={args.temperature}"
    print(f"Wrote {len(indices)} rows ({tag}, pool={args.pool}) to {args.output}")

    if not args.no_report:
        source_table = pq.read_table(src_path)
        report_selection(
            indices, source_table, args.pool,
            s1k_source_path=None if args.pool == "s1k" else "data/s1K/s1k.parquet",
            domain_key=args.domain_key,
        )


if __name__ == "__main__":
    main()
