"""Path resolution for *data pools* — generalises the s1K-specific paths so
the same pruning code can score, partition, and prune any dataset that
shares the s1K schema (`question`, `solution`, `thinking_trajectories`, ...).

A pool is just a name pointing at a directory `data/<pool>/`. The pool's
source parquet plus all its derived precomputes (base NLL, AIR scores,
domain labels, etc.) live alongside each other in that directory, so a
single `--pool <name>` flag is enough to redirect the entire pipeline at
a different dataset.

Backwards compatibility: the existing s1K layout (`data/s1K/s1k.parquet`,
`data/s1K/s1k_base_nll.parquet`, ...) predates this abstraction. The
special pool name `"s1k"` returns those legacy paths verbatim, so callers
that default to it observe no change.

Contract: `pool_paths(pool)` always returns the same set of keys regardless
of pool, with sensible defaults for files that haven't been computed yet.
The caller is responsible for checking existence before reading.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa


# Legacy s1K layout, frozen so existing parquets keep working.
_S1K_LEGACY = {
    "dir":                     "data/s1K",
    "source":                  "data/s1K/s1k.parquet",
    "skills":                  "data/s1K/s1k_skills.parquet",
    "base_nll":                "data/s1K/s1k_base_nll.parquet",
    "base_nll_response_only":  "data/s1K/s1k_base_nll_response_only.parquet",
    "air_template":            "data/s1K/s1k_air_{source}_d{pct:03d}.parquet",
    "domains":                 "data/s1K/s1k_domains.parquet",
    "skill_coverage_rank":     "data/s1K/s1k_skill_coverage_rank.parquet",
    "pruned_dir":              "data/s1K/pruned",
}


def pool_dir(pool: str) -> str:
    """Filesystem directory for `pool`. Existing s1K stays at data/s1K."""
    return _S1K_LEGACY["dir"] if pool == "s1k" else f"data/{pool}"


def pool_paths(pool: str) -> dict[str, str]:
    """Return the canonical set of paths for a pool.

    Keys (always present, file may or may not exist on disk):
      - source: source parquet (input to scoring)
      - skills: hand-tagged skills parquet (only s1K has this today)
      - base_nll, base_nll_response_only: outputs of compute_base_nll
      - air_template: format string for AIR cache files (.format(source=..., pct=...))
      - domains: cached domain labels from derive_domain_labels
      - skill_coverage_rank: cached greedy ranking from skill_coverage
      - pruned_dir: where prune.py writes selected subsets
    """
    if pool == "s1k":
        return dict(_S1K_LEGACY)
    base = pool_dir(pool)
    return {
        "dir":                    base,
        "source":                 f"{base}/source.parquet",
        "skills":                 f"{base}/skills.parquet",
        "base_nll":               f"{base}/base_nll.parquet",
        "base_nll_response_only": f"{base}/base_nll_response_only.parquet",
        "air_template":           f"{base}/air_{{source}}_d{{pct:03d}}.parquet",
        "domains":                f"{base}/domains.parquet",
        "skill_coverage_rank":    f"{base}/skill_coverage_rank.parquet",
        "pruned_dir":             f"{base}/pruned",
    }


def air_cache_path(pool: str, source: str, fraction: float) -> str:
    """Convenience: format the AIR cache path for (pool, source, δ).

    Mirrors `air.cache_path` but pool-aware. The pct field is 3-digit
    zero-padded percent (`d050` for 5%) so filenames sort sensibly when
    multiple δ values coexist.
    """
    pct = int(round(fraction * 1000))
    return pool_paths(pool)["air_template"].format(source=source, pct=pct)


def ensure_pool_dir(pool: str) -> Path:
    """Create the pool directory and return it as a Path."""
    p = Path(pool_dir(pool))
    p.mkdir(parents=True, exist_ok=True)
    return p


_P_NUMBER_RE = None       # compiled lazily
_BOLD_DIGIT_RE = None


def quality_filter(table: pa.Table) -> list[bool]:
    """Paper-faithful s1 stage-1 quality filter — boolean keep-mask.

    Reproduces `data/filter.ipynb` from github.com/simplescaling/s1
    (the "drop NAs" + "drop weird strings" cells). True at index i means
    "keep row i"; False means "drop it before scoring/selection".

    Stage 1a — drop rows where `solution` is null or empty. The paper's
    featurization needs the solution to compute Qwen-correctness, so all
    no-solution rows fail featurization and get dropped. Affects the
    OlympicArena, LiveCodeBench, codegenning, and partly the sat_en sources
    in `data_ablation_full59K` (4764 of 58986 rows).

    Stage 1b — drop rows whose question matches any of these patterns
    (verbatim from filter.ipynb):
      - "[asy]" (Asymptote diagram source), unless the source_type
        contains "AIME" (their AIME asymptote diagrams render cleanly)
      - "![Image]" (broken markdown image references)
      - "p<N>." for any N in 1..999 — multi-problem PDF numbering
      - bolded labels with digits inside (e.g. "**1.**", "**(a)**"),
        matched by  r'\\*\\*(?=.*\\d)[^\\s\\]]*\\*\\*'

    On `data_ablation_full59K` this drops 7274 rows (12.3%), matching the
    paper's reported 59029→51581 reduction within 0.3% (we keep 87.7% vs
    paper's 87.4%). Returns a list[bool] of length table.num_rows so the
    caller can mask scores in place without re-indexing the pool.
    """
    import re
    global _P_NUMBER_RE, _BOLD_DIGIT_RE
    if _P_NUMBER_RE is None:
        _P_NUMBER_RE = re.compile(r'p\d{1,3}\.')
        _BOLD_DIGIT_RE = re.compile(r'\*\*(?=.*\d)[^\s\]]*\*\*')

    n = table.num_rows
    cols = table.column_names
    questions = table.column("question").to_pylist() if "question" in cols else [""] * n
    solutions = table.column("solution").to_pylist() if "solution" in cols else [""] * n
    sources   = table.column("source_type").to_pylist() if "source_type" in cols else [""] * n

    mask: list[bool] = [True] * n
    n_null_sol = 0
    n_weird = 0
    for i in range(n):
        if not solutions[i]:
            mask[i] = False
            n_null_sol += 1
            continue
        q = questions[i] or ""
        src = sources[i] or ""
        if "![Image]" in q:
            mask[i] = False; n_weird += 1; continue
        if _P_NUMBER_RE.search(q):
            mask[i] = False; n_weird += 1; continue
        if _BOLD_DIGIT_RE.search(q):
            mask[i] = False; n_weird += 1; continue
        if "[asy]" in q and "AIME" not in src:
            mask[i] = False; n_weird += 1; continue

    kept = sum(mask)
    print(f"[quality_filter] kept {kept}/{n} ({100*kept/n:.1f}%); "
          f"dropped {n_null_sol} null-solution + {n_weird} weird-string")
    return mask


def safe_take(table: pa.Table, indices) -> pa.Table:
    """`table.take(indices)` that doesn't blow up on big string columns.

    Bare `pa.Table.take` concatenates the underlying chunks before slicing,
    which uses int32 offsets for `string` arrays. On the 59K pool the
    `thinking_trajectories` and `metadata` columns total >2 GB across chunks,
    so the concat overflows ("offset overflow while concatenating arrays").
    Casting `string` → `large_string` (and `list<string>` → `large_list<large_string>`)
    switches the offsets to int64, lifting the limit.

    The cast is per-column, so we don't pay extra memory beyond the columns
    that actually need it. Type-stable on already-large columns.
    """
    new_table = table
    for i, field in enumerate(new_table.schema):
        new_type = None
        if pa.types.is_string(field.type):
            new_type = pa.large_string()
        elif pa.types.is_list(field.type) and pa.types.is_string(field.type.value_type):
            new_type = pa.large_list(pa.large_string())
        if new_type is None:
            continue
        new_col = new_table.column(i).cast(new_type)
        new_table = new_table.set_column(i, pa.field(field.name, new_type), new_col)
    return new_table.take(pa.array(list(indices), type=pa.int64()))


__all__ = [
    "air_cache_path",
    "ensure_pool_dir",
    "pool_dir",
    "pool_paths",
    "quality_filter",
    "safe_take",
]
