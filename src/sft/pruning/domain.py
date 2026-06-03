"""Domain labels for the diversity-aware selection mode.

The s1 paper's stage-3 selection samples uniformly over *domains* and
within-domain weights by trace length. We replicate that machinery but
swap "trace length" for the active strategy's score (see `prune.py::s1div_select`).

The domain key has to be stable per row, comparable across pools, and
fine enough to actually balance the cells but coarse enough that every
domain has at least a few candidates after scoring.

We use `source_type` directly: it already encodes a meaningful split
(`qfq/openaimath/Intermediate Algebra`, `AI-MO/NuminaMath-CoT/aops_forum`,
etc.) without needing to parse the heterogeneous `metadata` JSON.
Empty / null values fall back to `cot_type` and finally to the literal
string `"unknown"`.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from sft.pruning.pool import pool_paths, safe_take


def _row_domain(cot_type: str | None, source_type: str | None) -> str:
    if source_type:
        return source_type
    if cot_type:
        return cot_type
    return "unknown"


def derive_domain_labels(
    table: pa.Table,
    pool: str,
    *,
    cache: bool = True,
    domain_key: str = "source_type",
) -> list[str]:
    """Return the domain string for each row of `table`.

    `domain_key` selects the taxonomy:

      - "source_type" (default): coarse domain = source_type or cot_type
        fallback. Always available — no extra precompute required.
      - "msc": paper-faithful MSC categories from
        `data/<pool>/msc_domains.parquet` (produced by
        `sft.pruning.classify_msc`). Rows missing from that parquet (failed
        classification, or pre-quality-filter rows) fall back to the
        source_type label so the function still returns N strings —
        the s1div sampler will simply ignore them via the quality mask.

    Cached to `pool_paths(pool)['domains']` for source_type and to
    `pool_paths(pool)['dir']/domains_msc.parquet` for msc. A row-count
    mismatch invalidates the cache; the labels are recomputed and
    rewritten.
    """
    if domain_key not in ("source_type", "msc"):
        raise ValueError(f"domain_key must be 'source_type' or 'msc', got {domain_key!r}")

    if domain_key == "source_type":
        cache_path = Path(pool_paths(pool)["domains"])
    else:
        cache_path = Path(pool_paths(pool)["dir"]) / "domains_msc.parquet"

    if cache and cache_path.exists():
        cached = pq.read_table(str(cache_path))
        if cached.num_rows == table.num_rows:
            return cached.column("domain").to_pylist()

    n = table.num_rows
    cot_types = (
        table.column("cot_type").to_pylist()
        if "cot_type" in table.column_names else [None] * n
    )
    source_types = (
        table.column("source_type").to_pylist()
        if "source_type" in table.column_names else [None] * n
    )
    fallback = [_row_domain(c, s) for c, s in zip(cot_types, source_types)]

    if domain_key == "source_type":
        labels = fallback
    else:
        # MSC: read msc_domains.parquet, splice by index, fall back to source_type
        # for rows not present (or rows whose classification failed → msc_code is null).
        msc_path = Path(pool_paths(pool)["dir"]) / "msc_domains.parquet"
        if not msc_path.exists():
            raise FileNotFoundError(
                f"{msc_path} not found. Run "
                f"`python -m sft.pruning.classify_msc --pool {pool}` to "
                "produce MSC labels first."
            )
        msc_tbl = pq.read_table(str(msc_path))
        idx_to_title: dict[int, str | None] = dict(zip(
            msc_tbl.column("index").to_pylist(),
            msc_tbl.column("msc_title").to_pylist(),
        ))
        labels = [
            idx_to_title.get(i) or fallback[i]
            for i in range(n)
        ]

    if cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({"index": list(range(len(labels))), "domain": labels}),
            str(cache_path),
        )
    return labels


def domain_histogram(labels: list[str]) -> Counter:
    """Counter of {domain: row_count}, preserving Counter's most_common order."""
    return Counter(labels)


def s1k_overlap_count(selected_table: pa.Table, s1k_table: pa.Table) -> int:
    """Count rows in `selected_table` that also appear in s1K, by question text.

    Question text is the most robust shared key: `metadata.unique_id` is
    only populated for the MATH-derived rows, while every row has a
    question. Whitespace-sensitive — we don't normalise, because s1K and
    its 59K parent share the same upstream cleaning so byte-identical
    questions are expected.
    """
    if "question" not in selected_table.column_names:
        return 0
    s1k_qs = set(s1k_table.column("question").to_pylist())
    selected_qs = selected_table.column("question").to_pylist()
    return sum(1 for q in selected_qs if q in s1k_qs)


def report_selection(
    selected_indices: list[int],
    source_table: pa.Table,
    pool: str,
    *,
    s1k_source_path: str | None = "data/s1K/s1k.parquet",
    histogram_top_n: int = 20,
    domain_key: str = "source_type",
) -> None:
    """Print s1K-overlap and the domain histogram for a selected subset.

    Called from `prune.py` after every selection so we have the cell's
    shape on the slurm log without having to re-run anything. `s1k_source_path`
    can be set to None to skip the overlap report (e.g. when the selection
    is on the s1K pool itself, which would be 100% trivially).
    """
    selected = safe_take(source_table, selected_indices)

    print(f"\n--- selection report ---")
    print(f"  rows: {selected.num_rows}")

    if s1k_source_path and pool != "s1k":
        try:
            s1k_table = pq.read_table(s1k_source_path)
            overlap = s1k_overlap_count(selected, s1k_table)
            pct = 100.0 * overlap / max(1, selected.num_rows)
            print(f"  s1K overlap: {overlap} / {selected.num_rows} ({pct:.1f}%)")
        except FileNotFoundError:
            print(f"  s1K overlap: skipped ({s1k_source_path} not found)")

    labels = derive_domain_labels(selected, pool, cache=False, domain_key=domain_key)
    hist = domain_histogram(labels)
    n_domains = len(hist)
    print(f"  domains present: {n_domains}")
    print(f"  top {min(histogram_top_n, n_domains)} domains:")
    for dom, count in hist.most_common(histogram_top_n):
        pct = 100.0 * count / max(1, selected.num_rows)
        print(f"    {count:5d} ({pct:5.1f}%)  {dom}")


__all__ = [
    "derive_domain_labels",
    "domain_histogram",
    "report_selection",
    "s1k_overlap_count",
]
