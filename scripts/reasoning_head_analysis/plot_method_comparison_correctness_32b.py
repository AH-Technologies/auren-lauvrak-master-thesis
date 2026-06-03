#!/usr/bin/env python3
"""Plot incremental top-K ablation accuracy across methods for Qwen2.5-32B-Instruct.

Reads per-method stats.json files from systematic_32b/{method}/{bench}/stats.json
and overlays the curves on math500 / aime24 / gpqa.

Methods:
  - eap_ig_correctness  (new: rollout-based correctness attribution, L0 excluded)
  - retrieval
  - random_control (mean curve across seeds + min/max band)
  - circuit_ordered (optional, for context)
"""
import argparse
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def incremental_curve(stats, scale=0.0, n_max=10**9):
    conds = stats["conditions"]
    pat = re.compile(rf"incr_top(\d+)_s{scale}$")
    rows = []
    for name, s in conds.items():
        m = pat.match(name)
        if not m:
            continue
        k = int(m.group(1))
        if k > n_max:
            continue
        rows.append((k, s["pass_at_1_avg"], s["wilson_95_lo"], s["wilson_95_hi"]))
    rows.sort()
    if not rows:
        return None
    ks = np.array([r[0] for r in rows])
    p = np.array([r[1] for r in rows]) * 100
    lo = np.array([r[2] for r in rows]) * 100
    hi = np.array([r[3] for r in rows]) * 100
    return ks, p, lo, hi


def random_curve(stats, scale=0.0):
    conds = stats["conditions"]
    pat = re.compile(rf"rand(\d+)_k(\d+)_s{scale}$")
    by_k = {}
    for name, s in conds.items():
        m = pat.match(name)
        if not m:
            continue
        k = int(m.group(2))
        by_k.setdefault(k, []).append(s["pass_at_1_avg"])
    if not by_k:
        return None
    ks = sorted(by_k)
    means = np.array([np.mean(by_k[k]) for k in ks]) * 100
    mins = np.array([np.min(by_k[k]) for k in ks]) * 100
    maxs = np.array([np.max(by_k[k]) for k in ks]) * 100
    return np.array(ks), means, mins, maxs


def load_stats(base, method, bench):
    p = os.path.join(base, method, bench, "stats.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results/reasoning_head_analysis/ablation/systematic_32b")
    ap.add_argument("--out", default="results/reasoning_head_analysis/ablation/systematic_32b/method_comparison_correctness_3bench.png")
    ap.add_argument("--scale", default="0.0")
    ap.add_argument("--include_circuit", action="store_true",
                    help="Also plot circuit_ordered curve")
    ap.add_argument("--extend_base", default=None,
                    help="Secondary base dir whose curves are spliced in for k>50 "
                         "(e.g. systematic_32b_top128 for the AIR-style 5% sweep)")
    args = ap.parse_args()

    series = [
        ("eap_ig_correctness", "Reasoning heads", "#1f77b4", "o"),
        ("retrieval",          "Retrieval heads", "#9467bd", "^"),
    ]
    if args.include_circuit:
        series.insert(1, ("circuit_ordered", "EAP-IG (prefix contrast, BFS)", "#2ca02c", "s"))

    benches = [("math500", "MATH500 (n=100)"),
               ("aime24",  "AIME 2024 (n=30)"),
               ("gpqa",    "GPQA (n=100)")]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=False)
    for ax in axes:
        ax.tick_params(axis="both", labelsize=12)

    def merge_curves(stats_a, stats_b):
        """Splice the two K-sweeps. Stats_a (0..50) takes precedence on overlap,
        stats_b (>50) extends to higher K. Returns merged (ks, p, lo, hi)."""
        out = []
        for stats in (stats_a, stats_b):
            if stats is None: continue
            cv = incremental_curve(stats, scale=args.scale)
            if cv is None: continue
            ks, p, lo, hi = cv
            for i in range(len(ks)):
                out.append((int(ks[i]), float(p[i]), float(lo[i]), float(hi[i])))
        # dedupe (keep first = stats_a's value if overlap)
        seen = set(); merged = []
        for row in out:
            k = row[0]
            if k in seen: continue
            seen.add(k); merged.append(row)
        merged.sort()
        if not merged: return None
        import numpy as np
        ks = np.array([r[0] for r in merged])
        p  = np.array([r[1] for r in merged])
        lo = np.array([r[2] for r in merged])
        hi = np.array([r[3] for r in merged])
        return ks, p, lo, hi

    for ax, (bench, title) in zip(axes, benches):
        for key, label, color, marker in series:
            stats_a = load_stats(args.base, key, bench)
            stats_b = load_stats(args.extend_base, key, bench) if args.extend_base else None
            cv = merge_curves(stats_a, stats_b)
            if cv is None:
                continue
            ks, p, lo, hi = cv
            ax.plot(ks, p, marker=marker, color=color, label=label, linewidth=1.8, markersize=5)
            ax.fill_between(ks, lo, hi, color=color, alpha=0.15)

        rand_a = load_stats(args.base, "random_control", bench)
        rand_b = load_stats(args.extend_base, "random_control", bench) if args.extend_base else None
        # Build random curve combining both sources
        merged_rand_ks = []
        for st in (rand_a, rand_b):
            if st is None: continue
            rc = random_curve(st, scale=args.scale)
            if rc is None: continue
            rks, rmean, rmin, rmax = rc
            for i in range(len(rks)):
                merged_rand_ks.append((int(rks[i]), float(rmean[i]), float(rmin[i]), float(rmax[i])))
        if merged_rand_ks:
            seen = set(); dedup = []
            for row in merged_rand_ks:
                if row[0] in seen: continue
                seen.add(row[0]); dedup.append(row)
            dedup.sort()
            import numpy as np
            rks = np.array([r[0] for r in dedup])
            rmean = np.array([r[1] for r in dedup])
            rmin = np.array([r[2] for r in dedup])
            rmax = np.array([r[3] for r in dedup])
            ax.plot(rks, rmean, marker="D", color="#d62728", linewidth=1.6,
                    linestyle="--", label="Random heads", markersize=4)
            ax.fill_between(rks, rmin, rmax, color="#d62728", alpha=0.12)

        # Baseline horizontal line (use any method that has it)
        base_val = None
        for key, _, _, _ in series:
            s = load_stats(args.base, key, bench)
            if s and "baseline" in s["conditions"]:
                base_val = s["conditions"]["baseline"]["pass_at_1_avg"] * 100
                break
        if base_val is not None:
            ax.axhline(base_val, ls=":", color="black", linewidth=1.0,
                       label="baseline")

        ax.set_xlabel("Number of heads ablated (top-K)", fontsize=14)
        ax.set_title(title, fontsize=15)
        ax.grid(alpha=0.3)
        ax.set_xlim(left=0)

    axes[0].set_ylabel("pass@1 (%)", fontsize=14)
    axes[0].legend(loc="lower left", fontsize=12.5, framealpha=0.92)
    fig.suptitle("Qwen2.5-32B-Instruct: incremental top-K ablation by attribution method", fontsize=17)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
