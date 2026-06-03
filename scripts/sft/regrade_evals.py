"""Re-grade existing eval JSONs with the RLVR (deepscaler) math grader.

Walks every `*.json` under `--dir`, recomputes per-example `correct` and
per-benchmark `accuracy` using the deepscaler/SymPy grader (the same one
used in RLVR training rewards and `eval_timeseries`). Saves a `.bak` of
the original next to each file the first time it touches that file.

Schema we read/write:
    {
      "model": ...,
      "results": {
        "<bench>": { "accuracy": float (%), "correct": int, "total": int, ... },
        ...
      },
      "detailed_results": {
        "<bench>": [
          { "question", "gold", "predicted", "correct": bool, ... },
          ...
        ],
        ...
      }
    }

Math benches (`math500`, `aime24`, `aime25`, `amc`) go through the SymPy
grader chain. `gpqa` stays on uppercase-letter compare.

Usage:
    python scripts/sft/regrade_evals.py --dir eval_results/s1bench
    python scripts/sft/regrade_evals.py --dir eval_results/s1bench --dry-run
    python scripts/sft/regrade_evals.py --dir eval_results              # AMC+AIME25 evals
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from rlvr.rewards.deepscaler_reward import (
    grade_answer_mathd,
    grade_answer_sympy,
)


def is_correct(predicted: str | None, gold: str, answer_type: str = "boxed") -> bool:
    if predicted is None:
        return False
    if answer_type == "mcq":
        return predicted.strip().upper() == gold.strip().upper()
    try:
        if grade_answer_mathd(predicted, gold):
            return True
    except Exception:
        pass
    try:
        if grade_answer_sympy(predicted, gold):
            return True
    except Exception:
        pass
    return False


BENCH_ANSWER_TYPE = {
    "math500": "boxed",
    "aime24": "boxed",
    "aime25": "boxed",
    "amc": "boxed",
    "gpqa": "mcq",
}


def regrade_file(path: Path, dry_run: bool = False) -> dict:
    """Re-grade one eval JSON. Returns a per-bench summary of flips."""
    with open(path) as f:
        data = json.load(f)
    results = data.get("results", {})
    detailed = data.get("detailed_results", {})

    summary = {"benches": {}}
    for bench, examples in detailed.items():
        answer_type = BENCH_ANSWER_TYPE.get(bench, "boxed")
        new_correct = 0
        f2t = 0  # was wrong under legacy grader, now right under new
        t2f = 0  # was right, now wrong — should be ~0; logs anything weird
        for ex in examples:
            old = bool(ex.get("correct", False))
            new = is_correct(ex.get("predicted"), ex.get("gold", ""), answer_type)
            if new and not old:
                f2t += 1
            elif old and not new:
                t2f += 1
            if not dry_run:
                ex["correct"] = new
            if new:
                new_correct += 1
        total = len(examples)
        old_acc = results.get(bench, {}).get("accuracy", 0.0)
        new_acc = 100.0 * new_correct / total if total else 0.0
        summary["benches"][bench] = {
            "old_acc": old_acc,
            "new_acc": new_acc,
            "delta": new_acc - old_acc,
            "f2t": f2t,
            "t2f": t2f,
            "total": total,
        }
        if not dry_run:
            results[bench]["accuracy"] = new_acc
            results[bench]["correct"] = new_correct

    if not dry_run:
        bak = path.with_suffix(path.suffix + ".bak")
        if not bak.exists():
            shutil.copy(path, bak)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dir", default="eval_results/s1bench",
        help="Directory containing eval JSONs to re-grade.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Compute new accuracy + flips but don't modify files.",
    )
    args = parser.parse_args()

    paths = sorted(Path(args.dir).glob("*.json"))
    print(
        f"Re-grading {len(paths)} eval JSONs in {args.dir}"
        f"{' (dry run, no writes)' if args.dry_run else ''}\n"
    )
    if not paths:
        return

    # Wide enough for any cell name we currently have
    print(f"  {'cell':<42} {'bench':<8} {'old%':>6} {'new%':>6} {'Δ':>6} {'F→T':>4} {'T→F':>4}")
    print("  " + "-" * 88)

    grand = {"f2t": 0, "t2f": 0, "by_bench": {}}
    for path in paths:
        cell = path.stem
        try:
            s = regrade_file(path, dry_run=args.dry_run)
        except Exception as e:
            print(f"  {cell:<42} ERROR: {e}")
            continue
        for bench, b in s["benches"].items():
            print(
                f"  {cell:<42} {bench:<8} {b['old_acc']:>6.2f} {b['new_acc']:>6.2f}"
                f" {b['delta']:>+6.2f} {b['f2t']:>4} {b['t2f']:>4}"
            )
            grand["f2t"] += b["f2t"]
            grand["t2f"] += b["t2f"]
            d = grand["by_bench"].setdefault(bench, {"old": 0, "new": 0, "n": 0})
            d["old"] += b["old_acc"] * b["total"] / 100.0
            d["new"] += b["new_acc"] * b["total"] / 100.0
            d["n"] += b["total"]

    print()
    print(f"Aggregate flips: F→T = {grand['f2t']},  T→F = {grand['t2f']}")
    print()
    print("Per-bench corpus-wide accuracy shift:")
    print(f"  {'bench':<10} {'old%':>6} {'new%':>6} {'Δ':>6} {'n':>6}")
    for bench, d in sorted(grand["by_bench"].items()):
        old_pct = 100.0 * d["old"] / d["n"] if d["n"] else 0.0
        new_pct = 100.0 * d["new"] / d["n"] if d["n"] else 0.0
        print(f"  {bench:<10} {old_pct:>6.2f} {new_pct:>6.2f} {new_pct - old_pct:>+6.2f} {d['n']:>6}")


if __name__ == "__main__":
    main()
