"""Build the round-1 condition manifest (JSONL).

Encodes every condition from the locked-in plan:

  A    = top-K ablation across 4 models (96 evals)
  An   = random K=1/3/5 noise band, 5 seeds each, on pi1 chat_suffix MATH500
         and pi1 chat_plain MATH500 (30 evals)
  B    = cross-model swap pi1 ↔ dsr_full (12 evals)
  C    = top-3 / bot-3 amplification × {1.1, 1.5, 2.0}, pi1 + dsr_full (72)
  D    = bot-K ablation pi1 + dsr_full (36)
  L27  = L27.MLP amplification × {1.5, 2.0}, pi1 + dsr_full (24)
  E    = Instruct standalone (66 evals + 2 attribution runs, attributions handled
         separately by entropy_attribution_v2.py; evals listed here)

Each manifest entry is a self-contained JSON object that `run_one_condition.py`
can consume.

Usage:
  python generate_manifests.py --output_dir results/.../ablation_thesis_round1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from head_sets import (LABEL_TO_MODEL_PATH, top_heads, bot_heads, top_mlps,
                        random_heads, model_path)

PROJECT = Path(__file__).resolve().parents[3]

ALL_DATASETS = ["math500", "aime24", "gpqa"]
ALL_VARIANTS = ["chat_suffix", "chat_plain"]

A_MODELS = ["pi1", "pi13", "dsr_full", "pi1_nosuffix"]
NOISE_BAND_CELL_VARIANTS = ["chat_suffix", "chat_plain"]
NOISE_BAND_K_VALUES = [1, 3, 5]
NOISE_BAND_SEEDS = [42, 17, 99, 314, 2718]
B_PAIR = ("pi1", "dsr_full")
C_MODELS = ["pi1", "dsr_full"]
C_SCALES = [1.1, 1.5, 2.0]
D_MODELS = ["pi1", "dsr_full"]
L27_MODELS = ["pi1", "dsr_full"]
L27_SCALES = [1.5, 2.0]

# Set by main() from --attribution_variant; used by every gen_* function
# when looking up top/bot head sets.
ATTRIBUTION_VARIANT = "chat_suffix"


def _base_spec(label: str, sub_exp: str, model_label: str,
                head_mods=None, mlp_mods=None,
                datasets=None, variants=None) -> dict:
    return {
        "sub_exp": sub_exp,
        "label": label,
        "model_label": model_label,
        "model_path": model_path(model_label),
        "head_mods": head_mods or [],
        "mlp_mods": mlp_mods or [],
        "datasets": datasets or list(ALL_DATASETS),
        "variants": variants or list(ALL_VARIANTS),
        "n_sampled": 8,
        "temperature": 0.6,
        "max_tokens": 3072,
        "gpu_memory_utilization": 0.85,
        "max_model_len": 4096,
    }


def _heads_to_mods(heads, scale: float):
    return [[L, H, scale] for (L, H) in heads]


def gen_A() -> list[dict]:
    out = []
    for m in A_MODELS:
        out.append(_base_spec(f"{m}_baseline", "A", m))
        for k in (1, 3, 5):
            heads = top_heads(m, k, ATTRIBUTION_VARIANT)
            out.append(_base_spec(
                f"{m}_ablate_top{k}", "A", m,
                head_mods=_heads_to_mods(heads, 0.0)))
    return out


def gen_A_noise() -> list[dict]:
    out = []
    for variant in NOISE_BAND_CELL_VARIANTS:
        for k in NOISE_BAND_K_VALUES:
            for seed in NOISE_BAND_SEEDS:
                heads = random_heads(k, seed=seed)
                out.append(_base_spec(
                    f"pi1_random{k}_seed{seed}_{variant}",
                    "A_noise", "pi1",
                    head_mods=_heads_to_mods(heads, 0.0),
                    datasets=["math500"],
                    variants=[variant]))
    return out


def gen_B() -> list[dict]:
    """Off-diagonals only: pi1 with dsr_full's heads, dsr_full with pi1's heads."""
    out = []
    pi1_top3 = top_heads("pi1", 3, ATTRIBUTION_VARIANT)
    dsr_top3 = top_heads("dsr_full", 3, ATTRIBUTION_VARIANT)
    out.append(_base_spec(
        "pi1_ablate_dsr_full_top3", "B", "pi1",
        head_mods=_heads_to_mods(dsr_top3, 0.0)))
    out.append(_base_spec(
        "dsr_full_ablate_pi1_top3", "B", "dsr_full",
        head_mods=_heads_to_mods(pi1_top3, 0.0)))
    return out


def gen_C() -> list[dict]:
    out = []
    for m in C_MODELS:
        t3 = top_heads(m, 3, ATTRIBUTION_VARIANT)
        b3 = bot_heads(m, 3, ATTRIBUTION_VARIANT)
        for scale in C_SCALES:
            out.append(_base_spec(
                f"{m}_amp_top3_x{scale}", "C", m,
                head_mods=_heads_to_mods(t3, scale)))
            out.append(_base_spec(
                f"{m}_amp_bot3_x{scale}", "C", m,
                head_mods=_heads_to_mods(b3, scale)))
    return out


def gen_D() -> list[dict]:
    """Bot-K ablation (no baseline — reused from A)."""
    out = []
    for m in D_MODELS:
        for k in (1, 3, 5):
            heads = bot_heads(m, k, ATTRIBUTION_VARIANT)
            out.append(_base_spec(
                f"{m}_ablate_bot{k}", "D", m,
                head_mods=_heads_to_mods(heads, 0.0)))
    return out


def gen_L27() -> list[dict]:
    out = []
    for m in L27_MODELS:
        for scale in L27_SCALES:
            out.append(_base_spec(
                f"{m}_amp_L27mlp_x{scale}", "L27", m,
                mlp_mods=[[27, scale]]))
    return out


def gen_E_evals() -> list[dict]:
    """Instruct evals — relies on `instruct_*` attribution dumps being present
    by the time this runs."""
    out = []
    out.append(_base_spec("instruct_baseline", "E", "instruct"))
    # Conditional on attribution being done. Manifest will fail loudly if
    # the attributions aren't there yet; that's the desired dependency check.
    try:
        for k in (1, 3, 5):
            t = top_heads("instruct", k, ATTRIBUTION_VARIANT)
            b = bot_heads("instruct", k, ATTRIBUTION_VARIANT)
            out.append(_base_spec(
                f"instruct_ablate_top{k}", "E", "instruct",
                head_mods=_heads_to_mods(t, 0.0)))
            out.append(_base_spec(
                f"instruct_ablate_bot{k}", "E", "instruct",
                head_mods=_heads_to_mods(b, 0.0)))
        for scale in (1.5, 2.0):
            t3 = top_heads("instruct", 3, ATTRIBUTION_VARIANT)
            b3 = bot_heads("instruct", 3, ATTRIBUTION_VARIANT)
            out.append(_base_spec(
                f"instruct_amp_top3_x{scale}", "E", "instruct",
                head_mods=_heads_to_mods(t3, scale)))
            out.append(_base_spec(
                f"instruct_amp_bot3_x{scale}", "E", "instruct",
                head_mods=_heads_to_mods(b3, scale)))
    except FileNotFoundError:
        print("  [warn] instruct attribution not yet available — E manifest "
              "will only include baseline. Re-run after E.1 finishes.")
    return out


def split_manifest(specs: list[dict], n_chunks: int, output_dir: Path,
                    base_name: str = "manifest") -> list[Path]:
    """Split specs round-robin into n_chunks files; balances total work."""
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[list[dict]] = [[] for _ in range(n_chunks)]
    # Round-robin so each chunk has a mix of expensive (MATH500) and cheap
    # (AIME-only noise band) conditions.
    for i, s in enumerate(specs):
        chunks[i % n_chunks].append(s)
    paths = []
    for i, chunk in enumerate(chunks):
        p = output_dir / f"{base_name}_chunk_{i+1:02d}.jsonl"
        with open(p, "w") as f:
            for s in chunk:
                f.write(json.dumps(s) + "\n")
        paths.append(p)
        print(f"  wrote {p}  ({len(chunk)} conditions)")
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", required=True, type=Path)
    ap.add_argument("--n_chunks", type=int, default=4,
                    help="Split conditions into N JSONL files (default 4 = "
                         "one per GPU on a 4-GPU slurm job).")
    ap.add_argument("--include_instruct", action="store_true",
                    help="Include E (Instruct) conditions. Requires the "
                         "attribution dumps to be present.")
    ap.add_argument("--attribution_variant", default="chat_suffix",
                    choices=["chat_suffix", "chat_plain"],
                    help="Which attribution dump to draw top/bot heads from. "
                         "Default chat_suffix (matches round-1 suffix-attr run).")
    ap.add_argument("--skip_noise_band", action="store_true",
                    help="Skip A_noise (random-head specificity band). Useful "
                         "for the plain-attr re-run since random heads don't "
                         "depend on attribution.")
    args = ap.parse_args()

    global ATTRIBUTION_VARIANT
    ATTRIBUTION_VARIANT = args.attribution_variant
    print(f"=== Using attribution variant: {ATTRIBUTION_VARIANT} ===\n")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir = args.output_dir / "manifests"

    sub_exp_funcs = [("A", gen_A), ("B", gen_B), ("C", gen_C),
                     ("D", gen_D), ("L27", gen_L27)]
    if not args.skip_noise_band:
        sub_exp_funcs.insert(1, ("A_noise", gen_A_noise))
    if args.include_instruct:
        sub_exp_funcs.append(("E", gen_E_evals))

    all_specs: list[dict] = []
    for name, fn in sub_exp_funcs:
        specs = fn()
        print(f"sub-exp {name}: {len(specs)} conditions")
        # Also write per-sub-exp manifest for clarity / debugging
        per_path = manifest_dir / f"{name}.jsonl"
        per_path.parent.mkdir(parents=True, exist_ok=True)
        with open(per_path, "w") as f:
            for s in specs:
                f.write(json.dumps(s) + "\n")
        all_specs.extend(specs)

    # Estimate total eval cells (a condition can cover multiple cells)
    n_cells = sum(len(s["datasets"]) * len(s["variants"]) for s in all_specs)
    print(f"\nTotal conditions: {len(all_specs)}")
    print(f"Total cells (= eval JSON files): {n_cells}")

    print(f"\nSplitting into {args.n_chunks} chunks...")
    split_manifest(all_specs, args.n_chunks, manifest_dir)

    # Also write the consolidated all-conditions manifest
    full = manifest_dir / "all_conditions.jsonl"
    with open(full, "w") as f:
        for s in all_specs:
            f.write(json.dumps(s) + "\n")
    print(f"\nWrote consolidated {full}")


if __name__ == "__main__":
    main()
