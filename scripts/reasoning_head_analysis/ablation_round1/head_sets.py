"""Deterministic head-set lookup for the round-1 ablation/amplification grid.

For each trained model we have entropy attribution dumps at step 800 produced
by `entropy_attribution_v2.py` (both chat_suffix and chat_plain variants).
This module surfaces top-K and bottom-K heads + MLPs from those dumps so the
manifest generator + the eval script see exactly the same numbers.

Convention: head sets are extracted from the **chat_suffix** attribution
(the training-distribution-matching format). Top-K = K largest *positive*
attribution scores (entropy drivers). Bottom-K = K most-*negative* scores
(anti-entropy / entropy suppressors).
"""
from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

PROJECT = Path(__file__).resolve().parents[3]
IDENT_ENTROPY = PROJECT / "results/reasoning_head_analysis/identification_thesis/entropy"

# Mapping from short label → full model directory name
LABEL_TO_MODEL_DIR = {
    "pi1":          "grpo_pi1_math500_lr_increased_multi_val",
    "pi13":         "grpo_pi13_math500_v2_rerun2",
    "pi1_noent":    "grpo_pi1_math500_v2_noent",
    "pi13_noent":   "grpo_pi13_math500_v2_noent",
    "pi1_nosuffix": "grpo_pi1_nosuffix_math500_v2",
    "dsr_128":      "grpo_dsr_128_math500_v2",
    "dsr_full":     "grpo_dsr_full_math500_v2_run2",
    "instruct":     None,  # filled in at runtime via HF path
}

# Mapping from short label → checkpoint path (HF format)
LABEL_TO_MODEL_PATH = {
    "pi1":          PROJECT / "models/grpo_pi1_math500_lr_increased_multi_val/global_step_800",
    "pi13":         PROJECT / "models/grpo_pi13_math500_v2_rerun2/global_step_800",
    "pi1_noent":    PROJECT / "models/grpo_pi1_math500_v2_noent/global_step_800",
    "pi13_noent":   PROJECT / "models/grpo_pi13_math500_v2_noent/global_step_800",
    "pi1_nosuffix": PROJECT / "models/grpo_pi1_nosuffix_math500_v2/global_step_800",
    "dsr_128":      PROJECT / "models/grpo_dsr_128_math500_v2/global_step_800",
    "dsr_full":     PROJECT / "models/grpo_dsr_full_math500_v2_run2/global_step_800",
    "instruct":     Path("/cluster/projects/nn12068k/haaklau/.cache/huggingface/hub/"
                         "models--Qwen--Qwen2.5-Math-1.5B-Instruct/snapshots/"
                         "aafeb0fc6f22cbf0eaeed126eff8be45b0360a35"),
}


@lru_cache(maxsize=64)
def _load_attribution(label: str, variant: str = "chat_suffix") -> dict:
    """Load entropy_attribution_v2 dump for (label, variant) at step 800."""
    if label == "instruct":
        path = IDENT_ENTROPY / f"instruct_{variant}/instruct_{variant}_entropy_attribution_v2.json"
    else:
        path = (IDENT_ENTROPY / f"{label}_step800_{variant}"
                / f"{label}_step800_{variant}_entropy_attribution_v2.json")
    if not path.exists():
        raise FileNotFoundError(f"attribution missing for {label} / {variant}: {path}")
    with open(path) as f:
        return json.load(f)


def _parse_head(s: str) -> Tuple[int, int]:
    """'L17.H7' -> (17, 7)."""
    L = int(s.split(".")[0][1:])
    H = int(s.split(".")[1][1:])
    return (L, H)


def _parse_mlp(s: str) -> int:
    """'L27.MLP' -> 27."""
    return int(s.split(".")[0][1:])


def top_heads(label: str, k: int, variant: str = "chat_suffix",
               excluded_layers: List[int] | None = None) -> List[Tuple[int, int]]:
    """K largest-positive attribution scores.

    excluded_layers: skip any head whose layer index is in this list. Used
    by round-2 to filter out L0 heads whose large activation magnitude can
    dominate attribution when entropy signal is weak.
    """
    d = _load_attribution(label, variant)
    items = sorted(d["head_scores"].items(), key=lambda x: -x[1])
    excl = set(excluded_layers or [])
    heads = [_parse_head(name) for name, _ in items]
    heads = [h for h in heads if h[0] not in excl]
    return heads[:k]


def bot_heads(label: str, k: int, variant: str = "chat_suffix",
               excluded_layers: List[int] | None = None) -> List[Tuple[int, int]]:
    """K most-negative attribution scores. Same excluded_layers convention as top_heads."""
    d = _load_attribution(label, variant)
    items = sorted(d["head_scores"].items(), key=lambda x: x[1])
    excl = set(excluded_layers or [])
    heads = [_parse_head(name) for name, _ in items]
    heads = [h for h in heads if h[0] not in excl]
    return heads[:k]


def top_mlps(label: str, k: int, variant: str = "chat_suffix") -> List[int]:
    d = _load_attribution(label, variant)
    items = sorted(d["mlp_scores"].items(), key=lambda x: -x[1])
    return [_parse_mlp(name) for name, _ in items[:k]]


def random_heads(k: int, seed: int, n_layers: int = 28, n_heads: int = 12,
                  excluded: List[Tuple[int, int]] | None = None
                  ) -> List[Tuple[int, int]]:
    rng = random.Random(seed)
    ex = set(excluded or [])
    available = [(L, h) for L in range(n_layers) for h in range(n_heads)
                 if (L, h) not in ex]
    return rng.sample(available, k)


def model_path(label: str) -> str:
    return str(LABEL_TO_MODEL_PATH[label])


def print_all_sets() -> None:
    """For sanity-check during manifest building."""
    for label in ["pi1", "pi13", "pi1_nosuffix", "dsr_full"]:
        for variant in ["chat_suffix", "chat_plain"]:
            try:
                top = top_heads(label, 5, variant)
                bot = bot_heads(label, 5, variant)
                tm = top_mlps(label, 3, variant)
                print(f"  {label}_{variant}: top5={top}  bot5={bot}  top3_mlps={tm}")
            except FileNotFoundError as e:
                print(f"  {label}_{variant}: MISSING ({e})")


if __name__ == "__main__":
    print_all_sets()
