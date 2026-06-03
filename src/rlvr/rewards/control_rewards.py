"""Control reward functions to test the distribution-sharpening hypothesis.

Each function has the same signature as deepscaler_reward.compute_score and
returns a dict so that:
  - "score"  drives the GRPO training gradient (= the control reward)
  - "acc"    is tracked separately by verl for validation reporting
              (= the proper math500 correctness, so val-core/.../acc/mean@1
              is directly comparable to the real-reward runs)

Usage in run_grpo_*.sh:
    REWARD_FN_PATH=src/rlvr/rewards/control_rewards.py
    REWARD_FN_NAME=random_reward      # or format_reward / english_reward

  - random_reward    : Bernoulli(0.5) per rollout; no information.
  - format_reward    : 1.0 iff EXACTLY ONE parseable `\\boxed{...}` is present.
  - english_reward   : 1.0 iff the response contains no CJK/Cyrillic chars.
"""
import random
import re
import sys
from pathlib import Path
from typing import Optional

# verl loads custom reward modules by file path, not as a package, so a
# relative import wouldn't resolve. Add this directory to sys.path and import
# the sibling file directly.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
from deepscaler_reward import (  # noqa: E402
    extract_answer,
    grade_answer_mathd,
    grade_answer_sympy,
)


_NON_LATIN_PATTERN = re.compile(
    r"[぀-ゟ"   # Hiragana
    r"゠-ヿ"    # Katakana
    r"一-鿿"    # CJK unified ideographs
    r"㐀-䶿"    # CJK extension A
    r"가-힯"    # Hangul syllables
    r"Ѐ-ӿ"    # Cyrillic
    r"]"
)


def _math_acc(solution_str: str, ground_truth) -> float:
    """Proper MATH500-style correctness check (same logic as
    deepscaler_reward.compute_score). Returns 1.0 if correct, 0.0 otherwise."""
    if not ground_truth:
        return 0.0
    gt = str(ground_truth)
    if "\\boxed" in gt:
        gt = extract_answer(gt) or gt
    given = extract_answer(solution_str)
    if given is None:
        return 0.0
    is_correct = grade_answer_mathd(given, gt)
    if not is_correct:
        try:
            is_correct = grade_answer_sympy(given, gt)
        except Exception:
            is_correct = False
    return 1.0 if is_correct else 0.0


def random_reward(
    data_source: str,
    solution_str: str,
    ground_truth,
    extra_info: dict = None,
) -> dict:
    """Bernoulli(0.5) score, independent of solution content."""
    return {
        "score": 1.0 if random.random() < 0.5 else 0.0,
        "acc": _math_acc(solution_str, ground_truth),
    }


def format_reward(
    data_source: str,
    solution_str: str,
    ground_truth,
    extra_info: dict = None,
) -> dict:
    """Score = 1.0 iff EXACTLY ONE parseable `\\boxed{...}` is present (and
    no extra `\\boxed{` occurrences). Stricter than 'any boxed' — keeps the
    advantage signal alive even after the model learns to box at all,
    because the model still has to avoid over-boxing intermediate steps.
    Does NOT check correctness."""
    n_boxed = solution_str.count(r"\boxed{")
    if n_boxed != 1:
        score = 0.0
    else:
        score = 1.0 if extract_answer(solution_str) is not None else 0.0
    return {
        "score": score,
        "acc": _math_acc(solution_str, ground_truth),
    }


def english_reward(
    data_source: str,
    solution_str: str,
    ground_truth,
    extra_info: dict = None,
) -> dict:
    """Score = 1.0 iff the response contains no CJK or Cyrillic characters."""
    score = 0.0 if _NON_LATIN_PATTERN.search(solution_str) else 1.0
    return {
        "score": score,
        "acc": _math_acc(solution_str, ground_truth),
    }
