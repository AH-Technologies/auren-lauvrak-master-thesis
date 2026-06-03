"""Math grading via deepscaler_reward (training-time grader) plus an MCQ
grader for GPQA. Keeping the math path identical to training means accuracy
numbers stack against the val curves verl produced during GRPO."""
from __future__ import annotations

import re

from rlvr.rewards.deepscaler_reward import (
    extract_answer as _extract_math,
    grade_answer_mathd,
    grade_answer_sympy,
)


def extract_math(response: str) -> str | None:
    """deepscaler's extractor: pulls from \\boxed{...} in the response."""
    try:
        return _extract_math(response)
    except Exception:
        return None


def grade_math(extracted: str | None, gold: str) -> bool:
    if extracted is None:
        return False
    if grade_answer_mathd(extracted, gold):
        return True
    try:
        return grade_answer_sympy(extracted, gold)
    except Exception:
        return False


_BOXED_LETTER = re.compile(r"\\boxed\s*\{\s*\(?\s*([A-Da-d])\s*\)?\s*\}")
_ANSWER_PHRASE = re.compile(
    r"(?:final\s+answer|answer|correct\s+option|the\s+answer\s+is)"
    r"\s*(?:is|:)?\s*\(?\s*([A-Da-d])\s*\)?",
    re.IGNORECASE,
)


def extract_mcq(response: str) -> str | None:
    """Extract A/B/C/D from a GPQA response.

    Priority: \\boxed{X} → 'answer is X' phrase → last standalone letter near
    the tail of the response. Falls through to None if nothing usable.
    """
    if not response:
        return None
    m = _BOXED_LETTER.search(response)
    if m:
        return m.group(1).upper()

    # Search only the trailing region for the answer phrase — earlier matches
    # often appear in reasoning ("option A says ...") and aren't the verdict.
    tail = response[-1500:]
    m = _ANSWER_PHRASE.search(tail)
    if m:
        return m.group(1).upper()

    # Last \boxed{...} content if it's a bare letter
    last_box = response.rfind("\\boxed")
    if last_box >= 0:
        inner = response[last_box:].lstrip("\\boxed")
        inner = inner.strip().strip("{").strip("}").strip("()").strip()
        if len(inner) == 1 and inner.upper() in "ABCD":
            return inner.upper()

    # Fall back to last standalone letter near the tail
    m = re.search(r"\b([A-Da-d])\b[\s\.\)]*$", response.strip())
    if m:
        return m.group(1).upper()
    return None


def grade_mcq(extracted: str | None, gold: str) -> bool:
    return extracted is not None and extracted.upper() == gold.upper()


def extract_and_grade(
    response: str, gold: str, answer_type: str
) -> tuple[str | None, bool]:
    if answer_type == "mcq":
        e = extract_mcq(response)
        return e, grade_mcq(e, gold)
    e = extract_math(response)
    return e, grade_math(e, gold)
