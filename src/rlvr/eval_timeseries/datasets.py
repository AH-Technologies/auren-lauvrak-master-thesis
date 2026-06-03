"""Loaders for MATH500, AIME24, GPQA Diamond used by the time-series eval.

Each returns a list of dicts: {question, answer, answer_type ('boxed'|'mcq')}.
Loaded once per worker, since loaders are pure and cheap.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Callable

from datasets import load_dataset


def load_math500() -> list[dict]:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [
        {"question": row["problem"], "answer": row["answer"], "answer_type": "boxed"}
        for row in ds
    ]


def load_aime24() -> list[dict]:
    """AIME 2024 — 30 integer answers 000..999.

    Prefer Maxwell-Jia/AIME_2024 which is exactly the 30 problems; if that's
    not cached, fall back to AI-MO/aimo-validation-aime filtered by url.
    """
    try:
        ds = load_dataset("Maxwell-Jia/AIME_2024", split="train")
        return [
            {
                "question": row["Problem"],
                "answer": str(row["Answer"]),
                "answer_type": "boxed",
            }
            for row in ds
        ]
    except Exception:
        ds = load_dataset("AI-MO/aimo-validation-aime", split="train")
        out = []
        for row in ds:
            url = row.get("url", "")
            if "2024" in url:
                out.append(
                    {
                        "question": row["problem"],
                        "answer": str(row["answer"]),
                        "answer_type": "boxed",
                    }
                )
        return out


def load_gpqa_diamond() -> list[dict]:
    """GPQA Diamond (198 PhD-level MCQ). Shuffles choices once across all rows."""
    rng = random.Random(42)
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    out = []
    for row in ds:
        choices = [
            row["Correct Answer"],
            row["Incorrect Answer 1"],
            row["Incorrect Answer 2"],
            row["Incorrect Answer 3"],
        ]
        correct = choices[0]
        rng.shuffle(choices)
        letter = chr(65 + choices.index(correct))
        choice_text = "\n".join(f"({chr(65+i)}) {c}" for i, c in enumerate(choices))
        out.append(
            {
                "question": f"{row['Question']}\n\n{choice_text}",
                "answer": letter,
                "answer_type": "mcq",
            }
        )
    return out


LOADERS: dict[str, Callable[[], list[dict]]] = {
    "math500": load_math500,
    "aime24": load_aime24,
    "gpqa": load_gpqa_diamond,
}


def load(name: str) -> list[dict]:
    return LOADERS[name]()
