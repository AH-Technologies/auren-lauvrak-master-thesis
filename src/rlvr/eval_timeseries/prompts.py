"""Three prompt variants for the time-series eval.

  - `chat_suffix`: tokenizer chat_template applied to a user turn whose content
    ends with the pi1 CoT/boxed suffix. Matches the pi1 training prompt.
  - `chat_plain`: tokenizer chat_template applied to the bare question.
  - `bare`: hand-built `<|im_start|>user\\n{q}<|im_end|>\\n<|im_start|>assistant\\n`
    with no system prompt — s1-style. Forces the model to generate without
    Qwen's default system message.
"""
from __future__ import annotations

from typing import Callable

PI1_SUFFIX = " Let's think step by step and output the final answer within \\boxed{}."

VARIANTS = ("chat_suffix", "chat_plain", "bare")


def build_prompt(variant: str, question: str, tokenizer) -> str:
    if variant == "chat_suffix":
        content = question.rstrip() + PI1_SUFFIX
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
    if variant == "chat_plain":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
        )
    if variant == "bare":
        return (
            f"<|im_start|>user\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    raise ValueError(f"unknown variant: {variant}")
