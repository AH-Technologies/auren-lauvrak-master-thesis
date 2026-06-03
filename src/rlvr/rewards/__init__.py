"""Reward functions for RLVR grokking experiments.

`verl_reward.compute_score` is only used at training time (verl ingests it
as a file-path), so we make the package import tolerant of a missing
`verl` dep. That way `deepscaler_reward` and any other sibling modules
remain importable from eval/login-node contexts where verl isn't installed.
"""

try:
    from .verl_reward import compute_score
except Exception:  # noqa: BLE001 — verl absent at import time is non-fatal
    compute_score = None

__all__ = ["compute_score"]
