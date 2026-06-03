# rlvr

Core package for GRPO training experiments on math reasoning tasks.

## rewards/

Reward functions for verl's `RewardManager`. Both implement the `compute_score(data_source, solution_str, ground_truth, extra_info=None) -> float` interface.

- **`deepscaler_reward.py`** — Port of the [One-Shot-RLVR](https://github.com/ypwang61/One-Shot-RLVR) grading logic. Uses Dan Hendrycks' MATH normalization + SymPy symbolic comparison. This is the primary reward function.
- **`verl_reward.py`** — Simpler math reward with `\boxed{}` extraction, LaTeX normalization, and numeric comparison. Includes variants with format bonuses.
