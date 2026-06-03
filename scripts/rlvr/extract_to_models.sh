#!/bin/bash
# Extract verl-native FSDP checkpoints for one experiment into HF format
# under models/<experiment_name>/global_step_<N>/.
#
# No HF Hub upload. Output is local-only, ready to be consumed by the
# reasoning_head_analysis tools (they expect HF-format dirs).
#
# Required env:
#   EXPERIMENT_NAME    e.g. grpo_dsr_full_math500_v2
#
# Optional env:
#   MAX_STEP           cap to this step (default: all)
#   FORCE              if 1, re-extract even if target already exists
set -euo pipefail

: "${EXPERIMENT_NAME:?must set EXPERIMENT_NAME}"
MAX_STEP=${MAX_STEP:-}
FORCE=${FORCE:-0}

PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
SRC_BASE="${PROJECT_DIR}/checkpoints/rlvr-grokking/${EXPERIMENT_NAME}"
DST_BASE="${PROJECT_DIR}/models/${EXPERIMENT_NAME}"

if [ ! -d "$SRC_BASE" ]; then
    echo "ERROR: source dir not found: $SRC_BASE" >&2
    exit 1
fi

mkdir -p "$DST_BASE"

echo "============================================"
echo "Extracting checkpoints for: $EXPERIMENT_NAME"
echo "Source: $SRC_BASE"
echo "Target: $DST_BASE"
echo "Max step: ${MAX_STEP:-<no cap>}"
echo "Force:   $FORCE"
echo "============================================"

shopt -s nullglob
for step_dir in "$SRC_BASE"/global_step_*; do
    step_name=$(basename "$step_dir")
    step_num="${step_name#global_step_}"
    actor_dir="$step_dir/actor"
    target_dir="$DST_BASE/$step_name"

    if [ -n "$MAX_STEP" ] && [ "$step_num" -gt "$MAX_STEP" ]; then
        echo "  [SKIP] $step_name (above MAX_STEP=$MAX_STEP)"
        continue
    fi

    if [ ! -f "$actor_dir/fsdp_config.json" ]; then
        echo "  [SKIP] $step_name — no fsdp_config.json (training step in progress?)"
        continue
    fi

    if [ "$FORCE" != "1" ] && [ -f "$target_dir/config.json" ] && [ -f "$target_dir/model.safetensors" ]; then
        echo "  [DONE] $step_name — already extracted"
        continue
    fi

    echo "  [MERGE] $step_name -> $target_dir"
    mkdir -p "$target_dir"
    python -m verl.model_merger merge \
        --backend fsdp \
        --local_dir "$actor_dir" \
        --target_dir "$target_dir"
done

echo "============================================"
echo "Extraction complete for $EXPERIMENT_NAME"
echo "============================================"
