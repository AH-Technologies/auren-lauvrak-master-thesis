#!/bin/bash
# Run entropy-head attribution evolution across all checkpoints of a single
# training run, for one or more prompt variants.
#
# Mirrors run_dual_evolution.sh in structure and output layout:
#   results/reasoning_head_analysis/{identification,evolution}{,_$OUT_NAMESPACE}/entropy/...
#
# Required env:
#   RUN_LABEL    short label used in output paths (e.g. pi1, dsr_full, pi13)
#   MODEL_DIR    local directory holding global_step_<N>/ subdirs (HF-format)
#
# Optional env:
#   STEPS                space-separated list (default: auto from MODEL_DIR)
#   MAX_STEP             cap auto-discovered STEPS at this value (default: ""/no cap)
#   VARIANTS             space-separated subset of {chat_suffix, chat_plain, bare}
#                        (default: "chat_suffix chat_plain")
#   BASE_MODEL           HF id / local path for base (default: Qwen/Qwen2.5-Math-1.5B)
#   N_GPUS               parallelism (default: SLURM_GPUS_ON_NODE or 1)
#   N_PROMPTS            number of MATH500 prompts to attribute over (default: 50)
#   N_RESPONSE_TOKENS    response tokens per prompt (default: 100)
#   TEMPERATURE          generation temperature (default: 0.6)
#   PROMPTS_SOURCE       math500|default20 (default: math500)
#   OUT_NAMESPACE        e.g. "thesis" -> identification_thesis/, evolution_thesis/
#   FORCE                if 1, ignore existing outputs and re-run

set -euo pipefail

: "${RUN_LABEL:?must set RUN_LABEL}"
: "${MODEL_DIR:?must set MODEL_DIR}"

BASE_MODEL=${BASE_MODEL:-"Qwen/Qwen2.5-Math-1.5B"}
VARIANTS=${VARIANTS:-"chat_suffix chat_plain"}
N_GPUS=${N_GPUS:-${SLURM_GPUS_ON_NODE:-1}}
N_PROMPTS=${N_PROMPTS:-50}
N_RESPONSE_TOKENS=${N_RESPONSE_TOKENS:-100}
TEMPERATURE=${TEMPERATURE:-0.6}
PROMPTS_SOURCE=${PROMPTS_SOURCE:-"math500"}
FORCE=${FORCE:-0}

if [ ! -d "$MODEL_DIR" ]; then
    echo "ERROR: MODEL_DIR not found: $MODEL_DIR" >&2
    exit 1
fi

MAX_STEP=${MAX_STEP-}
STEPS_AUTO=0
if [ -z "${STEPS:-}" ]; then
    STEPS_AUTO=1
    STEPS=$(ls -1 "$MODEL_DIR" 2>/dev/null \
        | grep -E '^global_step_[0-9]+$' \
        | sed 's/global_step_//' | sort -n | tr '\n' ' ')
fi
if [ $STEPS_AUTO -eq 1 ] && [ -n "$MAX_STEP" ]; then
    F=""
    for s in $STEPS; do [ "$s" -le "$MAX_STEP" ] && F="$F $s"; done
    STEPS=$(echo "$F" | xargs)
fi
[ -z "$STEPS" ] && { echo "ERROR: no checkpoints in $MODEL_DIR"; exit 1; }

RESULTS_BASE="results/reasoning_head_analysis"
IDENT_SUB="identification${OUT_NAMESPACE:+_${OUT_NAMESPACE}}"
EVO_SUB="evolution${OUT_NAMESPACE:+_${OUT_NAMESPACE}}"
JOB_LOG_DIR="logs/entropy_evo${OUT_NAMESPACE:+_${OUT_NAMESPACE}}/${RUN_LABEL}"
mkdir -p "$JOB_LOG_DIR"

echo "==========================================="
echo "Entropy-head attribution evolution"
echo "==========================================="
echo "Run label:    $RUN_LABEL"
echo "Model dir:    $MODEL_DIR"
echo "Base model:   $BASE_MODEL"
echo "Variants:     $VARIANTS"
echo "Steps:        $STEPS"
echo "N prompts:    $N_PROMPTS"
echo "N response:   $N_RESPONSE_TOKENS"
echo "Parallel GPUs: $N_GPUS"
echo "Output:       $RESULTS_BASE/$IDENT_SUB/entropy/"
echo "==========================================="

needs_entropy() {
    local out_dir="$1" label="$2"
    [ "$FORCE" = "1" ] && return 0
    [ -f "$out_dir/${label}_entropy_attribution_v2.json" ] && return 1
    return 0
}

launch_entropy() {
    local gpu="$1" model_path="$2" out_dir="$3" label="$4" variant="$5"
    mkdir -p "$out_dir"
    echo "  [gpu $gpu] $label  -> $out_dir"
    CUDA_VISIBLE_DEVICES="$gpu" python scripts/reasoning_head_analysis/entropy_attribution_v2.py \
        --base_model "$BASE_MODEL" \
        --trained_model "$model_path" \
        --label "$label" \
        --output_dir "$out_dir" \
        --prompt_variant "$variant" \
        --n_prompts "$N_PROMPTS" \
        --n_response_tokens "$N_RESPONSE_TOKENS" \
        --temperature "$TEMPERATURE" \
        --prompts_source "$PROMPTS_SOURCE" \
        > "$JOB_LOG_DIR/${label}.log" 2>&1
}

dispatch_in_batches() {
    local jobs=("$@")  # entries: "model_path|out_dir|label|variant"
    local total=${#jobs[@]} i=0
    while [ $i -lt $total ]; do
        local pids=()
        local bs=$(( total - i < N_GPUS ? total - i : N_GPUS ))
        for ((g=0; g<bs; g++)); do
            IFS='|' read -r mp od lb vr <<< "${jobs[$((i+g))]}"
            launch_entropy "$g" "$mp" "$od" "$lb" "$vr" &
            pids+=($!)
        done
        local fail=0
        for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
        [ $fail -ne 0 ] && { echo "ERROR: at least one job failed (see $JOB_LOG_DIR/)"; exit 1; }
        i=$((i + bs))
    done
}

# Build job list
jobs=()
for VARIANT in $VARIANTS; do
    for STEP in $STEPS; do
        CKPT_PATH="$MODEL_DIR/global_step_${STEP}"
        LABEL="${RUN_LABEL}_step${STEP}_${VARIANT}"
        OUT_DIR="$RESULTS_BASE/$IDENT_SUB/entropy/${LABEL}"
        if [ ! -f "$CKPT_PATH/config.json" ]; then
            echo "  [warn] missing config.json in $CKPT_PATH — skipping"
            continue
        fi
        if needs_entropy "$OUT_DIR" "$LABEL"; then
            jobs+=("${CKPT_PATH}|${OUT_DIR}|${LABEL}|${VARIANT}")
        else
            echo "  [skip] $LABEL already done"
        fi
    done
done

if [ ${#jobs[@]} -gt 0 ]; then
    echo ""
    echo "Dispatching ${#jobs[@]} entropy job(s) across $N_GPUS GPU(s)..."
    dispatch_in_batches "${jobs[@]}"
else
    echo "  Nothing to do."
fi

# ---- Per-variant evolution plot ----
for VARIANT in $VARIANTS; do
    EVO_DIR="$RESULTS_BASE/$EVO_SUB/entropy/${RUN_LABEL}/${VARIANT}"
    mkdir -p "$EVO_DIR"
    echo ""
    echo "[plot $RUN_LABEL $VARIANT] $EVO_DIR"

    CKPT_ARGS=""
    for STEP in $STEPS; do
        LABEL="${RUN_LABEL}_step${STEP}_${VARIANT}"
        JSON_PATH="$RESULTS_BASE/$IDENT_SUB/entropy/${LABEL}/${LABEL}_entropy_attribution_v2.json"
        if [ -f "$JSON_PATH" ]; then
            CKPT_ARGS="$CKPT_ARGS ${STEP}:${JSON_PATH}"
        else
            echo "  [warn] expected $JSON_PATH not found — omitting"
        fi
    done
    if [ -z "$CKPT_ARGS" ]; then
        echo "  [error] no checkpoints to plot"
        continue
    fi
    python scripts/reasoning_head_analysis/plot_entropy_evolution.py \
        --run_label "$RUN_LABEL" \
        --variant "$VARIANT" \
        --checkpoints $CKPT_ARGS \
        --output_dir "$EVO_DIR"
done

echo ""
echo "==========================================="
echo "ENTROPY EVOLUTION COMPLETE for $RUN_LABEL"
echo "==========================================="
