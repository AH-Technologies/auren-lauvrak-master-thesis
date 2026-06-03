#!/bin/bash
# Run reasoning-head evolution analysis (EAP-IG + retrieval) across all
# checkpoints of a single training run.
#
# Identification jobs are dispatched in parallel batches across all available
# GPUs (one checkpoint per GPU at a time — for 1.5B the model fits trivially,
# so pipeline-parallelism would not help; cross-checkpoint parallelism does).
#
# All per-checkpoint identification results are checked for existence and
# skipped if already produced (override with FORCE=1).
#
# Output layout (matches existing convention):
#   results/reasoning_head_analysis/identification/{method}/base_model/
#   results/reasoning_head_analysis/identification/{method}/{run_label}_step{N}/
#   results/reasoning_head_analysis/evolution/{method}/{run_label}/
#
# Required env:
#   RUN_LABEL    short label used in output paths (e.g. pi1, dsr_full, dsr_128, pi13)
#   MODEL_DIR    local directory holding global_step_<N>/ subdirs (HF-format)
#
# Optional env:
#   STEPS        space-separated list (default: auto-discovered from MODEL_DIR,
#                                       capped at MAX_STEP)
#   MAX_STEP     cap auto-discovered STEPS at this value           (default: 700,
#                                       to match pi13 which only ran to 700;
#                                       set to "" to disable the cap)
#   METHODS      space-separated subset of {eap_ig, retrieval}  (default: both)
#   BASE_MODEL   HF id or local path for the base model (default: Qwen/Qwen2.5-Math-1.5B)
#   N_GPUS       parallelism (default: SLURM_GPUS_ON_NODE or 1)
#   N_PAIRS      EAP-IG prompt pairs                              (default: 300)
#   IG_STEPS     EAP-IG integrated-gradient steps                 (default: 100)
#   EAP_DATASET  EAP-IG prompt-pair source: aime|gsm8k|math       (default: aime)
#   THRESHOLD    EAP-IG circuit edge-score threshold for plot     (default: 0.1)
#   ROUGE        retrieval ROUGE threshold                        (default: 0.5)
#   TOP_K        top-k heads for retrieval evolution plot         (default: 20)
#   FORCE        if 1, ignore existing identification outputs and re-run

set -euo pipefail

: "${RUN_LABEL:?must set RUN_LABEL (e.g. pi1, dsr_full, dsr_128, pi13)}"
: "${MODEL_DIR:?must set MODEL_DIR (local dir with global_step_<N>/ subdirs)}"

BASE_MODEL=${BASE_MODEL:-"Qwen/Qwen2.5-Math-1.5B"}
METHODS=${METHODS:-"eap_ig retrieval"}
N_GPUS=${N_GPUS:-${SLURM_GPUS_ON_NODE:-1}}
N_PAIRS=${N_PAIRS:-300}
IG_STEPS=${IG_STEPS:-100}
EAP_DATASET=${EAP_DATASET:-"aime"}
THRESHOLD=${THRESHOLD:-0.1}
ROUGE=${ROUGE:-0.5}
TOP_K=${TOP_K:-20}
FORCE=${FORCE:-0}

if [ ! -d "$MODEL_DIR" ]; then
    echo "ERROR: MODEL_DIR not found: $MODEL_DIR" >&2
    exit 1
fi

MAX_STEP=${MAX_STEP-700}  # default 700; explicit empty string disables cap
STEPS_AUTO_DISCOVERED=0
if [ -z "${STEPS:-}" ]; then
    STEPS_AUTO_DISCOVERED=1
    STEPS=$(ls -1 "$MODEL_DIR" 2>/dev/null \
        | grep -E '^global_step_[0-9]+$' \
        | sed 's/global_step_//' | sort -n | tr '\n' ' ')
fi

if [ -z "$STEPS" ]; then
    echo "ERROR: no global_step_<N> subdirs in $MODEL_DIR" >&2
    exit 1
fi

# Apply MAX_STEP cap only when STEPS were auto-discovered (explicit user lists
# are honored verbatim).
if [ $STEPS_AUTO_DISCOVERED -eq 1 ] && [ -n "$MAX_STEP" ]; then
    FILTERED=""
    for s in $STEPS; do
        if [ "$s" -le "$MAX_STEP" ]; then
            FILTERED="$FILTERED $s"
        fi
    done
    STEPS=$(echo "$FILTERED" | xargs)  # trim whitespace
fi

RESULTS_BASE="results/reasoning_head_analysis"
IDENT_SUB="identification${OUT_NAMESPACE:+_${OUT_NAMESPACE}}"
EVO_SUB="evolution${OUT_NAMESPACE:+_${OUT_NAMESPACE}}"
JOB_LOG_DIR="logs/dual_evo${OUT_NAMESPACE:+_${OUT_NAMESPACE}}/${RUN_LABEL}"
mkdir -p "$JOB_LOG_DIR"

echo "==========================================="
echo "Dual-method head-evolution analysis"
echo "==========================================="
echo "Run label:    $RUN_LABEL"
echo "Model dir:    $MODEL_DIR"
echo "Base model:   $BASE_MODEL"
echo "Methods:      $METHODS"
echo "Steps:        $STEPS"
echo "Parallel GPUs: $N_GPUS"
echo "EAP dataset:  $EAP_DATASET"
echo "Force:        $FORCE"
echo "Per-job logs: $JOB_LOG_DIR/"
echo "==========================================="

needs_eap_ig() {
    local out_dir="$1"
    [ "$FORCE" = "1" ] && return 0
    [ -f "$out_dir/head_importance.pt" ] && [ -f "$out_dir/circuit.json" ] && return 1
    return 0
}

needs_retrieval() {
    local out_dir="$1"
    [ "$FORCE" = "1" ] && return 0
    [ -f "$out_dir/head_importance.pt" ] && return 1
    return 0
}

# Run a single identification on a chosen GPU, redirecting output to a per-job log.
launch_eap_ig() {
    local gpu="$1" model_path="$2" out_dir="$3" tag="$4"
    mkdir -p "$out_dir"
    echo "  [gpu $gpu, $tag] EAP-IG  $model_path  ->  $out_dir"
    CUDA_VISIBLE_DEVICES="$gpu" python -m reasoning_head_analysis.identify_heads \
        --model "$model_path" \
        --n_pairs "$N_PAIRS" \
        --ig_steps "$IG_STEPS" \
        --dataset "$EAP_DATASET" \
        --output_dir "$out_dir" \
        > "$JOB_LOG_DIR/eap_ig_${tag}.log" 2>&1
}

launch_retrieval() {
    local gpu="$1" model_path="$2" out_dir="$3" tag="$4"
    mkdir -p "$out_dir"
    echo "  [gpu $gpu, $tag] retrieval  $model_path  ->  $out_dir"
    CUDA_VISIBLE_DEVICES="$gpu" python -m reasoning_head_analysis.identify_heads_retrieval \
        --model "$model_path" \
        --rouge_threshold "$ROUGE" \
        --output_dir "$out_dir" \
        > "$JOB_LOG_DIR/retrieval_${tag}.log" 2>&1
}

# Dispatch a job array (model_path, out_dir, tag triples) across N_GPUS in
# fixed-size batches. Within a batch all jobs run in parallel and we wait for
# every one before starting the next batch. Any failure aborts.
dispatch_in_batches() {
    local launcher="$1"
    shift
    local jobs=("$@")  # each entry: "model_path|out_dir|tag"
    local total=${#jobs[@]}
    local i=0
    while [ $i -lt $total ]; do
        local pids=()
        local batch_size=$(( total - i < N_GPUS ? total - i : N_GPUS ))
        for ((g=0; g<batch_size; g++)); do
            local entry="${jobs[$((i+g))]}"
            local mp="${entry%%|*}"
            local rest="${entry#*|}"
            local od="${rest%%|*}"
            local tag="${rest#*|}"
            "$launcher" "$g" "$mp" "$od" "$tag" &
            pids+=($!)
        done
        local fail=0
        for pid in "${pids[@]}"; do
            if ! wait "$pid"; then
                fail=1
            fi
        done
        if [ $fail -ne 0 ]; then
            echo "ERROR: at least one identification job failed (see $JOB_LOG_DIR/)" >&2
            exit 1
        fi
        i=$((i + batch_size))
    done
}

for METHOD in $METHODS; do
    case "$METHOD" in
        eap_ig|retrieval) ;;
        *) echo "ERROR: unknown method '$METHOD' (choose eap_ig or retrieval)" >&2; exit 1 ;;
    esac

    echo ""
    echo "==========================================="
    echo "METHOD: $METHOD"
    echo "==========================================="

    BASE_OUT="$RESULTS_BASE/$IDENT_SUB/$METHOD/base_model"
    if [ "$METHOD" = "eap_ig" ]; then
        needs_fn=needs_eap_ig
        launcher=launch_eap_ig
    else
        needs_fn=needs_retrieval
        launcher=launch_retrieval
    fi

    # Build job list (skipping any that are already done)
    jobs=()
    if "$needs_fn" "$BASE_OUT"; then
        jobs+=("${BASE_MODEL}|${BASE_OUT}|base")
    else
        echo "  [skip] base_model already has $METHOD outputs"
    fi
    for STEP in $STEPS; do
        CKPT_PATH="$MODEL_DIR/global_step_${STEP}"
        OUT_DIR="$RESULTS_BASE/$IDENT_SUB/$METHOD/${RUN_LABEL}_step${STEP}"
        if [ ! -f "$CKPT_PATH/config.json" ]; then
            echo "  [warn] missing config.json in $CKPT_PATH — skipping step $STEP"
            continue
        fi
        if "$needs_fn" "$OUT_DIR"; then
            jobs+=("${CKPT_PATH}|${OUT_DIR}|step${STEP}")
        else
            echo "  [skip] step $STEP already has $METHOD outputs"
        fi
    done

    if [ ${#jobs[@]} -gt 0 ]; then
        echo ""
        echo "Dispatching ${#jobs[@]} $METHOD job(s) across $N_GPUS GPU(s) in batches..."
        dispatch_in_batches "$launcher" "${jobs[@]}"
    else
        echo "  Nothing to do for $METHOD."
    fi

    # ---- Evolution plot ----
    EVO_DIR="$RESULTS_BASE/$EVO_SUB/$METHOD/$RUN_LABEL"
    mkdir -p "$EVO_DIR"
    echo ""
    echo "[$RUN_LABEL plot] $EVO_DIR"

    if [ "$METHOD" = "eap_ig" ]; then
        BASE_DISC="$BASE_OUT/circuit.json"
        DISC_FNAME="circuit.json"
        SEL_ARGS="--selection circuit --threshold $THRESHOLD"
    else
        BASE_DISC="$BASE_OUT/head_importance.pt"
        DISC_FNAME="head_importance.pt"
        SEL_ARGS="--selection top_k --top_k $TOP_K"
    fi

    # Enumerate checkpoints explicitly so we never pick up stale identification
    # dirs (e.g. anything moved into old_results/) that happen to share the run
    # label substring.
    CKPT_ARGS=""
    for STEP in $STEPS; do
        DISC_PATH="$RESULTS_BASE/$IDENT_SUB/$METHOD/${RUN_LABEL}_step${STEP}/$DISC_FNAME"
        if [ -f "$DISC_PATH" ]; then
            CKPT_ARGS="$CKPT_ARGS ${STEP}:${DISC_PATH}"
        else
            echo "  [warn] expected $DISC_PATH not found — omitting from plot"
        fi
    done

    if [ -z "$CKPT_ARGS" ]; then
        echo "  [error] no checkpoint outputs available for plotting; skipping"
        continue
    fi

    python -m reasoning_head_analysis.plot_head_evolution \
        --base "$BASE_DISC" \
        --checkpoints $CKPT_ARGS \
        $SEL_ARGS \
        --output_dir "$EVO_DIR"

    echo ""
    echo "Done [$METHOD]: $EVO_DIR"
    ls -1 "$EVO_DIR"
done

echo ""
echo "==========================================="
echo "ALL METHODS COMPLETE for $RUN_LABEL"
echo "==========================================="
