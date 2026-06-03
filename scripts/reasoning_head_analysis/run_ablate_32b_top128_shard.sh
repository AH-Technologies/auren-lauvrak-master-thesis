#!/bin/bash
# Top-128 (≈5% of 2560 heads) ablation comparison: eap_ig_correctness vs retrieval.
# Reuses existing head_importance.pt files; same per-shard runner pattern.
set -e

PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd "$PROJECT_DIR"

: "${SHARD_IDX:?must set SHARD_IDX}"
: "${N_SHARDS:?must set N_SHARDS}"

export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_top128_shard${SHARD_IDX}"
export TRITON_CACHE_DIR="/tmp/triton_top128_shard${SHARD_IDX}"
export VLLM_CACHE_ROOT="/tmp/vllm_top128_shard${SHARD_IDX}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"

MODEL="Qwen/Qwen2.5-32B-Instruct"
IDENT=results/reasoning_head_analysis/identification/qwen2.5_32b_instruct
OUT=results/reasoning_head_analysis/ablation/systematic_32b_top128

COMMON=(
  --model "$MODEL"
  --benchmarks "math500|aime24|gpqa"
  --math500_n 100
  --aime24_n 30
  --gpqa_n 100
  --scales 0.0
  --max_incr 128
  --incr_step 16
  --random_ks "32|64|96|128"
  --exclude_layer0_random
  --n_random 3
  --n_samples 4
  --temperature 0.6
  --top_p 0.95
  --max_new_tokens 8192
  --max_model_len 12288
  --gpu_memory_utilization 0.92
  --tensor_parallel_size 2
  --shard_idx "$SHARD_IDX"
  --n_shards "$N_SHARDS"
  --seed 42
  --n_layers 64
  --n_heads 40
)

echo "[shard $SHARD_IDX/$N_SHARDS] host=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L || true

run_method () {
    local name=$1 imp=$2
    echo "=========================================="
    echo "[shard $SHARD_IDX] method=$name (top-128 sweep)"
    echo "=========================================="
    python -m reasoning_head_analysis.ablate_systematic \
        --importance_path "$imp" \
        --output_dir "$OUT/$name" \
        --do_incremental \
        "${COMMON[@]}"
}

run_method eap_ig_correctness "$IDENT/eap_ig_correctness_no_l0/run_seed42/head_importance.pt"
run_method retrieval          "$IDENT/retrieval/seed42/head_importance.pt"

# Random control with the same k values (gives a fair-baseline curve at K=32..128)
echo "=========================================="
echo "[shard $SHARD_IDX] method=random_control (top-128 sweep)"
echo "=========================================="
python -m reasoning_head_analysis.ablate_systematic \
    --output_dir "$OUT/random_control" \
    --do_random \
    "${COMMON[@]}"

echo "[shard $SHARD_IDX] DONE"
