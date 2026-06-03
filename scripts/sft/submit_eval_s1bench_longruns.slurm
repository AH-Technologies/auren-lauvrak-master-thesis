#!/bin/bash
#SBATCH --job-name=s1-eval-longruns
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=800G
#SBATCH --output=logs/s1-eval-longruns-%j.out
#SBATCH --error=logs/s1-eval-longruns-%j.err

# Re-evaluate the *long-run* cells (15-epoch sweep + paper-faithful 1K×5ep)
# on the s1-paper benchmark suite: MATH500 + AIME 2024 + GPQA Diamond.
# Sister script to submit_eval_s1bench.slurm; kept separate because the
# short-run cells (333×3ep constant LR) and long-run cells (15ep cosine,
# 1k×5ep cosine) are different experiments — same Hub repo, different
# recipes — and we want their results plotted independently.
#
# Output JSONs land in eval_results/s1bench/ alongside the short-run ones,
# but with `sweep_*` / `full_1k_5ep` filenames so the aggregator can sort
# them into a separate plot.
#
# Per-cell flow: snapshot_download from Hub → sft.eval → mv result → rm local.
# Idempotent: skip cells whose JSON already exists.
#
# Cost: ~25 min/cell × 8 cells ≈ 3.5h on H200×4.
#
# Usage:
#   sbatch scripts/sft/submit_eval_s1bench_longruns.slurm

set -e

echo "=========================================="
echo "S1 long-run cells: re-eval on s1-paper benchmark suite"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Start:  $(date)"
echo "=========================================="

mkdir -p logs eval_results/s1bench

module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
module load aws-ofi-nccl/1.14.1-GCCcore-13.3.0-CUDA-12.6.0

PROJECT_DIR=/cluster/projects/nn12068k/alexaau/llm-training-experiments
cd $PROJECT_DIR

if [ -d "$PROJECT_DIR/venv" ]; then
    source $PROJECT_DIR/venv/bin/activate
fi
if [ -f "$PROJECT_DIR/.env" ]; then
    set -a; source "$PROJECT_DIR/.env"; set +a
fi

# --- HF cache (canonical, shared) ---
export HF_HOME=/cluster/projects/nn12068k/alexaau/.cache/huggingface
export HF_DATASETS_CACHE=$HF_HOME/datasets
mkdir -p $HF_DATASETS_CACHE
export HF_HUB_ENABLE_HF_TRANSFER=1

# --- Slingshot / NCCL ---
export NCCL_SOCKET_IFNAME=bond0
export GLOO_SOCKET_IFNAME=bond0
export FI_PROVIDER=cxi
export FI_CXI_DISABLE_HOST_REGISTER=1
export FI_CXI_DEFAULT_CQ_SIZE=131072
export FI_CXI_DEFAULT_TX_SIZE=16384
export FI_CXI_RX_MATCH_MODE=software
export FI_MR_CACHE_MONITOR=userfaultfd
export NCCL_CUMEM_HOST_ENABLE=0
export NCCL_CUMEM_ENABLE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_CROSS_NIC=1
export FI_CXI_RDZV_GET_MIN=0
export FI_CXI_RDZV_THRESHOLD=0
export FI_CXI_RDZV_EAGER_SIZE=0
export LD_LIBRARY_PATH=/opt/cray/libfabric/1.22.0/lib64:/usr/lib64:${LD_LIBRARY_PATH}
export CPATH=/opt/cray/libfabric/1.22.0/include:${CPATH}
export NCCL_DEBUG=WARN

# --- CUDA paths ---
export CUDA_HOME=/cluster/software/NRIS.old/neoverse_v2/software/NVHPC/25.3-CUDA-12.8.0/Linux_aarch64/25.3/cuda/12.8
MATH_LIBS=/cluster/software/NRIS.old/neoverse_v2/software/NVHPC/25.3-CUDA-12.8.0/Linux_aarch64/25.3/math_libs/12.8/lib64
export LIBRARY_PATH=${MATH_LIBS}:${LIBRARY_PATH}
export LD_LIBRARY_PATH=${MATH_LIBS}:${LD_LIBRARY_PATH}

# --- Other ---
export TIKTOKEN_CACHE_DIR=$PROJECT_DIR/tiktoken_encodings
export TIKTOKEN_ENCODINGS_BASE=$PROJECT_DIR/tiktoken_encodings
export TIKTOKEN_RS_CACHE_DIR=$PROJECT_DIR/tiktoken_encodings
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
unset ROCR_VISIBLE_DEVICES
export PYTHONPATH=${PROJECT_DIR}/src:${PROJECT_DIR}:${PYTHONPATH}

# --- Compile / kernel caches pinned to project volume ---
PROJECT_CACHE=$PROJECT_DIR/.cache
mkdir -p $PROJECT_CACHE/vllm $PROJECT_CACHE/torch_inductor $PROJECT_CACHE/triton
export XDG_CACHE_HOME=$PROJECT_CACHE
export VLLM_CACHE_ROOT=$PROJECT_CACHE/vllm
export TORCHINDUCTOR_CACHE_DIR=$PROJECT_CACHE/torch_inductor
export TRITON_CACHE_DIR=$PROJECT_CACHE/triton

if [ ! -f "data/val/math500_verl.parquet" ]; then
    echo "ERROR: data/val/math500_verl.parquet missing."
    exit 1
fi

HF_REPO="alexauren/s1-pruning"
TMP_ROOT="checkpoints/_s1bench_longruns_tmp"
OUTPUT_DIR="eval_results/s1bench"
mkdir -p "$TMP_ROOT" "$OUTPUT_DIR"
BENCHMARKS="math500 aime24 gpqa"

# (tag, hub_subfolder) for the 8 long-run cells.
LONGRUN_CELLS=(
    # 15-epoch sweep (cosine LR, wd 1e-4) — 333 × 15ep = 312 steps
    "sweep_random_n333                  sweep_15ep/random/n333"
    "sweep_random_b_n333                sweep_15ep/random/b_n333"
    "sweep_random_c_n334                sweep_15ep/random/c_n334"
    "sweep_air_eap_top                  sweep_15ep/air_eap/top"
    "sweep_air_eap_bottom               sweep_15ep/air_eap/bottom"
    "sweep_ifd_top                      sweep_15ep/ifd/top"
    "sweep_ifd_bottom                   sweep_15ep/ifd/bottom"
    "sweep_base_logprob_mean_top        sweep_15ep/base_logprob_mean/top"
    "sweep_base_logprob_mean_bottom     sweep_15ep/base_logprob_mean/bottom"
    "sweep_response_length_top          sweep_15ep/response_length/top"
    "sweep_response_length_bottom       sweep_15ep/response_length/bottom"
    "sweep_skill_count_top              sweep_15ep/skill_count/top"
    "sweep_skill_count_bottom           sweep_15ep/skill_count/bottom"
    # Middles of already-promoted strategies (added to round out the
    # short-run coverage matrix at the paper recipe)
    "sweep_air_eap_middle               sweep_15ep/air_eap/middle"
    "sweep_base_logprob_mean_middle     sweep_15ep/base_logprob_mean/middle"
    "sweep_ifd_middle                   sweep_15ep/ifd/middle"
    "sweep_response_length_middle       sweep_15ep/response_length/middle"
    "sweep_skill_count_middle           sweep_15ep/skill_count/middle"
    # Strategies that didn't make the original promotion sweep
    "sweep_air_retrieval_top            sweep_15ep/air_retrieval/top"
    "sweep_air_retrieval_middle         sweep_15ep/air_retrieval/middle"
    "sweep_air_retrieval_bottom         sweep_15ep/air_retrieval/bottom"
    "sweep_base_loss_top                sweep_15ep/base_loss/top"
    "sweep_base_loss_middle             sweep_15ep/base_loss/middle"
    "sweep_base_loss_bottom             sweep_15ep/base_loss/bottom"
    "sweep_skill_coverage_top           sweep_15ep/skill_coverage/top"
    "sweep_skill_coverage_middle        sweep_15ep/skill_coverage/middle"
    "sweep_skill_coverage_bottom        sweep_15ep/skill_coverage/bottom"
    # Second EAP-IG variant (correctness-conditioned attribution)
    "sweep_air_eap_correctness_top      sweep_15ep/air_eap_correctness/top"
    "sweep_air_eap_correctness_middle   sweep_15ep/air_eap_correctness/middle"
    "sweep_air_eap_correctness_bottom   sweep_15ep/air_eap_correctness/bottom"
    # Paper-faithful full s1K (1000 × 5ep, cosine, wd 1e-4)
    "full_1k_5ep                        full_runs/full_1k_5ep"
)

run_eval() {
    local TAG="$1"
    local LOCAL_PATH="$2"
    local EVAL_OUT="$3"
    local EVAL_TMP="${OUTPUT_DIR}/${TAG}_tmp"
    mkdir -p "$EVAL_TMP"
    echo "[eval] $TAG ($(date +%T))  benchmarks=$BENCHMARKS"
    python -m sft.eval \
        --model "$LOCAL_PATH" \
        --benchmarks $BENCHMARKS \
        --tp 4 \
        --max-tokens 32768 \
        --output-dir "$EVAL_TMP"
    local produced
    produced=$(ls ${EVAL_TMP}/eval_*.json 2>/dev/null | head -1)
    if [ -n "$produced" ]; then
        mv "$produced" "$EVAL_OUT"
        rmdir "$EVAL_TMP" 2>/dev/null || true
    else
        echo "ERROR: eval did not produce output in ${EVAL_TMP}/"
        return 1
    fi
}

for entry in "${LONGRUN_CELLS[@]}"; do
    read -r TAG SUBFOLDER <<< "$entry"
    EVAL_OUT="${OUTPUT_DIR}/${TAG}.json"
    LOCAL_PATH="${TMP_ROOT}/${TAG}"

    echo ""
    echo "=========================================="
    echo "Cell: $TAG  ←  $HF_REPO/$SUBFOLDER"
    echo "=========================================="

    if [ -f "$EVAL_OUT" ]; then
        echo "Already evaluated; skipping."
        continue
    fi

    if ! (
        set -e

        echo "[download] -> $LOCAL_PATH ($(date +%T))"
        rm -rf "$LOCAL_PATH" "${LOCAL_PATH}_root"
        python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='${HF_REPO}',
    allow_patterns=['${SUBFOLDER}/*'],
    local_dir='${LOCAL_PATH}_root',
)
"
        if [ -d "${LOCAL_PATH}_root/${SUBFOLDER}" ]; then
            rm -rf "$LOCAL_PATH"
            mv "${LOCAL_PATH}_root/${SUBFOLDER}" "$LOCAL_PATH"
            rm -rf "${LOCAL_PATH}_root"
        else
            echo "ERROR: expected ${LOCAL_PATH}_root/${SUBFOLDER} after snapshot_download"
            ls -la "${LOCAL_PATH}_root" || true
            exit 1
        fi

        run_eval "$TAG" "$LOCAL_PATH" "$EVAL_OUT"

        echo "[cleanup] $LOCAL_PATH"
        rm -rf "$LOCAL_PATH"
    ); then
        echo "Cell $TAG FAILED — continuing"
        rm -rf "$LOCAL_PATH" "${LOCAL_PATH}_root" 2>/dev/null || true
    fi
done

rm -rf "$TMP_ROOT" 2>/dev/null || true

echo ""
echo "End: $(date)"
echo "=== Done ==="
