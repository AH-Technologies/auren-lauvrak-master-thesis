#!/bin/bash
#SBATCH --job-name=s1-eval-pool59k
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=800G
#SBATCH --output=logs/s1-eval-pool59k-%j.out
#SBATCH --error=logs/s1-eval-pool59k-%j.err

# Re-evaluate pool59k cells on the s1-paper benchmark suite (MATH500 +
# AIME 2024 + GPQA Diamond). Sister script to submit_pool59k_sweep.slurm —
# takes the same CELLS env var so a follow-up eval matches the training
# call site by string.
#
# Per-cell flow: snapshot_download from Hub → sft.eval → mv result → rm local.
# Idempotent: skip cells whose JSON already exists.
#
# Cost: ~25 min/cell × N cells on H200×4.
#
# Examples:
#   CELLS="air_eap" sbatch scripts/sft/submit_eval_pool59k.slurm
#   CELLS="air_eap:top,air_eap:bottom" sbatch scripts/sft/submit_eval_pool59k.slurm
#   CELLS="random,random:s2,random:s3" sbatch scripts/sft/submit_eval_pool59k.slurm
#
# CELLS / SELECT_MODE / DIRECTION semantics match submit_pool59k_sweep.slurm
# so the same env var works for both training and eval.

set -e

if [ -z "${CELLS:-}" ]; then
    echo "ERROR: CELLS env var must be set."
    exit 2
fi

SELECT_MODE=${SELECT_MODE:-s1div}
DIRECTION=${DIRECTION:-top}
HF_REPO=${HF_REPO:-alexauren/s1-pruning}
HF_PREFIX=${HF_PREFIX:-pool59k}

echo "=========================================="
echo "Pool59k cells: re-eval on s1-paper benchmark suite"
echo "=========================================="
echo "Job ID:      $SLURM_JOB_ID"
echo "Start:       $(date)"
echo "CELLS:       $CELLS"
echo "SELECT_MODE: $SELECT_MODE"
echo "DIRECTION:   $DIRECTION (default for cells without :direction suffix)"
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

export HF_HOME=/cluster/projects/nn12068k/alexaau/.cache/huggingface
export HF_DATASETS_CACHE=$HF_HOME/datasets
mkdir -p $HF_DATASETS_CACHE
export HF_HUB_ENABLE_HF_TRANSFER=1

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

export CUDA_HOME=/cluster/software/NRIS.old/neoverse_v2/software/NVHPC/25.3-CUDA-12.8.0/Linux_aarch64/25.3/cuda/12.8
MATH_LIBS=/cluster/software/NRIS.old/neoverse_v2/software/NVHPC/25.3-CUDA-12.8.0/Linux_aarch64/25.3/math_libs/12.8/lib64
export LIBRARY_PATH=${MATH_LIBS}:${LIBRARY_PATH}
export LD_LIBRARY_PATH=${MATH_LIBS}:${LD_LIBRARY_PATH}

export TIKTOKEN_CACHE_DIR=$PROJECT_DIR/tiktoken_encodings
export TIKTOKEN_ENCODINGS_BASE=$PROJECT_DIR/tiktoken_encodings
export TIKTOKEN_RS_CACHE_DIR=$PROJECT_DIR/tiktoken_encodings
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
unset ROCR_VISIBLE_DEVICES
export PYTHONPATH=${PROJECT_DIR}/src:${PROJECT_DIR}:${PYTHONPATH}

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

TMP_ROOT="checkpoints/_pool59k_eval_tmp"
OUTPUT_DIR="eval_results/s1bench"
mkdir -p "$TMP_ROOT" "$OUTPUT_DIR"
BENCHMARKS="math500 aime24 gpqa"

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

# Mirror submit_pool59k_sweep.slurm's cell-tag derivation so a CELLS string
# evaluates the same set of cells it would train.
IFS=',' read -ra _CELLS <<< "$CELLS"

for raw_cell in "${_CELLS[@]}"; do
    cell=$(echo "$raw_cell" | xargs)
    if [ -z "$cell" ]; then continue; fi

    STRATEGY=$(echo "$cell" | cut -d: -f1)
    SUFFIX=""
    if [[ "$cell" == *":"* ]]; then
        SUFFIX=$(echo "$cell" | cut -d: -f2)
    fi

    if [ "$STRATEGY" = "random" ]; then
        case "$SUFFIX" in
            ""|"s1") SEED_TAG="s1" ;;
            s*)      SEED_TAG="$SUFFIX" ;;
            *) echo "ERROR: random suffix must be 's<N>' (got '$SUFFIX')"; continue ;;
        esac
        TAG="pool59k_random_${SEED_TAG}"
        SUBFOLDER="${HF_PREFIX}/random/${SEED_TAG}"
    else
        CELL_DIRECTION="${SUFFIX:-$DIRECTION}"
        TAG="pool59k_${SELECT_MODE}_${STRATEGY}_${CELL_DIRECTION}"
        SUBFOLDER="${HF_PREFIX}/${SELECT_MODE}/${STRATEGY}/${CELL_DIRECTION}"
    fi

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
