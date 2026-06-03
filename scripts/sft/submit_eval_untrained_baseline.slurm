#!/bin/bash
#SBATCH --job-name=s1-eval-untrained
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=400G
#SBATCH --output=logs/s1-eval-untrained-%j.out
#SBATCH --error=logs/s1-eval-untrained-%j.err

# Evaluate the *untrained* Qwen2.5-32B-Instruct on AMC + AIME 2025 — same
# eval pipeline as the screening cells, but no SFT applied. Produces a
# zero-SFT baseline horizontal line for the pruning_screen plot.
#
# Output: eval_results/baseline_untrained.json (auto-picked-up by the
# aggregator's `eval_results/baseline_*.json` glob).
#
# Usage:
#   sbatch scripts/sft/submit_eval_untrained_baseline.slurm

set -e

echo "=========================================="
echo "S1 pruning: untrained-baseline eval"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Start:  $(date)"
echo "=========================================="

mkdir -p logs eval_results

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

# --- HF cache (canonical, shared with training scripts) ---
export HF_HOME=/cluster/projects/nn12068k/alexaau/.cache/huggingface
export HF_DATASETS_CACHE=$HF_HOME/datasets
mkdir -p $HF_DATASETS_CACHE
export HF_HUB_ENABLE_HF_TRANSFER=1

# --- Slingshot / NCCL (single node but vLLM TP=4 still uses NCCL) ---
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

# --- Compile / kernel caches pinned to project volume (home has 30 GiB hard quota) ---
PROJECT_CACHE=$PROJECT_DIR/.cache
mkdir -p $PROJECT_CACHE/vllm $PROJECT_CACHE/torch_inductor $PROJECT_CACHE/triton
export XDG_CACHE_HOME=$PROJECT_CACHE
export VLLM_CACHE_ROOT=$PROJECT_CACHE/vllm
export TORCHINDUCTOR_CACHE_DIR=$PROJECT_CACHE/torch_inductor
export TRITON_CACHE_DIR=$PROJECT_CACHE/triton

if [ ! -f "data/val/amc_verl.parquet" ] || [ ! -f "data/val/aime_2025_verl.parquet" ]; then
    echo "ERROR: validation parquets missing under data/val/."
    exit 1
fi

EVAL_OUT="eval_results/baseline_untrained.json"
if [ -f "$EVAL_OUT" ]; then
    echo "Already evaluated; skipping."
    exit 0
fi

EVAL_TMP="eval_results/baseline_untrained_tmp"
mkdir -p "$EVAL_TMP"

python -m sft.eval \
    --model "Qwen/Qwen2.5-32B-Instruct" \
    --benchmarks amc aime25 \
    --tp 4 \
    --output-dir "$EVAL_TMP"

produced=$(ls ${EVAL_TMP}/eval_*.json 2>/dev/null | head -1)
if [ -n "$produced" ]; then
    mv "$produced" "$EVAL_OUT"
    rmdir "$EVAL_TMP" 2>/dev/null || true
    echo "Wrote $EVAL_OUT"
else
    echo "ERROR: eval did not produce output in ${EVAL_TMP}/"
    exit 1
fi

echo ""
echo "End: $(date)"
echo "=== Done ==="
