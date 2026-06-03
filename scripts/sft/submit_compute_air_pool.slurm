#!/bin/bash
#SBATCH --job-name=s1-air-pool
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --time=23:59:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=800G
#SBATCH --output=logs/s1-air-pool-%j.out
#SBATCH --error=logs/s1-air-pool-%j.err

# AIR-Samp scoring on any pool. Mirrors submit_compute_base_nll_pool.slurm
# but for the AIR signal: one masked forward per row with the top-δ heads
# zeroed, then the per-row Δℓ ratio against the unmasked base NLL.
#
# Hard dependency: pool's conditional base_nll.parquet must already exist
# (it's the AIR denominator). Submit with --dependency=afterok:<base_nll_job>
# to chain robustly via SLURM, e.g.:
#
#   sbatch --dependency=afterok:658043 \
#       SOURCE=eap_ig POOL=data_ablation_full59K \
#       scripts/sft/submit_compute_air_pool.slurm
#
# Cost on Qwen2.5-32B-Instruct, TP=4, max_model_len=16384, δ=0.05:
#   - s1K  (1000 rows):  ~10-15 min
#   - 59K  (58986 rows): ~10-15 hours estimated
#
# Env knobs:
#   POOL=data_ablation_full59K  — pool name (data/<pool>/...)
#   SOURCE=eap_ig               — eap_ig | retrieval (head-importance file)
#   MASK_FRACTION=0.05          — δ, paper default
#   MODEL=Qwen/Qwen2.5-32B-Instruct
#   TP=4
#   MAX_MODEL_LEN=16384

set -e

POOL=${POOL:-data_ablation_full59K}
SOURCE=${SOURCE:-eap_ig}
MASK_FRACTION=${MASK_FRACTION:-0.05}
MODEL=${MODEL:-Qwen/Qwen2.5-32B-Instruct}
TP=${TP:-4}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}

echo "=========================================="
echo "AIR scoring (pool=$POOL, source=$SOURCE, δ=$MASK_FRACTION)"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Start:  $(date)"
echo "=========================================="

mkdir -p logs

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

# --- HF cache ---
export HF_HOME=/cluster/projects/nn12068k/alexaau/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME/datasets
mkdir -p $HF_DATASETS_CACHE

# --- Slingshot / NCCL / libfabric ---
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

# Compile / kernel caches pinned to project volume
PROJECT_CACHE=$PROJECT_DIR/.cache
mkdir -p $PROJECT_CACHE/vllm $PROJECT_CACHE/torch_inductor $PROJECT_CACHE/triton
export XDG_CACHE_HOME=$PROJECT_CACHE
export VLLM_CACHE_ROOT=$PROJECT_CACHE/vllm
export TORCHINDUCTOR_CACHE_DIR=$PROJECT_CACHE/torch_inductor
export TRITON_CACHE_DIR=$PROJECT_CACHE/triton

# Resolve pool paths via the python helper.
SOURCE_PATH=$(python -c "from sft.pruning.pool import pool_paths; print(pool_paths('$POOL')['source'])")
BASE_NLL=$(python   -c "from sft.pruning.pool import pool_paths; print(pool_paths('$POOL')['base_nll'])")
OUT_PATH=$(python   -c "from sft.pruning.pool import air_cache_path; print(air_cache_path('$POOL', '$SOURCE', $MASK_FRACTION))")

if [ ! -f "$SOURCE_PATH" ]; then
    echo "ERROR: pool source $SOURCE_PATH missing."
    exit 1
fi
if [ ! -f "$BASE_NLL" ]; then
    echo "ERROR: AIR denominator $BASE_NLL missing — run base_nll precompute first."
    echo "  e.g. POOL=$POOL MODE=conditional sbatch scripts/sft/submit_compute_base_nll_pool.slurm"
    exit 1
fi
if [ -f "$OUT_PATH" ]; then
    echo "AIR scores already exist at $OUT_PATH; nothing to do."
    exit 0
fi

echo "Pool source: $SOURCE_PATH"
echo "Base NLL   : $BASE_NLL"
echo "Output     : $OUT_PATH"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo ""

python -m sft.pruning.compute_air_scores \
    --pool "$POOL" \
    --source "$SOURCE" \
    --mask-fraction "$MASK_FRACTION" \
    --model "$MODEL" \
    --tp "$TP" \
    --max-model-len "$MAX_MODEL_LEN"

echo ""
echo "=========================================="
echo "Quick stats on produced parquet"
echo "=========================================="
python - <<PY
import statistics
import pyarrow.parquet as pq
t = pq.read_table("$OUT_PATH").to_pydict()
n = len(t["index"])
def fmt(xs):
    xs = sorted(xs)
    return (f"min={xs[0]:.4g} p10={xs[n//10]:.4g} "
            f"median={statistics.median(xs):.4g} "
            f"p90={xs[9*n//10]:.4g} max={xs[-1]:.4g}")
print(f"rows: {n}")
print(f"total_nll_ref : {fmt(t['total_nll_ref'])}")
print(f"total_nll_base: {fmt(t['total_nll_base'])}")
print(f"delta_nll     : {fmt(t['delta_nll'])}")
print(f"s_samp        : {fmt(t['s_samp'])}")
PY

echo ""
echo "End: $(date)"
echo "=== Done ==="
