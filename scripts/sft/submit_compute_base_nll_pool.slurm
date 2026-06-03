#!/bin/bash
#SBATCH --job-name=s1-base-nll-pool
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --time=23:59:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=800G
#SBATCH --output=logs/s1-base-nll-pool-%j.out
#SBATCH --error=logs/s1-base-nll-pool-%j.err

# Per-example base-model NLL precompute, generalised to any pool.
# Drives the `base_loss`, `base_logprob_mean`, and `ifd` strategies on
# whichever pool the user points at.
#
# Two output parquets land in the pool's directory:
#   data/<pool>/base_nll.parquet                — conditional pass
#   data/<pool>/base_nll_response_only.parquet  — response-only pass
#
# `--mode both` runs both passes under one model load (load is the costly
# part) → ~2× tokenisation but only 1× model startup.
#
# Cost on Qwen2.5-32B-Instruct, TP=4, max_model_len=16384:
#   - s1K  (1000 rows, mode=both):  ~15 min
#   - 59K  (58986 rows, mode=both): ~15-20 hours estimated (linear scale)
#
# 24h walltime gives headroom for the 59K case. For pools that need more,
# run --mode conditional and --mode response_only as separate jobs.
#
# Env knobs (with defaults for the 59K case):
#   POOL=data_ablation_full59K  — pool name (data/<pool>/...)
#   MODE=both                   — conditional | response_only | both
#   MODEL=Qwen/Qwen2.5-32B-Instruct
#   TP=4
#   MAX_MODEL_LEN=16384
#
# Usage:
#   sbatch scripts/sft/submit_compute_base_nll_pool.slurm                 # 59K, both
#   POOL=s1k MODE=conditional sbatch ...                                  # legacy s1K
#   POOL=data_ablation_full59K MODE=conditional sbatch ...                # 59K cond only

set -e

POOL=${POOL:-data_ablation_full59K}
MODE=${MODE:-both}
MODEL=${MODEL:-Qwen/Qwen2.5-32B-Instruct}
TP=${TP:-4}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}

echo "=========================================="
echo "Base-NLL precompute (pool=$POOL, mode=$MODE)"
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

# --- HuggingFace cache ---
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

# Resolve pool paths via the python helper so we don't duplicate the layout.
SOURCE_PATH=$(python -c "from sft.pruning.pool import pool_paths; print(pool_paths('$POOL')['source'])")
COND_OUT=$(python   -c "from sft.pruning.pool import pool_paths; print(pool_paths('$POOL')['base_nll'])")
RESP_OUT=$(python   -c "from sft.pruning.pool import pool_paths; print(pool_paths('$POOL')['base_nll_response_only'])")
POOL_DIR=$(python   -c "from sft.pruning.pool import pool_dir; print(pool_dir('$POOL'))")
mkdir -p "$POOL_DIR"

if [ ! -f "$SOURCE_PATH" ]; then
    echo "ERROR: pool source $SOURCE_PATH missing. Run submit_download_pool.slurm first."
    exit 1
fi

# Idempotent: if all requested outputs already exist, exit cleanly.
NEED_COND=0; NEED_RESP=0
case "$MODE" in
    conditional)    [ ! -f "$COND_OUT" ] && NEED_COND=1 ;;
    response_only)  [ ! -f "$RESP_OUT" ] && NEED_RESP=1 ;;
    both)
        [ ! -f "$COND_OUT" ] && NEED_COND=1
        [ ! -f "$RESP_OUT" ] && NEED_RESP=1
        ;;
    *) echo "ERROR: unknown MODE=$MODE"; exit 1 ;;
esac
if [ "$NEED_COND" = "0" ] && [ "$NEED_RESP" = "0" ]; then
    echo "All requested outputs already exist for pool=$POOL mode=$MODE; nothing to do."
    [ -f "$COND_OUT" ] && echo "  conditional: $COND_OUT"
    [ -f "$RESP_OUT" ] && echo "  response_only: $RESP_OUT"
    exit 0
fi

echo "Running compute_base_nll: pool=$POOL mode=$MODE model=$MODEL tp=$TP"
echo "  source: $SOURCE_PATH"
echo "  cond  : $COND_OUT (need=$NEED_COND)"
echo "  resp  : $RESP_OUT (need=$NEED_RESP)"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo ""

python -m sft.pruning.compute_base_nll \
    --pool "$POOL" \
    --mode "$MODE" \
    --model "$MODEL" \
    --tp "$TP" \
    --max-model-len "$MAX_MODEL_LEN"

echo ""
echo "=========================================="
echo "Quick stats on produced parquet(s)"
echo "=========================================="
python - <<PY
import os, statistics
import pyarrow.parquet as pq
for tag, path in [("conditional", "$COND_OUT"), ("response_only", "$RESP_OUT")]:
    if not os.path.exists(path):
        continue
    t = pq.read_table(path).to_pydict()
    n = len(t["index"])
    def fmt(xs):
        xs = sorted(xs)
        return (f"min={xs[0]:.3f} p10={xs[n//10]:.3f} "
                f"median={statistics.median(xs):.3f} "
                f"p90={xs[9*n//10]:.3f} max={xs[-1]:.3f}")
    print(f"--- {tag}: {path} ({n} rows) ---")
    print(f"  response_tokens: {fmt(t['response_tokens'])}")
    print(f"  total_nll      : {fmt(t['total_nll'])}")
    print(f"  mean_nll       : {fmt(t['mean_nll'])}")
    zero = sum(1 for x in t["mean_nll"] if x == 0.0)
    print(f"  rows with mean_nll=0 (parse / empty): {zero}")
PY

echo ""
echo "End: $(date)"
echo "=== Done ==="
