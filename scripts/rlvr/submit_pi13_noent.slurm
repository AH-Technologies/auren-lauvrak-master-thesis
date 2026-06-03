#!/bin/bash
#SBATCH --job-name=pi13-noent
#SBATCH --account=nn12068k
#SBATCH --time=46:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=16G
#SBATCH --partition=accel
#SBATCH --output=logs/pi13_noent_%j.out
#SBATCH --error=logs/pi13_noent_%j.err

# Entropy-coef ablation: pi13 1-shot RLVR with entropy_coeff=0.0
# Everything else identical to grpo_pi13_math500_v2.
# Pair with submit_pi1_noent.slurm — tests whether the entropy explosion is
# specifically driven by the entropy bonus, in both 1-shot runs.

set -e

PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd $PROJECT_DIR
mkdir -p logs

echo "=========================================="
echo "RLVR GRPO Training — pi13 (entropy_coef=0)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "=========================================="

module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
source $PROJECT_DIR/venv/bin/activate

if [ -f "$PROJECT_DIR/.env" ]; then
    set -a; source "$PROJECT_DIR/.env"; set +a
fi

export HF_HOME=${HF_HOME:-/cluster/projects/nn12068k/haaklau/.cache/huggingface}
export HF_DATASETS_CACHE=$HF_HOME/datasets
mkdir -p $HF_DATASETS_CACHE

export HF_TOKEN=${HF_TOKEN:-""}
# Avoid HF Hub queries (model is fully cached locally; transformers' is_base_mistral check otherwise hits rate limits)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export VLLM_USE_V1=1
if [ -d "$PROJECT_DIR/tiktoken_encodings" ]; then
    export TIKTOKEN_ENCODINGS_BASE=$PROJECT_DIR/tiktoken_encodings
fi

# Make sure the pi13 dataset exists (same data as the original v2 run).
if [ ! -f "$PROJECT_DIR/data/pi13_r128.parquet" ]; then
    echo "Regenerating pi13 dataset..."
    python scripts/rlvr/prepare_pi13_data.py --output-dir ./data --copies 128
fi

if [ ! -f "$PROJECT_DIR/data/math500.parquet" ]; then
    echo "ERROR: data/math500.parquet not found"
    exit 1
fi

echo ""
bash $PROJECT_DIR/scripts/rlvr/run_grpo_pi13_math500_v2_noent.sh "$@"

echo "Training complete: pi13 (entropy_coef=0)"
