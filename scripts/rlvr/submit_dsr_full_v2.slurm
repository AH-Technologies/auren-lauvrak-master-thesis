#!/bin/bash
#SBATCH --job-name=dsr-full-v2
#SBATCH --account=nn12068k
#SBATCH --time=46:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=16G
#SBATCH --partition=accel
#SBATCH --output=logs/dsr_full_v2_%j.out
#SBATCH --error=logs/dsr_full_v2_%j.err

# GRPO training on the full DSR-sub (~1209 prompts), matching pi1_v2 hyperparams.
# 800 steps with checkpoints every 100 — directly comparable to the existing
# pi1 / pi13 ladders.

set -e

echo "=========================================="
echo "RLVR GRPO Training — DSR full (multi-prompt)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "=========================================="

PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd $PROJECT_DIR
mkdir -p logs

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

# Always (re)generate datasets so we pick up any prep-script changes.
echo "Preparing DSR datasets..."
python scripts/rlvr/prepare_dsr_data.py --output-dir ./data --sample-size 128 --seed 42

TRAIN_FILE="$PROJECT_DIR/data/dsr_full.parquet"
if [ ! -f "$TRAIN_FILE" ]; then
    echo "ERROR: $TRAIN_FILE not found"
    exit 1
fi
if [ ! -f "$PROJECT_DIR/data/math500.parquet" ]; then
    echo "ERROR: data/math500.parquet not found"
    exit 1
fi

echo "TRAIN_FILE: $TRAIN_FILE"
echo "VAL_FILE:   $PROJECT_DIR/data/math500.parquet"
echo ""

bash $PROJECT_DIR/scripts/rlvr/run_grpo_dsr_full_v2.sh "$@"

echo "Training complete: dsr_full"
