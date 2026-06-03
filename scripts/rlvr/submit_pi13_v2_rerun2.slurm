#!/bin/bash
#SBATCH --job-name=pi13-rerun2
#SBATCH --account=nn12068k
#SBATCH --time=46:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=16G
#SBATCH --partition=accel
#SBATCH --output=logs/pi13_rerun2_%j.out
#SBATCH --error=logs/pi13_rerun2_%j.err

# pi13 RERUN 2 — second attempt at a clean original-style pi13 ladder.
# The first rerun (grpo_pi13_math500_v2_rerun) collapsed completely — by step
# 672 reward had fallen to 0 with mean response length ~2200 tokens. We
# suspect the quick-win flags (CUDA graphs / higher gpu_memory_utilization)
# shifted the dynamics into a worse rambling basin.
#
# This run reverts the dynamics-affecting flags (enforce_eager=True,
# gpu_memory_utilization=0.7) while keeping the harmless logging quick-wins
# (val_before_train=False, test_freq=100, total_training_steps=800).

set -e

PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd $PROJECT_DIR
mkdir -p logs

echo "=========================================="
echo "RLVR GRPO Training — pi13 v2 RERUN2 (original dynamics)"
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
# Avoid HF Hub queries (model is fully cached locally)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export VLLM_USE_V1=1
if [ -d "$PROJECT_DIR/tiktoken_encodings" ]; then
    export TIKTOKEN_ENCODINGS_BASE=$PROJECT_DIR/tiktoken_encodings
fi

if [ ! -f "$PROJECT_DIR/data/pi13_r128.parquet" ]; then
    echo "Regenerating pi13 dataset..."
    python scripts/rlvr/prepare_pi13_data.py --output-dir ./data --copies 128
fi
if [ ! -f "$PROJECT_DIR/data/math500.parquet" ]; then
    echo "ERROR: data/math500.parquet not found"; exit 1
fi

bash $PROJECT_DIR/scripts/rlvr/run_grpo_pi13_math500_v2_rerun2.sh "$@"

echo "Training complete: pi13 v2 rerun2"
