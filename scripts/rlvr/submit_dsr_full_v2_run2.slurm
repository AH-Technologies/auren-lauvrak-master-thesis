#!/bin/bash
#SBATCH --job-name=dsr-full-run2
#SBATCH --account=nn12068k
#SBATCH --time=46:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=16G
#SBATCH --partition=accel
#SBATCH --output=logs/dsr_full_v2_run2_%j.out
#SBATCH --error=logs/dsr_full_v2_run2_%j.err

# dsr-full v2 RUN2: fresh start with quick-win speedups (CUDA graphs, 0.85 vLLM
# memutil, no val_before_train, test_freq=50). New experiment_name so the
# original models/grpo_dsr_full_math500_v2/ (steps 100-500 from the failed
# original run) is preserved.

set -e

PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd $PROJECT_DIR
mkdir -p logs

echo "=========================================="
echo "RLVR GRPO Training — dsr-full v2 RUN2 (quick-win speedups)"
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

# Make sure the dsr datasets exist (regenerated deterministically; idempotent).
echo "Preparing DSR datasets..."
python scripts/rlvr/prepare_dsr_data.py --output-dir ./data --sample-size 128 --seed 42

if [ ! -f "$PROJECT_DIR/data/dsr_full.parquet" ]; then
    echo "ERROR: data/dsr_full.parquet not found"; exit 1
fi
if [ ! -f "$PROJECT_DIR/data/math500.parquet" ]; then
    echo "ERROR: data/math500.parquet not found"; exit 1
fi

bash $PROJECT_DIR/scripts/rlvr/run_grpo_dsr_full_v2_run2.sh "$@"

echo "Training complete: dsr-full v2 run2"
