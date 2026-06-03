#!/bin/bash
#SBATCH --job-name=dsr-ctrl
#SBATCH --account=nn12068k
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=16G
#SBATCH --partition=accel
#SBATCH --output=logs/dsr_ctrl_%j.out
#SBATCH --error=logs/dsr_ctrl_%j.err

# GRPO control-reward training on a DSR-sub pick.
# Usage:
#   PICK=dsr435_p25_pred67.1 REWARD=random sbatch scripts/rlvr/submit_dsr_control.slurm

set -e

PICK=${PICK:?must set PICK env var}
REWARD=${REWARD:?must set REWARD env var (random|format|english)}

echo "=========================================="
echo "DSR control-reward training"
echo "  Job ID: $SLURM_JOB_ID"
echo "  Pick:   $PICK"
echo "  Reward: $REWARD"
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
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export VLLM_USE_V1=1
if [ -d "$PROJECT_DIR/tiktoken_encodings" ]; then
    export TIKTOKEN_ENCODINGS_BASE=$PROJECT_DIR/tiktoken_encodings
fi

TRAIN_FILE="$PROJECT_DIR/data/dsr_consensus_picks/${PICK}_r128.parquet"
if [ ! -f "$TRAIN_FILE" ]; then
    echo "ERROR: $TRAIN_FILE not found"; ls $PROJECT_DIR/data/dsr_consensus_picks/; exit 1
fi
if [ ! -f "$PROJECT_DIR/data/math500.parquet" ]; then
    echo "ERROR: data/math500.parquet not found"; exit 1
fi

PICK=$PICK REWARD=$REWARD bash $PROJECT_DIR/scripts/rlvr/run_grpo_dsr_control.sh "$@"
echo "Training complete: $PICK / $REWARD"
