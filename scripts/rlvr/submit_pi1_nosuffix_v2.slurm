#!/bin/bash
#SBATCH --job-name=pi1-nosuf-v2
#SBATCH --account=nn12068k
#SBATCH --time=46:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=16G
#SBATCH --partition=accel
#SBATCH --output=logs/pi1_nosuffix_v2_%j.out
#SBATCH --error=logs/pi1_nosuffix_v2_%j.err

# Side experiment: pi1 1-shot RLVR with the trailing CoT/boxed instruction
# stripped. Same hyperparams as pi1_v2; 800 steps, save every 100.

set -e

echo "=========================================="
echo "RLVR GRPO Training — pi1 (suffix stripped)"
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
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export VLLM_USE_V1=1
if [ -d "$PROJECT_DIR/tiktoken_encodings" ]; then
    export TIKTOKEN_ENCODINGS_BASE=$PROJECT_DIR/tiktoken_encodings
fi

echo "Preparing pi1 (no-suffix) dataset..."
python scripts/rlvr/prepare_pi1_nosuffix_data.py --output-dir ./data --copies 128

TRAIN_FILE="$PROJECT_DIR/data/pi1_nosuffix_r128.parquet"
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

bash $PROJECT_DIR/scripts/rlvr/run_grpo_pi1_nosuffix_v2.sh "$@"

echo "Training complete: pi1_nosuffix"
