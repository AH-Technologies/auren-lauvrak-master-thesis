#!/bin/bash
#SBATCH --job-name=eval-timeseries
#SBATCH --account=nn12068k
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=8G
#SBATCH --partition=accel
#SBATCH --output=logs/eval_timeseries_%j.out
#SBATCH --error=logs/eval_timeseries_%j.err

# 2 models × 8 checkpoints × 3 datasets × 3 variants × (1 greedy + 8 sampled)
# generations. 4-GPU data-parallel — each worker runs vLLM on one GH200.
#
# Environment variables (override on submission):
#   N_SAMPLES   — pass@n samples per problem (default 8)
#   MAX_TOKENS  — generation cap (default 8192)
#   SMOKE       — set to e.g. 5 to cap samples/dataset for a smoke test

set -e
PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd $PROJECT_DIR
mkdir -p logs results/eval_timeseries

module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
source $PROJECT_DIR/venv/bin/activate

if [ -f "$PROJECT_DIR/.env" ]; then set -a; source "$PROJECT_DIR/.env"; set +a; fi
export HF_HOME=${HF_HOME:-/cluster/projects/nn12068k/haaklau/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH=${PROJECT_DIR}/src:${PROJECT_DIR}:${PYTHONPATH}
unset ROCR_VISIBLE_DEVICES

N_SAMPLES=${N_SAMPLES:-8}
MAX_TOKENS=${MAX_TOKENS:-8192}
MODELS=${MODELS:-"models/grpo_pi1_nosuffix_math500_v2 models/grpo_pi1_math500_lr_increased_multi_val"}

EXTRA=""
if [ -n "${SMOKE:-}" ]; then
    EXTRA="--max-samples-per-dataset $SMOKE"
    echo "SMOKE mode: capping each dataset at $SMOKE problems"
fi

python scripts/rlvr/run_eval_timeseries.py \
    --models $MODELS \
    --output-dir results/eval_timeseries \
    --n-gpus 4 \
    --n-samples $N_SAMPLES \
    --max-tokens $MAX_TOKENS \
    $EXTRA
