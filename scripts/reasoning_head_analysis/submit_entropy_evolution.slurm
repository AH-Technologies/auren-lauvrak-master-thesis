#!/bin/bash
#SBATCH --job-name=ent-evo
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=08:00:00
#SBATCH --output=logs/ent_evo_%x_%j.log
#SBATCH --error=logs/ent_evo_%x_%j.err

# Submit entropy-head attribution evolution for one training run.
#
# Usage:
#   sbatch --export=ALL,RUN_LABEL=pi1,MODEL_DIR=models/grpo_pi1_math500_lr_increased_multi_val,OUT_NAMESPACE=thesis \
#          --job-name=ent-pi1 \
#          scripts/reasoning_head_analysis/submit_entropy_evolution.slurm

set -e

: "${RUN_LABEL:?must set RUN_LABEL via --export}"
: "${MODEL_DIR:?must set MODEL_DIR via --export}"

PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd $PROJECT_DIR
mkdir -p logs

module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
source $PROJECT_DIR/venv/bin/activate

if [ -f "$PROJECT_DIR/.env" ]; then set -a; source "$PROJECT_DIR/.env"; set +a; fi
export HF_HOME=${HF_HOME:-/cluster/projects/nn12068k/haaklau/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH=$PROJECT_DIR/src:$PYTHONPATH

echo "==========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "RUN_LABEL:     $RUN_LABEL"
echo "MODEL_DIR:     $MODEL_DIR"
echo "VARIANTS:      ${VARIANTS:-chat_suffix chat_plain}"
echo "OUT_NAMESPACE: ${OUT_NAMESPACE:-<none>}"
echo "==========================================="

bash $PROJECT_DIR/scripts/reasoning_head_analysis/run_entropy_evolution.sh

echo "Job $SLURM_JOB_ID DONE"
