#!/bin/bash
#SBATCH --job-name=extract-to-models
#SBATCH --account=nn12068k
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=0
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=16G
#SBATCH --partition=accel
#SBATCH --output=logs/extract_to_models_%x_%j.out
#SBATCH --error=logs/extract_to_models_%x_%j.err

# Local-only checkpoint extraction (FSDP → HF), no Hub upload.
# Usage:
#   sbatch --export=ALL,EXPERIMENT_NAME=grpo_dsr_full_math500_v2 \
#          --job-name=ext-dsr-full \
#          scripts/rlvr/submit_extract_to_models.slurm

set -e

: "${EXPERIMENT_NAME:?must set EXPERIMENT_NAME via --export}"

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Architecture: $(uname -m)"
echo "EXPERIMENT_NAME: $EXPERIMENT_NAME"

PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd $PROJECT_DIR
mkdir -p logs

module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
source $PROJECT_DIR/venv/bin/activate

bash $PROJECT_DIR/scripts/rlvr/extract_to_models.sh
