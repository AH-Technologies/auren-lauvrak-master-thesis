#!/bin/bash
#SBATCH --job-name=s1-download-pool
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/s1-download-pool-%j.out
#SBATCH --error=logs/s1-download-pool-%j.err

# Download a HuggingFace dataset into data/<pool>/source.parquet.
# Idempotent — exits cleanly if the target already exists.
#
# Usage (defaults to the s1 paper's 59K candidate pool):
#   HF_NAME=simplescaling/data_ablation_full59K \
#   POOL=data_ablation_full59K \
#   sbatch scripts/sft/submit_download_pool.slurm
#
# Override either var to fetch a different dataset / write to a different
# pool dir. CPU-only; runs on the normal partition.

set -e

HF_NAME=${HF_NAME:-simplescaling/data_ablation_full59K}
POOL=${POOL:-data_ablation_full59K}

echo "=========================================="
echo "Pool download"
echo "=========================================="
echo "Job ID:  $SLURM_JOB_ID"
echo "Start:   $(date)"
echo "HF_NAME: $HF_NAME"
echo "POOL:    $POOL"
echo "=========================================="

mkdir -p logs "data/${POOL}"

module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0

PROJECT_DIR=/cluster/projects/nn12068k/alexaau/llm-training-experiments
cd $PROJECT_DIR

if [ -d "$PROJECT_DIR/venv" ]; then
    source $PROJECT_DIR/venv/bin/activate
fi
if [ -f "$PROJECT_DIR/.env" ]; then
    set -a; source "$PROJECT_DIR/.env"; set +a
fi

export HF_HOME=/cluster/projects/nn12068k/alexaau/.cache/huggingface
export HF_DATASETS_CACHE=$HF_HOME/datasets
mkdir -p $HF_DATASETS_CACHE
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=${PROJECT_DIR}/src:${PROJECT_DIR}:${PYTHONPATH}

python -m sft.pruning.download_pool --hf-name "$HF_NAME" --pool "$POOL"

echo ""
echo "End: $(date)"
echo "=== Done ==="
