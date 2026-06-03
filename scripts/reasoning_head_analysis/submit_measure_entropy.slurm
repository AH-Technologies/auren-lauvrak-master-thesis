#!/bin/bash
#SBATCH --job-name=measure-entropy
#SBATCH --account=nn12068k
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --partition=accel
#SBATCH --output=logs/measure_entropy_%x_%j.out
#SBATCH --error=logs/measure_entropy_%x_%j.err

# Run measure_ablation_entropy.py on a single checkpoint with 5 ablation conds.
# Usage:
#   sbatch --export=ALL,MODEL=...,LABEL=pi13_step700 \
#          --job-name=ent-pi13 \
#          scripts/reasoning_head_analysis/submit_measure_entropy.slurm

set -e

: "${MODEL:?must set MODEL}"
: "${LABEL:?must set LABEL}"
OUT_DIR=${OUT_DIR:-results/reasoning_head_analysis/entropy}

PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd $PROJECT_DIR
mkdir -p logs $OUT_DIR

module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
source $PROJECT_DIR/venv/bin/activate

if [ -f "$PROJECT_DIR/.env" ]; then
    set -a; source "$PROJECT_DIR/.env"; set +a
fi
export HF_HOME=${HF_HOME:-/cluster/projects/nn12068k/haaklau/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH=$PROJECT_DIR/src:$PYTHONPATH

echo "=== Job $SLURM_JOB_ID — measure entropy ==="
echo "MODEL: $MODEL"
echo "LABEL: $LABEL"
echo "OUT_DIR: $OUT_DIR"

python scripts/reasoning_head_analysis/measure_ablation_entropy.py \
    --model "$MODEL" \
    --label "$LABEL" \
    --output_dir "$OUT_DIR"
