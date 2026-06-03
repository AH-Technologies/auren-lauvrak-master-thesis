#!/bin/bash
#SBATCH --job-name=full-ent
#SBATCH --account=nn12068k
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=24G
#SBATCH --partition=accel
#SBATCH --output=logs/full_ent_%x_%j.out
#SBATCH --error=logs/full_ent_%x_%j.err

# Full-vocab entropy measurement on a subset of MATH500.
# Usage:
#   sbatch --export=ALL,ATTR=results/.../pi1_step800_entropy_attribution.json,\
#                       MODEL=models/.../global_step_800,LABEL=pi1_step800,\
#                       PROMPT_VARIANT=chat_suffix \
#          --job-name=ent-pi1-suffix \
#          scripts/reasoning_head_analysis/submit_measure_full_entropy.slurm

set -e

: "${ATTR:?must set ATTR}"
: "${MODEL:?must set MODEL}"
: "${LABEL:?must set LABEL}"
OUT_DIR=${OUT_DIR:-results/reasoning_head_analysis/entropy_attribution/full_entropy}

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
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH=$PROJECT_DIR/src:$PYTHONPATH
export VLLM_USE_V1=1
unset ROCR_VISIBLE_DEVICES

EXTRA=""
[ -n "${PROMPT_VARIANT:-}" ] && EXTRA="$EXTRA --prompt_variant $PROMPT_VARIANT"
[ -n "${TEMPERATURE:-}"     ] && EXTRA="$EXTRA --temperature $TEMPERATURE"
[ -n "${N_PROBLEMS:-}"      ] && EXTRA="$EXTRA --n_problems $N_PROBLEMS"

python scripts/reasoning_head_analysis/measure_full_entropy.py \
    --attribution "$ATTR" \
    --model "$MODEL" \
    --label "$LABEL" \
    --output_dir "$OUT_DIR" \
    $EXTRA
