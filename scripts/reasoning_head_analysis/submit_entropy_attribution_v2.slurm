#!/bin/bash
#SBATCH --job-name=ent-attr-v2
#SBATCH --account=nn12068k
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=24G
#SBATCH --partition=accel
#SBATCH --output=logs/ent_attr_v2_%x_%j.out
#SBATCH --error=logs/ent_attr_v2_%x_%j.err

set -e

: "${MODEL:?must set MODEL}"
: "${LABEL:?must set LABEL}"
OUT_DIR=${OUT_DIR:-results/reasoning_head_analysis/entropy_attribution/v2}

PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd $PROJECT_DIR
mkdir -p logs $OUT_DIR

module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
source $PROJECT_DIR/venv/bin/activate

if [ -f "$PROJECT_DIR/.env" ]; then set -a; source "$PROJECT_DIR/.env"; set +a; fi
export HF_HOME=${HF_HOME:-/cluster/projects/nn12068k/haaklau/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH=$PROJECT_DIR/src:$PYTHONPATH

EXTRA=""
[ -n "${PROMPT_VARIANT:-}"      ] && EXTRA="$EXTRA --prompt_variant $PROMPT_VARIANT"
[ -n "${N_PROMPTS:-}"           ] && EXTRA="$EXTRA --n_prompts $N_PROMPTS"
[ -n "${N_RESPONSE_TOKENS:-}"   ] && EXTRA="$EXTRA --n_response_tokens $N_RESPONSE_TOKENS"
[ -n "${PROMPTS_SOURCE:-}"      ] && EXTRA="$EXTRA --prompts_source $PROMPTS_SOURCE"

python scripts/reasoning_head_analysis/entropy_attribution_v2.py \
    --trained_model "$MODEL" \
    --label "$LABEL" \
    --output_dir "$OUT_DIR" \
    $EXTRA
