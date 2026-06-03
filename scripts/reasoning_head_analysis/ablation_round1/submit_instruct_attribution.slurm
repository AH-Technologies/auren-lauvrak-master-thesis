#!/bin/bash
#SBATCH --job-name=instruct-attr
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --qos=devel
#SBATCH --output=logs/instruct_attr_%j.log
#SBATCH --error=logs/instruct_attr_%j.err

# E.1 — Qwen2.5-Math-1.5B-Instruct entropy attribution, both prompt variants.
# Must complete before E (Instruct ablation/amp) conditions can be generated.

set -e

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

INSTRUCT="Qwen/Qwen2.5-Math-1.5B-Instruct"

for VARIANT in chat_suffix chat_plain; do
    OUT_DIR="$PROJECT_DIR/results/reasoning_head_analysis/identification_thesis/entropy/instruct_${VARIANT}"
    mkdir -p "$OUT_DIR"
    LABEL="instruct_${VARIANT}"

    if [ -f "$OUT_DIR/${LABEL}_entropy_attribution_v2.json" ]; then
        echo "[skip] $OUT_DIR already has output"
        continue
    fi

    echo "==========================================="
    echo "Instruct attribution: $VARIANT"
    echo "==========================================="

    python scripts/reasoning_head_analysis/entropy_attribution_v2.py \
        --base_model "Qwen/Qwen2.5-Math-1.5B" \
        --trained_model "$INSTRUCT" \
        --label "$LABEL" \
        --output_dir "$OUT_DIR" \
        --prompt_variant "$VARIANT" \
        --n_prompts 50 \
        --n_response_tokens 100 \
        --temperature 0.6 \
        --prompts_source math500
done

echo "Job $SLURM_JOB_ID DONE"
