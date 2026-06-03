#!/bin/bash
#SBATCH --job-name=full-ent-thesis
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --qos=devel
#SBATCH --output=logs/full_ent_thesis_%j.log
#SBATCH --error=logs/full_ent_thesis_%j.err

set -e
PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd $PROJECT_DIR
mkdir -p logs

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
export VLLM_USE_V1=1
unset ROCR_VISIBLE_DEVICES

python scripts/reasoning_head_analysis/run_full_entropy_thesis.py \
    --output_dir results/reasoning_head_analysis/full_entropy_thesis \
    --n_prompts 50 --max_tokens 3072 --temperature 0.6

echo "DONE"
