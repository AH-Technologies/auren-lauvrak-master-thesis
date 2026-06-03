#!/bin/bash
#SBATCH --job-name=eap-base-thesis
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --qos=devel
#SBATCH --output=logs/eap_base_thesis_%j.log
#SBATCH --error=logs/eap_base_thesis_%j.err

# One-shot base-model EAP-IG identification, written into
# identification_thesis/eap_ig/base_model/.
# Must complete before per-model dual_evolution jobs launch in parallel
# (otherwise they would race on this output directory).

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

OUT_DIR="$PROJECT_DIR/results/reasoning_head_analysis/identification_thesis/eap_ig/base_model"
mkdir -p "$OUT_DIR"

echo "Job $SLURM_JOB_ID — base EAP-IG → $OUT_DIR"

python -m reasoning_head_analysis.identify_heads \
    --model Qwen/Qwen2.5-Math-1.5B \
    --n_pairs 300 \
    --ig_steps 100 \
    --dataset aime \
    --output_dir "$OUT_DIR"

echo "Job $SLURM_JOB_ID DONE"
