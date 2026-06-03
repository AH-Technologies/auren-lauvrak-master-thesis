#!/bin/bash
#SBATCH --job-name=dual-evo
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --output=logs/dual_evo_%x_%j.log
#SBATCH --error=logs/dual_evo_%x_%j.err

# Submit dual (EAP-IG + retrieval) head-evolution analysis for one training run.
#
# Usage examples:
#   # 1-shot pi1 (existing checkpoints)
#   sbatch --export=ALL,RUN_LABEL=pi1,MODEL_DIR=models/grpo_pi1_math500_lr_increased_multi_val \
#          scripts/reasoning_head_analysis/submit_dual_evolution.slurm
#
#   # 1-shot pi13
#   sbatch --export=ALL,RUN_LABEL=pi13,MODEL_DIR=models/grpo_pi13_math500_v2_lr_increased_multi_val \
#          scripts/reasoning_head_analysis/submit_dual_evolution.slurm
#
#   # New 128-prompt run (after training completes)
#   sbatch --export=ALL,RUN_LABEL=dsr_128,MODEL_DIR=models/grpo_dsr_128_math500_v2 \
#          scripts/reasoning_head_analysis/submit_dual_evolution.slurm
#
#   # New full-DSR run
#   sbatch --export=ALL,RUN_LABEL=dsr_full,MODEL_DIR=models/grpo_dsr_full_math500_v2 \
#          scripts/reasoning_head_analysis/submit_dual_evolution.slurm
#
#   # Subset of methods or steps:
#   sbatch --export=ALL,RUN_LABEL=pi1,MODEL_DIR=models/grpo_pi1_math500_lr_increased_multi_val,\
# METHODS="retrieval",STEPS="100 400 800" \
#          scripts/reasoning_head_analysis/submit_dual_evolution.slurm

set -e

: "${RUN_LABEL:?must set RUN_LABEL via --export=ALL,RUN_LABEL=...}"
: "${MODEL_DIR:?must set MODEL_DIR via --export=ALL,MODEL_DIR=...}"

PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd $PROJECT_DIR
mkdir -p logs

module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
source $PROJECT_DIR/venv/bin/activate

if [ -f "$PROJECT_DIR/.env" ]; then
    set -a; source "$PROJECT_DIR/.env"; set +a
fi

export HF_HOME=${HF_HOME:-/cluster/projects/nn12068k/haaklau/.cache/huggingface}
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME/datasets
mkdir -p $HF_DATASETS_CACHE

export HF_TOKEN=${HF_TOKEN:-""}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH=$PROJECT_DIR/src:$PYTHONPATH
export NCCL_DEBUG=WARN

if [ -d "$PROJECT_DIR/tiktoken_encodings" ]; then
    export TIKTOKEN_ENCODINGS_BASE=$PROJECT_DIR/tiktoken_encodings
fi

echo "==========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Architecture: $(uname -m)"
echo "RUN_LABEL: $RUN_LABEL"
echo "MODEL_DIR: $MODEL_DIR"
echo "METHODS:   ${METHODS:-eap_ig retrieval}"
echo "STEPS:     ${STEPS:-<auto-discover>}"
echo "==========================================="

python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')
for i in range(torch.cuda.device_count()):
    print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
"
echo ""

bash $PROJECT_DIR/scripts/reasoning_head_analysis/run_dual_evolution.sh

echo "Job ID: $SLURM_JOB_ID — DONE"
