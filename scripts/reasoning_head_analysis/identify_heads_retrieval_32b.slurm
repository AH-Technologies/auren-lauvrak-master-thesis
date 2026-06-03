#!/bin/bash
#SBATCH --job-name=retrieval-32b
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/retrieval_32b_%j.log
#SBATCH --error=logs/retrieval_32b_%j.err
#SBATCH --chdir=/cluster/projects/nn12068k/haaklau/llm-training-experiments

# Retrieval Head Detection on Qwen2.5-32B-Instruct.
#
# Memory budget on a single 95 GiB H100/GH200:
#   - Model weights (bf16): ~64 GiB
#   - KV cache @ ctx=4000, GQA(8 KV heads, 64 layers, d_head=128): ~0.5 GiB
#   - Attention outputs during decode: ~20 MB/step (n_layers=64, n_heads=40)
#   - Buffer for activations / fragmentation: ~30 GiB headroom
# Fits on 1 GPU with comfortable margin.
#
# Trial count: 10 needles x 4 ctx_lengths x 5 depths = 200 trials.
# Estimated wall time: ~2-4 hours for 32B (model loading + 200 prefill+decode).

set -e

MODEL=${MODEL:-"Qwen/Qwen2.5-32B-Instruct"}
ROUGE_THRESHOLD=${ROUGE_THRESHOLD:-0.5}
SEED=${SEED:-42}
OUTPUT_DIR=${OUTPUT_DIR:-"results/reasoning_head_analysis/identification/qwen2.5_32b_instruct/retrieval/seed${SEED}"}

echo "==========================================="
echo "Retrieval Head Detection (32B)"
echo "==========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Architecture: $(uname -m)"
echo "Model: $MODEL"
echo "Seed: $SEED"
echo "ROUGE threshold: $ROUGE_THRESHOLD"
echo "Output: $OUTPUT_DIR"
echo "==========================================="

module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0

PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd $PROJECT_DIR
source $PROJECT_DIR/venv/bin/activate

if [ -f "$PROJECT_DIR/.env" ]; then
    set -a
    source "$PROJECT_DIR/.env"
    set +a
fi

export HF_HOME=/cluster/projects/nn12068k/haaklau/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME/datasets
mkdir -p $HF_DATASETS_CACHE

export HF_TOKEN=${HF_TOKEN:-""}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH=$PROJECT_DIR/src:$PYTHONPATH
# Reduce fragmentation
export PYTORCH_ALLOC_CONF=expandable_segments:True

mkdir -p logs

echo ""
echo "Environment check:"
python -c "
import torch
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA: {torch.cuda.is_available()}')
print(f'  GPUs: {torch.cuda.device_count()}')
for i in range(torch.cuda.device_count()):
    print(f'    GPU {i}: {torch.cuda.get_device_name(i)}')
"
echo ""

nvidia-smi --query-gpu=memory.total,memory.free --format=csv,noheader

python -m reasoning_head_analysis.identify_heads_retrieval \
    --model "$MODEL" \
    --rouge_threshold "$ROUGE_THRESHOLD" \
    --seed "$SEED" \
    --output_dir "$OUTPUT_DIR"

echo "Done. Job ID: $SLURM_JOB_ID"
