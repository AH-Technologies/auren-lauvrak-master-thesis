#!/bin/bash
#SBATCH --job-name=corr-roll-32b
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --qos=devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=2
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=01:30:00
#SBATCH --output=logs/corr_roll_32b_%j.log
#SBATCH --error=logs/corr_roll_32b_%j.err

set -e
PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd "$PROJECT_DIR"
mkdir -p logs

module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
source "$PROJECT_DIR/venv/bin/activate"

export HF_HOME=/cluster/projects/nn12068k/haaklau/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PROJECT_DIR/src:$PYTHONPATH"
export VLLM_USE_V1=1
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_corr_roll
export TRITON_CACHE_DIR=/tmp/triton_corr_roll
export VLLM_CACHE_ROOT=/tmp/vllm_corr_roll
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"
unset ROCR_VISIBLE_DEVICES

OUT_DIR=results/reasoning_head_analysis/identification/qwen2.5_32b_instruct/eap_ig_correctness/rollouts_aime24
mkdir -p "$OUT_DIR"

python scripts/reasoning_head_analysis/generate_correctness_rollouts.py \
    --model Qwen/Qwen2.5-32B-Instruct \
    --out "$OUT_DIR/rollouts.jsonl" \
    --initial_samples 16 \
    --extra_samples 16 \
    --max_rounds 4 \
    --temperature 0.6 \
    --top_p 0.95 \
    --max_tokens 8192 \
    --max_model_len 12288 \
    --tensor_parallel_size 2 \
    --seed 42

echo "All done."
