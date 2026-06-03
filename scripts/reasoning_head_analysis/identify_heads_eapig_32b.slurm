#!/bin/bash
#SBATCH --job-name=eapig-32b
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/eapig_32b_%j.log
#SBATCH --error=logs/eapig_32b_%j.err
#SBATCH --chdir=/cluster/projects/nn12068k/haaklau/llm-training-experiments

set -e
module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0

cd /cluster/projects/nn12068k/haaklau/llm-training-experiments
source venv/bin/activate
[ -f .env ] && { set -a; source .env; set +a; }

export HF_HOME=/cluster/projects/nn12068k/haaklau/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH=src:$PYTHONPATH
# Reduce fragmentation (new env name superseding PYTORCH_CUDA_ALLOC_CONF)
export PYTORCH_ALLOC_CONF=expandable_segments:True

MODEL="Qwen/Qwen2.5-32B-Instruct"
DATASET="aime"
SEED=42
N_PAIRS=50
IG_STEPS=50
# Cap prompt length: backward-pass attention scores are O(pos^2 * n_heads * n_layers)
# on cuda:0, which already holds embed + EAP activation_difference. AIME problems
# vary widely; one long pair can OOM cuda:0 on 32B / 4xGH200.
MAX_SEQ_LEN=1024
# Non-uniform pipeline split: cuda:0 gets fewer layers because it also holds
# the embed table (~1.5 GiB) and the EAP activation_difference buffer (~3 GiB).
# cuda:n-1 gets slightly fewer for unembed (~1.5 GiB).
PIPELINE_SPLIT="12,18,18,16"
OUTPUT_DIR="results/reasoning_head_analysis/identification/qwen2.5_32b_instruct/eap_ig/aime_seed${SEED}"

echo "============================================="
echo "  EAP-IG on Qwen2.5-32B-Instruct"
echo "  Model:    $MODEL"
echo "  Dataset:  $DATASET, seed=$SEED"
echo "  Pairs:    $N_PAIRS, IG steps: $IG_STEPS"
echo "  MaxSeq:   $MAX_SEQ_LEN"
echo "  Split:    $PIPELINE_SPLIT"
echo "  Output:   $OUTPUT_DIR"
echo "============================================="

nvidia-smi --query-gpu=memory.total,memory.free --format=csv,noheader

python -m reasoning_head_analysis.identify_heads \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --seed "$SEED" \
    --n_pairs "$N_PAIRS" \
    --ig_steps "$IG_STEPS" \
    --output_dir "$OUTPUT_DIR" \
    --pipeline_gpus 4 \
    --pipeline_split "$PIPELINE_SPLIT" \
    --max_seq_len "$MAX_SEQ_LEN"

echo "Done. Job $SLURM_JOB_ID"
