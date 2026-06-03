#!/bin/bash
#SBATCH --job-name=eapig-corr-32b
#SBATCH --account=nn12068k
#SBATCH --partition=accel
# NOTE: devel QoS has 2h max — using normal QoS for 4h budget
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=800G
#SBATCH --time=04:00:00
#SBATCH --output=logs/eapig_corr_32b_%j.log
#SBATCH --error=logs/eapig_corr_32b_%j.err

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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODEL="Qwen/Qwen2.5-32B-Instruct"
SEED=42
IG_STEPS=15                     # observed 3:31 per pair at ig_steps=25;
                                # 72 pairs would exceed 4h budget. 15 should
                                # take ~2:00 per pair → ~2.4h total. Standard
                                # EAP-IG often uses 5-10 so 15 is still
                                # comfortable on attribution quality.
MAX_SEQ_LEN=768
PIPELINE_SPLIT="8,19,19,18"    # [10,18,18,18] peaked cuda:0 at 94.9 GB
                                # after pair 1 — pair 2 OOM'd at 402 MB
                                # allocation. Moving 2 layers off cuda:0
                                # (8 instead of 10) gives ~8 GB more headroom.
                                # cuda:1/2 at 19 layers, cuda:3 at 18 still
                                # comfortably fit (~76 GB each). cuda:0
                                # working set is dominated by EAP-IG's
                                # activation_difference + saved-for-backward
                                # intermediates, not by model weights. With
                                # save_on_cpu enabled, saved-for-backward gets
                                # offloaded to CPU over the 900 GB/s NVLink-C2C
                                # link, so 2048 should now fit and we keep all
                                # 72 pairs.
PAIRS_PATH=results/reasoning_head_analysis/identification/qwen2.5_32b_instruct/eap_ig_correctness/pairs_768.jsonl
OUTPUT_DIR=results/reasoning_head_analysis/identification/qwen2.5_32b_instruct/eap_ig_correctness/run_seed${SEED}

echo "============================================="
echo "  EAP-IG (correctness contrast) on Qwen2.5-32B-Instruct"
echo "  Model:       $MODEL"
echo "  Pairs path:  $PAIRS_PATH"
echo "  IG steps:    $IG_STEPS"
echo "  MaxSeq:      $MAX_SEQ_LEN"
echo "  Split:       $PIPELINE_SPLIT"
echo "  Output:      $OUTPUT_DIR"
echo "============================================="

nvidia-smi --query-gpu=memory.total,memory.free --format=csv,noheader

python -m reasoning_head_analysis.identify_heads \
    --model "$MODEL" \
    --pairs_path "$PAIRS_PATH" \
    --seed "$SEED" \
    --ig_steps "$IG_STEPS" \
    --output_dir "$OUTPUT_DIR" \
    --pipeline_gpus 4 \
    --pipeline_split "$PIPELINE_SPLIT" \
    --max_seq_len "$MAX_SEQ_LEN"

echo "Done. Job $SLURM_JOB_ID"
