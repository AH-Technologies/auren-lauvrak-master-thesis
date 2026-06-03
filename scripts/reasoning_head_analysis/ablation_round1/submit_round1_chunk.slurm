#!/bin/bash
#SBATCH --job-name=abl-r1
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --output=logs/abl_round1_%x_%j.log
#SBATCH --error=logs/abl_round1_%x_%j.err

# Run 4 GPUs in parallel, each draining one chunk of a split manifest.
#
# Usage:
#   sbatch --export=ALL,CHUNK_PREFIX=manifest_chunk \
#          --job-name=abl-r1-A \
#          scripts/reasoning_head_analysis/ablation_round1/submit_round1_chunk.slurm
#
# Required env:
#   CHUNK_PREFIX   the manifest filename stem; this job will run chunks
#                  {CHUNK_PREFIX}_01.jsonl through _04.jsonl, one per GPU
#
# Optional env:
#   MANIFEST_DIR   default: results/.../ablation_thesis_round1/manifests/
#   OUTPUT_DIR     default: results/.../ablation_thesis_round1/raw/

set -e

: "${CHUNK_PREFIX:?must set CHUNK_PREFIX (e.g. manifest_chunk)}"

PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd $PROJECT_DIR
mkdir -p logs

MANIFEST_DIR=${MANIFEST_DIR:-results/reasoning_head_analysis/ablation_thesis_round1/manifests}
OUTPUT_DIR=${OUTPUT_DIR:-results/reasoning_head_analysis/ablation_thesis_round1/raw}
mkdir -p "$OUTPUT_DIR"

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

DRAIN_SCRIPT=$PROJECT_DIR/scripts/reasoning_head_analysis/ablation_round1/drain_manifest.sh
chmod +x "$DRAIN_SCRIPT" || true

echo "==========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "CHUNK_PREFIX: $CHUNK_PREFIX"
echo "MANIFEST_DIR: $MANIFEST_DIR"
echo "OUTPUT_DIR:   $OUTPUT_DIR"
echo "==========================================="

pids=()
for g in 0 1 2 3; do
    chunk_id=$(printf "%02d" $((g+1)))
    manifest="$MANIFEST_DIR/${CHUNK_PREFIX}_${chunk_id}.jsonl"
    if [ ! -f "$manifest" ]; then
        echo "  [gpu $g] no manifest $manifest — skipping"
        continue
    fi
    log="logs/abl_round1_${CHUNK_PREFIX}_chunk${chunk_id}_${SLURM_JOB_ID}.log"
    echo "  [gpu $g] draining $manifest (log: $log)"
    (
        CUDA_VISIBLE_DEVICES=$g \
        MANIFEST_PATH="$PROJECT_DIR/$manifest" \
        OUTPUT_DIR_OVERRIDE="$PROJECT_DIR/$OUTPUT_DIR" \
        bash "$DRAIN_SCRIPT" > "$log" 2>&1
    ) &
    pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || fail=1
done

if [ $fail -ne 0 ]; then
    echo "WARNING: at least one GPU worker had failures (see per-gpu logs)" >&2
fi

echo "==========================================="
echo "Job $SLURM_JOB_ID complete"
echo "==========================================="
