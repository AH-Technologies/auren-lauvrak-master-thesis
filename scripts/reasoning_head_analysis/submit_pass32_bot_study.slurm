#!/bin/bash
#SBATCH --job-name=p32-bot-study
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --output=logs/p32_bot_study_%j.log
#SBATCH --error=logs/p32_bot_study_%j.err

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

OUTPUT_DIR=results/reasoning_head_analysis/pass32_bot_study
N_CHUNKS=4

echo "==========================================="
echo "Job $SLURM_JOB_ID on $SLURM_NODELIST"
echo "Launching $N_CHUNKS parallel workers (one per GPU)"
echo "==========================================="

pids=()
for g in 0 1 2 3; do
    log="logs/p32_bot_chunk${g}_${SLURM_JOB_ID}.log"
    echo "  [gpu $g] log=$log"
    (
        CUDA_VISIBLE_DEVICES=$g \
        python scripts/reasoning_head_analysis/run_pass32_bot_study.py \
            --output_dir $OUTPUT_DIR \
            --n_sampled 32 --n_entropy_prompts 50 --max_tokens 3072 \
            --chunk_id $g --n_chunks $N_CHUNKS \
            > "$log" 2>&1
    ) &
    pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || fail=1
done

if [ $fail -ne 0 ]; then
    echo "WARNING: at least one worker had failures (see per-gpu logs)" >&2
fi

# Build consolidated summary CSV
echo ""
echo "==========================================="
echo "Building summary.csv"
echo "==========================================="
python scripts/reasoning_head_analysis/run_pass32_bot_study.py \
    --output_dir $OUTPUT_DIR \
    --summarize_only

echo "DONE"
