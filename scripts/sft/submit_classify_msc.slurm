#!/bin/bash
#SBATCH --job-name=s1-classify-msc
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --time=23:59:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/s1-classify-msc-%j.out
#SBATCH --error=logs/s1-classify-msc-%j.err

# LLM-based MSC classification of a pool's quality-passing rows.
# Replicates the s1 paper's `data/featurization.py` step. Output:
#   data/<pool>/msc_domains.parquet  ({index, msc_code, msc_title})
#
# Provider-agnostic — swap LLM by changing env vars:
#   PROVIDER=anthropic | openai
#   MODEL=<provider's model id>
#   API_KEY_ENV=<name of env var holding the API key>
#
# Defaults match the s1 paper's setup (Anthropic claude-3-5-sonnet-20241022,
# project's LLM_JUDGE_API_KEY env var).
#
# Idempotent: resumes from msc_domains.parquet on restart. Killing and
# resubmitting loses at most FLUSH_EVERY rows of work.
#
# Cost (51,712 quality-passing rows on data_ablation_full59K):
#   - claude-3-5-sonnet-20241022 with prompt caching: ~$300-400
#   - gpt-4.1-mini: ~$50-100
# Wall-clock dominated by rate limits, not compute. Allocate 1 GPU for
# venv compatibility (accel partition); the script itself is CPU-only.
#
# Usage:
#   sbatch scripts/sft/submit_classify_msc.slurm                              # defaults: anthropic
#   MAX_ROWS=50 sbatch scripts/sft/submit_classify_msc.slurm                  # pilot
#   PROVIDER=openai MODEL=gpt-4.1-mini API_KEY_ENV=OPENAI_API_KEY \
#       sbatch scripts/sft/submit_classify_msc.slurm

set -e

POOL=${POOL:-data_ablation_full59K}
PROVIDER=${PROVIDER:-gemini}            # gemini | anthropic | openai
MODEL=${MODEL:-}                        # Empty = provider's default (gemini-2.5-flash-lite for gemini)
API_KEY_ENV=${API_KEY_ENV:-}            # Empty = provider's default
CONCURRENCY=${CONCURRENCY:-10}
FLUSH_EVERY=${FLUSH_EVERY:-50}
MAX_RETRIES=${MAX_RETRIES:-5}
MAX_ROWS=${MAX_ROWS:-}

echo "=========================================="
echo "MSC classification (pool=$POOL)"
echo "=========================================="
echo "Job ID:      $SLURM_JOB_ID"
echo "Start:       $(date)"
echo "PROVIDER:    $PROVIDER"
echo "MODEL:       $MODEL"
echo "API_KEY_ENV: $API_KEY_ENV"
echo "CONCURRENCY: $CONCURRENCY"
echo "MAX_ROWS:    ${MAX_ROWS:-(all)}"
echo "=========================================="

mkdir -p logs

module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0

PROJECT_DIR=/cluster/projects/nn12068k/alexaau/llm-training-experiments
cd $PROJECT_DIR

if [ -d "$PROJECT_DIR/venv" ]; then
    source $PROJECT_DIR/venv/bin/activate
fi
if [ -f "$PROJECT_DIR/.env" ]; then
    set -a; source "$PROJECT_DIR/.env"; set +a
fi

export PYTHONUNBUFFERED=1
export PYTHONPATH=${PROJECT_DIR}/src:${PROJECT_DIR}:${PYTHONPATH}

# Resolve provider's default key env if not overridden, then sanity-check.
if [ -z "$API_KEY_ENV" ]; then
    case "$PROVIDER" in
        gemini|anthropic) API_KEY_ENV=LLM_JUDGE_API_KEY ;;
        openai)           API_KEY_ENV=OPENAI_API_KEY ;;
        *) echo "ERROR: unknown PROVIDER=$PROVIDER"; exit 1 ;;
    esac
fi
if [ -z "${!API_KEY_ENV:-}" ]; then
    echo "ERROR: $API_KEY_ENV is not set in the environment."
    echo "Add it to $PROJECT_DIR/.env or export before sbatch."
    exit 1
fi

if [ ! -f "data/msc.json" ]; then
    echo "ERROR: data/msc.json missing — re-fetch from simplescaling/s1."
    exit 1
fi

ARGS="--pool $POOL --provider $PROVIDER --api-key-env $API_KEY_ENV"
if [ -n "$MODEL" ]; then
    ARGS="$ARGS --model $MODEL"
fi
ARGS="$ARGS --concurrency $CONCURRENCY --flush-every $FLUSH_EVERY --max-retries $MAX_RETRIES"
if [ -n "$MAX_ROWS" ]; then
    ARGS="$ARGS --max-rows $MAX_ROWS"
fi

echo "Running: python -m sft.pruning.classify_msc $ARGS"
python -m sft.pruning.classify_msc $ARGS

echo ""
echo "End: $(date)"
echo "=== Done ==="
