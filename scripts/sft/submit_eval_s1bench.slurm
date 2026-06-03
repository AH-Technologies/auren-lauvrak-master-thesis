#!/bin/bash
#SBATCH --job-name=s1-reeval-s1bench
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=800G
#SBATCH --output=logs/s1-reeval-s1bench-%j.out
#SBATCH --error=logs/s1-reeval-s1bench-%j.err

# Re-evaluate every Hub-archived cell (24 screening + 4 baseline + untrained)
# on the s1-paper benchmark suite: MATH500 + AIME 2024 + GPQA Diamond.
#
# Why this exists: our original screening sweep used AMC + AIME25 to keep
# evals cheap (~5 min/cell). The s1 paper reports MATH500/AIME24/GPQA, so
# direct comparison was awkward. This re-eval brings us onto the same
# benchmark mix while preserving the original AMC+AIME25 results in
# eval_results/ for reference. New JSONs land in eval_results/s1bench/.
#
# Per-cell flow: snapshot_download from Hub → sft.eval → mv result → rm local.
# Idempotent: skip cells whose JSON already exists. Per-cell subshell with
# `set -e` so one failure doesn't tank the rest.
#
# Cost: ~25 min/cell × 29 cells ≈ 12-14h on H200×4. Walltime is 24h.
#
# Usage:
#   sbatch scripts/sft/submit_eval_s1bench.slurm

set -e

echo "=========================================="
echo "S1 pruning: re-eval on s1-paper benchmark suite"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Start:  $(date)"
echo "=========================================="

mkdir -p logs eval_results/s1bench

module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
module load aws-ofi-nccl/1.14.1-GCCcore-13.3.0-CUDA-12.6.0

PROJECT_DIR=/cluster/projects/nn12068k/alexaau/llm-training-experiments
cd $PROJECT_DIR

if [ -d "$PROJECT_DIR/venv" ]; then
    source $PROJECT_DIR/venv/bin/activate
fi
if [ -f "$PROJECT_DIR/.env" ]; then
    set -a; source "$PROJECT_DIR/.env"; set +a
fi

# --- HF cache (canonical, shared with training scripts; Qwen base model lives here permanently) ---
export HF_HOME=/cluster/projects/nn12068k/alexaau/.cache/huggingface
export HF_DATASETS_CACHE=$HF_HOME/datasets
mkdir -p $HF_DATASETS_CACHE
export HF_HUB_ENABLE_HF_TRANSFER=1

# --- Slingshot / NCCL ---
export NCCL_SOCKET_IFNAME=bond0
export GLOO_SOCKET_IFNAME=bond0
export FI_PROVIDER=cxi
export FI_CXI_DISABLE_HOST_REGISTER=1
export FI_CXI_DEFAULT_CQ_SIZE=131072
export FI_CXI_DEFAULT_TX_SIZE=16384
export FI_CXI_RX_MATCH_MODE=software
export FI_MR_CACHE_MONITOR=userfaultfd
export NCCL_CUMEM_HOST_ENABLE=0
export NCCL_CUMEM_ENABLE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_CROSS_NIC=1
export FI_CXI_RDZV_GET_MIN=0
export FI_CXI_RDZV_THRESHOLD=0
export FI_CXI_RDZV_EAGER_SIZE=0
export LD_LIBRARY_PATH=/opt/cray/libfabric/1.22.0/lib64:/usr/lib64:${LD_LIBRARY_PATH}
export CPATH=/opt/cray/libfabric/1.22.0/include:${CPATH}
export NCCL_DEBUG=WARN

# --- CUDA paths ---
export CUDA_HOME=/cluster/software/NRIS.old/neoverse_v2/software/NVHPC/25.3-CUDA-12.8.0/Linux_aarch64/25.3/cuda/12.8
MATH_LIBS=/cluster/software/NRIS.old/neoverse_v2/software/NVHPC/25.3-CUDA-12.8.0/Linux_aarch64/25.3/math_libs/12.8/lib64
export LIBRARY_PATH=${MATH_LIBS}:${LIBRARY_PATH}
export LD_LIBRARY_PATH=${MATH_LIBS}:${LD_LIBRARY_PATH}

# --- Other ---
export TIKTOKEN_CACHE_DIR=$PROJECT_DIR/tiktoken_encodings
export TIKTOKEN_ENCODINGS_BASE=$PROJECT_DIR/tiktoken_encodings
export TIKTOKEN_RS_CACHE_DIR=$PROJECT_DIR/tiktoken_encodings
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
unset ROCR_VISIBLE_DEVICES
export PYTHONPATH=${PROJECT_DIR}/src:${PROJECT_DIR}:${PYTHONPATH}

# --- Compile / kernel caches pinned to project volume ---
PROJECT_CACHE=$PROJECT_DIR/.cache
mkdir -p $PROJECT_CACHE/vllm $PROJECT_CACHE/torch_inductor $PROJECT_CACHE/triton
export XDG_CACHE_HOME=$PROJECT_CACHE
export VLLM_CACHE_ROOT=$PROJECT_CACHE/vllm
export TORCHINDUCTOR_CACHE_DIR=$PROJECT_CACHE/torch_inductor
export TRITON_CACHE_DIR=$PROJECT_CACHE/triton

# --- Sanity: math500 parquet present (aime24 / gpqa load from HF at runtime) ---
if [ ! -f "data/val/math500_verl.parquet" ]; then
    echo "ERROR: data/val/math500_verl.parquet missing."
    exit 1
fi

HF_REPO="alexauren/s1-pruning"
TMP_ROOT="checkpoints/_s1bench_tmp"
OUTPUT_DIR="eval_results/s1bench"
mkdir -p "$TMP_ROOT" "$OUTPUT_DIR"
BENCHMARKS="math500 aime24 gpqa"

# (tag, hub_subfolder) for every Hub-archived cell. Tag becomes the eval
# JSON filename (eval_results/s1bench/<tag>.json).
SCREEN_CELLS=(
    "screen_response_length_top         screen/response_length/top"
    "screen_response_length_middle      screen/response_length/middle"
    "screen_response_length_bottom      screen/response_length/bottom"
    "screen_skill_count_top             screen/skill_count/top"
    "screen_skill_count_middle          screen/skill_count/middle"
    "screen_skill_count_bottom          screen/skill_count/bottom"
    "screen_base_loss_top               screen/base_loss/top"
    "screen_base_loss_middle            screen/base_loss/middle"
    "screen_base_loss_bottom            screen/base_loss/bottom"
    "screen_base_logprob_mean_top       screen/base_logprob_mean/top"
    "screen_base_logprob_mean_middle    screen/base_logprob_mean/middle"
    "screen_base_logprob_mean_bottom    screen/base_logprob_mean/bottom"
    "screen_ifd_top                     screen/ifd/top"
    "screen_ifd_middle                  screen/ifd/middle"
    "screen_ifd_bottom                  screen/ifd/bottom"
    "screen_skill_coverage_top          screen/skill_coverage/top"
    "screen_skill_coverage_middle       screen/skill_coverage/middle"
    "screen_skill_coverage_bottom       screen/skill_coverage/bottom"
    "screen_air_retrieval_top           screen/air_retrieval/top"
    "screen_air_retrieval_middle        screen/air_retrieval/middle"
    "screen_air_retrieval_bottom        screen/air_retrieval/bottom"
    "screen_air_eap_top                 screen/air_eap/top"
    "screen_air_eap_middle              screen/air_eap/middle"
    "screen_air_eap_bottom              screen/air_eap/bottom"
    "baseline_random_n333               baseline/random_n333"
    "baseline_random_b_n333             baseline/random_b_n333"
    "baseline_random_c_n334             baseline/random_c_n334"
    "baseline_full_n1000                baseline/full_n1000"
)

run_eval() {
    local TAG="$1"
    local LOCAL_PATH="$2"
    local EVAL_OUT="$3"
    local EVAL_TMP="${OUTPUT_DIR}/${TAG}_tmp"
    mkdir -p "$EVAL_TMP"
    echo "[eval] $TAG ($(date +%T))  benchmarks=$BENCHMARKS"
    python -m sft.eval \
        --model "$LOCAL_PATH" \
        --benchmarks $BENCHMARKS \
        --tp 4 \
        --max-tokens 32768 \
        --output-dir "$EVAL_TMP"
    local produced
    produced=$(ls ${EVAL_TMP}/eval_*.json 2>/dev/null | head -1)
    if [ -n "$produced" ]; then
        mv "$produced" "$EVAL_OUT"
        rmdir "$EVAL_TMP" 2>/dev/null || true
    else
        echo "ERROR: eval did not produce output in ${EVAL_TMP}/"
        return 1
    fi
}

# --- Untrained baseline FIRST: uses the Qwen2.5-32B-Instruct model already
# in HF_HOME (cached from a prior eval) so no fresh download is needed. We
# do it now while disk is tight, then immediately purge the cached Qwen
# weights to free ~62 GB for the per-cell tmp downloads that follow. ---
UNTRAINED_OUT="${OUTPUT_DIR}/baseline_untrained.json"
echo ""
echo "=========================================="
echo "Cell: baseline_untrained  ←  Qwen/Qwen2.5-32B-Instruct (no SFT)"
echo "=========================================="
if [ -f "$UNTRAINED_OUT" ]; then
    echo "Already evaluated; skipping."
else
    if ! (
        set -e
        run_eval "baseline_untrained" "Qwen/Qwen2.5-32B-Instruct" "$UNTRAINED_OUT"
    ); then
        echo "Untrained baseline FAILED — continuing"
    fi
fi

df -h "$PROJECT_DIR" | head -3

# --- Loop over Hub-archived cells ---
for entry in "${SCREEN_CELLS[@]}"; do
    read -r TAG SUBFOLDER <<< "$entry"
    EVAL_OUT="${OUTPUT_DIR}/${TAG}.json"
    LOCAL_PATH="${TMP_ROOT}/${TAG}"

    echo ""
    echo "=========================================="
    echo "Cell: $TAG  ←  $HF_REPO/$SUBFOLDER"
    echo "=========================================="

    if [ -f "$EVAL_OUT" ]; then
        echo "Already evaluated; skipping."
        continue
    fi

    if ! (
        set -e

        # Download just this subfolder
        echo "[download] -> $LOCAL_PATH ($(date +%T))"
        rm -rf "$LOCAL_PATH" "${LOCAL_PATH}_root"
        python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='${HF_REPO}',
    allow_patterns=['${SUBFOLDER}/*'],
    local_dir='${LOCAL_PATH}_root',
)
"
        # snapshot_download keeps the subfolder hierarchy; flatten so vLLM
        # sees a checkpoint-like dir at LOCAL_PATH.
        if [ -d "${LOCAL_PATH}_root/${SUBFOLDER}" ]; then
            rm -rf "$LOCAL_PATH"
            mv "${LOCAL_PATH}_root/${SUBFOLDER}" "$LOCAL_PATH"
            rm -rf "${LOCAL_PATH}_root"
        else
            echo "ERROR: expected ${LOCAL_PATH}_root/${SUBFOLDER} after snapshot_download"
            ls -la "${LOCAL_PATH}_root" || true
            exit 1
        fi

        run_eval "$TAG" "$LOCAL_PATH" "$EVAL_OUT"

        echo "[cleanup] $LOCAL_PATH"
        rm -rf "$LOCAL_PATH"
    ); then
        echo "Cell $TAG FAILED — continuing"
        rm -rf "$LOCAL_PATH" "${LOCAL_PATH}_root" 2>/dev/null || true
    fi
done

# --- Summary ---
echo ""
echo "=========================================="
echo "s1bench eval summary"
echo "=========================================="
python - <<'PY'
import json, os, glob
out_dir = "eval_results/s1bench"
rows = []
for path in sorted(glob.glob(f"{out_dir}/*.json")):
    name = os.path.basename(path).replace(".json", "")
    d = json.load(open(path))
    r = d.get("results", {})
    bench_keys = ("math500", "aime24", "gpqa")
    accs = {k: r.get(k, {}).get("accuracy") for k in bench_keys}
    present = [v for v in accs.values() if v is not None]
    avg = sum(present) / len(present) if present else None
    rows.append((name, accs, avg))

print(f"{'cell':<36} {'M500':>7} {'AIME24':>7} {'GPQA':>7} {'AVG':>7}")
print("-" * 72)
for name, accs, avg in sorted(rows, key=lambda x: -(x[2] or 0)):
    cells = " ".join(
        f"{accs[k]:>7.2f}" if accs[k] is not None else f"{'—':>7}"
        for k in ("math500", "aime24", "gpqa")
    )
    avg_str = f"{avg:>7.2f}" if avg is not None else f"{'—':>7}"
    print(f"  {name:<34} {cells} {avg_str}")
PY

rm -rf "$TMP_ROOT" 2>/dev/null || true

echo ""
echo "End: $(date)"
echo "=== Done ==="
