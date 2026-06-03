#!/bin/bash
#SBATCH --job-name=s1-reeval-diag
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=800G
#SBATCH --output=logs/s1-reeval-diag-%j.out
#SBATCH --error=logs/s1-reeval-diag-%j.err

# Diagnostic re-eval of three Hub-archived screening models that produced
# surprising results in the original sweep:
#
#   - screen/response_length/bottom  (recorded 48.7 — surprise winner)
#   - baseline/random_n333           (recorded 38.9 — anomalously low)
#   - baseline/full_n1000            (recorded 34.2 — worst cell)
#
# Each is downloaded from the Hub, evaluated on AMC + AIME 2025 with the
# same eval module the originals used, then deleted. New numbers land at
# eval_results/reeval/<tag>.json — originals stay put.
#
# If the re-eval numbers match the originals to within ~1 pt, eval itself
# is deterministic and the suspicious gap is real (training-side variance
# or data-driven). If they diverge by 3+ pts, eval has hidden non-determinism
# and the original ranking is partly noise.
#
# Usage:
#   sbatch scripts/sft/submit_reeval_diagnostic.slurm

set -e

echo "=========================================="
echo "S1 pruning: diagnostic re-eval"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Start:  $(date)"
echo "=========================================="

mkdir -p logs eval_results/reeval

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

# --- HF cache (canonical, shared with training scripts) ---
export HF_HOME=/cluster/projects/nn12068k/alexaau/.cache/huggingface
export HF_DATASETS_CACHE=$HF_HOME/datasets
mkdir -p $HF_DATASETS_CACHE
export HF_HUB_ENABLE_HF_TRANSFER=1

# --- Slingshot / NCCL (single node but vLLM TP=4 still uses NCCL) ---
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

# --- Compile / kernel caches pinned to project volume (home has 30 GiB
# hard quota; a fresh vLLM compile cache ~20 GiB tipped it last time) ---
PROJECT_CACHE=$PROJECT_DIR/.cache
mkdir -p $PROJECT_CACHE/vllm $PROJECT_CACHE/torch_inductor $PROJECT_CACHE/triton
export XDG_CACHE_HOME=$PROJECT_CACHE
export VLLM_CACHE_ROOT=$PROJECT_CACHE/vllm
export TORCHINDUCTOR_CACHE_DIR=$PROJECT_CACHE/torch_inductor
export TRITON_CACHE_DIR=$PROJECT_CACHE/triton

if [ ! -f "data/val/amc_verl.parquet" ] || [ ! -f "data/val/aime_2025_verl.parquet" ]; then
    echo "ERROR: validation parquets missing under data/val/."
    exit 1
fi

HF_REPO="alexauren/s1-pruning"
TMP_ROOT="checkpoints/_reeval_tmp"
mkdir -p "$TMP_ROOT"

# (tag, hub_subfolder) pairs. Tag becomes the eval JSON name.
CELLS=(
    "response_length_bottom screen/response_length/bottom"
    "baseline_random_n333   baseline/random_n333"
    "baseline_full_n1000    baseline/full_n1000"
)

for cell in "${CELLS[@]}"; do
    read -r TAG SUBFOLDER <<< "$cell"
    EVAL_OUT="eval_results/reeval/${TAG}.json"
    LOCAL_PATH="${TMP_ROOT}/${TAG}"

    echo ""
    echo "=========================================="
    echo "Re-eval: $TAG  ($HF_REPO/$SUBFOLDER)"
    echo "=========================================="

    if [ -f "$EVAL_OUT" ]; then
        echo "Already re-evaluated; skipping."
        continue
    fi

    if ! (
        set -e

        # Download just this subfolder
        echo "[download] -> $LOCAL_PATH ($(date +%T))"
        rm -rf "$LOCAL_PATH"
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

        # Eval (greedy, AMC + AIME25, TP=4)
        EVAL_TMP="eval_results/reeval/${TAG}_tmp"
        mkdir -p "$EVAL_TMP"
        echo "[eval] $TAG ($(date +%T))"
        python -m sft.eval \
            --model "$LOCAL_PATH" \
            --benchmarks amc aime25 \
            --tp 4 \
            --output-dir "$EVAL_TMP"
        produced=$(ls ${EVAL_TMP}/eval_*.json 2>/dev/null | head -1)
        if [ -n "$produced" ]; then
            mv "$produced" "$EVAL_OUT"
            rmdir "$EVAL_TMP" 2>/dev/null || true
        else
            echo "ERROR: eval did not produce output in ${EVAL_TMP}/"
            exit 1
        fi

        # Cleanup
        echo "[cleanup] $LOCAL_PATH"
        rm -rf "$LOCAL_PATH"
    ); then
        echo "Cell $TAG FAILED — continuing"
    fi
done

# --- Summary ---
echo ""
echo "=========================================="
echo "Re-eval results (vs originals)"
echo "=========================================="
python - <<'PY'
import json, os

ORIG = {
    "response_length_bottom": ("eval_results/screen_response_length_bottom.json", 48.73),
    "baseline_random_n333":   ("eval_results/baseline_random_n333.json",         38.92),
    "baseline_full_n1000":    ("eval_results/baseline_full_n1000.json",          34.24),
}

print(f"{'cell':<28} {'orig avg':>9} {'reeval avg':>11} {'Δ':>7}")
print("-" * 60)
for tag, (orig_path, orig_avg) in ORIG.items():
    reeval_path = f"eval_results/reeval/{tag}.json"
    if not os.path.exists(reeval_path):
        print(f"{tag:<28} {orig_avg:>9.2f} {'(missing)':>11}")
        continue
    d = json.load(open(reeval_path))
    res = d.get("results", {})
    amc = res.get("amc", {}).get("accuracy")
    aime = res.get("aime25", {}).get("accuracy")
    avg = (amc + aime) / 2 if amc is not None and aime is not None else None
    delta = avg - orig_avg if avg is not None else None
    print(f"{tag:<28} {orig_avg:>9.2f} {avg:>11.2f} {delta:>+7.2f}")
PY

rm -rf "$TMP_ROOT" 2>/dev/null || true

echo ""
echo "End: $(date)"
echo "=== Done ==="
