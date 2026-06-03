#!/bin/bash
#SBATCH --job-name=s1-pool59k-sweep
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --time=24:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=800G
#SBATCH --output=logs/s1-pool59k-sweep-%j.out
#SBATCH --error=logs/s1-pool59k-sweep-%j.err

# Per-strategy 1K-subset training on the 59K candidate pool. Mirror of
# submit_prune_sweep_15ep.slurm but pool-aware and using top_k / s1div
# selection modes (rather than thirds).
#
# Compute-matched to the s1 paper: 1000 examples × 5 epochs cosine, wd 1e-4.
# Same recipe as alexauren/s1-pruning/full_runs/full_1k_5ep, just with a
# strategy-selected subset of the 59K candidate pool instead of the
# paper's curated s1K.
#
# Cells are configured via the CELLS env var as a comma-separated list of
# `strategy[:direction]` entries. DIRECTION default applies when the
# `:direction` suffix is absent. The `random` strategy gets seeded
# replicates: `random`, `random:s2`, `random:s3` (seed = 42, 2, 3).
#
# ⚠️  DO NOT SUBMIT MULTIPLE INSTANCES OF THIS SCRIPT IN PARALLEL.
# sft.hf does the Hub upload IN-PROCESS at the end of training, with no
# native timeout. When ≥3 sweep jobs run concurrent multi-shard uploads of
# ~65 GB checkpoints, HF's rate limit kicks in and `upload_folder` retries
# silently forever, leaving the slurm job perpetually "RUNNING" — the next
# steps (touch marker, rm local) never execute. We hit this on the pool59k
# top_k run (3 of 4 sweeps hung; recovery via a one-off scripts/sft/
# upload_pool59k_checkpoints.py — now removed). Always run cells
# sequentially within ONE slurm via the CELLS env var.
#
# Examples (good):
#   # 4 cells, sequential — paper recipe, ~3-4h wall clock
#   CELLS="air_eap:top,air_eap:bottom,ifd:top,ifd:bottom" \
#       sbatch scripts/sft/submit_pool59k_sweep.slurm
#
#   # top_k variant
#   CELLS="air_eap:top,air_eap:bottom,ifd:top,ifd:bottom" SELECT_MODE=top_k \
#       sbatch scripts/sft/submit_pool59k_sweep.slurm
#
#   # Random replicates as a baseline
#   CELLS="random,random:s2,random:s3" sbatch scripts/sft/submit_pool59k_sweep.slurm
#
# Anti-example (DO NOT DO):
#   CELLS="air_eap:top"    sbatch scripts/sft/submit_pool59k_sweep.slurm   # ← parallel
#   CELLS="air_eap:bottom" sbatch scripts/sft/submit_pool59k_sweep.slurm   #   submissions
#   CELLS="ifd:top"        sbatch scripts/sft/submit_pool59k_sweep.slurm   #   stall HF
#   CELLS="ifd:bottom"     sbatch scripts/sft/submit_pool59k_sweep.slurm   #   uploads
#
# Per-cell flow:
#   1. Reuse data/<pool>/pruned/<cell_tag>.parquet (regenerate if absent).
#   2. Reuse the SFT-formatted parquet if present.
#   3. SFT — paper recipe (cosine, wd 1e-4) for 5 epochs, save final only.
#   4. Verify checkpoint (refuse to mark complete on silent srun failures).
#   5. sft.hf uploads to alexauren/s1-pruning/pool59k/<select_mode>/<strategy>/<direction>.
#   6. Touch eval_results/<cell_tag>.uploaded so re-runs skip the cell.
#   7. Reclaim local disk.
#
# Eval is separate — extend submit_eval_pool59k.slurm (TODO) when this lands.
#
# Hub layout:
#   alexauren/s1-pruning/pool59k/<select_mode>/<strategy>/<direction>/
#   e.g. pool59k/s1div/air_eap/top, pool59k/top_k/air_eap/bottom

set -e

# --- Cell list (required) ---
if [ -z "${CELLS:-}" ]; then
    echo "ERROR: CELLS env var must be set."
    echo ""
    echo "Examples:"
    echo "  CELLS=\"air_eap\" sbatch scripts/sft/submit_pool59k_sweep.slurm"
    echo "  CELLS=\"air_eap:top,air_eap:bottom\" sbatch scripts/sft/submit_pool59k_sweep.slurm"
    echo "  CELLS=\"random,random:s2,random:s3\" sbatch scripts/sft/submit_pool59k_sweep.slurm"
    exit 2
fi

# --- Run-global knobs (apply to every cell) ---
POOL=${POOL:-data_ablation_full59K}
SELECT_MODE=${SELECT_MODE:-s1div}        # s1div | top_k | thirds
DIRECTION=${DIRECTION:-top}              # top | bottom (only used by top_k / s1div)
TEMPERATURE=${TEMPERATURE:-1.0}          # s1div softmax temperature (softmax weighting only)
WEIGHTING=${WEIGHTING:-geometric_rank}   # geometric_rank | softmax (paper uses geometric_rank)
DOMAIN_KEY=${DOMAIN_KEY:-source_type}    # source_type | msc (msc requires classify_msc precompute)
K=${K:-1000}                             # subset size
EPOCHS=${EPOCHS:-5}                      # paper recipe
HF_REPO=${HF_REPO:-alexauren/s1-pruning}
HF_PREFIX=${HF_PREFIX:-pool59k}

echo "=========================================="
echo "Pool59K Pruning Sweep"
echo "=========================================="
echo "Job ID:       $SLURM_JOB_ID"
echo "Start:        $(date)"
echo "POOL:         $POOL"
echo "CELLS:        $CELLS"
echo "SELECT_MODE:  $SELECT_MODE"
echo "DIRECTION:    $DIRECTION"
echo "WEIGHTING:    $WEIGHTING (s1div only)"
echo "DOMAIN_KEY:   $DOMAIN_KEY (s1div only)"
echo "TEMPERATURE:  $TEMPERATURE (s1div + softmax weighting only)"
echo "K:            $K"
echo "EPOCHS:       $EPOCHS"
echo "HF target:    $HF_REPO/$HF_PREFIX/$SELECT_MODE/<strategy>/<direction>"
echo "=========================================="

mkdir -p logs checkpoints eval_results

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

# --- HF cache ---
export HF_HOME=/cluster/projects/nn12068k/alexaau/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME/datasets
mkdir -p $HF_DATASETS_CACHE
export HF_HUB_ENABLE_HF_TRANSFER=1

# --- Slingshot / NCCL / libfabric ---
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

# --- Compile caches ---
PROJECT_CACHE=$PROJECT_DIR/.cache
mkdir -p $PROJECT_CACHE/vllm $PROJECT_CACHE/torch_inductor $PROJECT_CACHE/triton
export XDG_CACHE_HOME=$PROJECT_CACHE
export VLLM_CACHE_ROOT=$PROJECT_CACHE/vllm
export TORCHINDUCTOR_CACHE_DIR=$PROJECT_CACHE/torch_inductor
export TRITON_CACHE_DIR=$PROJECT_CACHE/triton

# --- Multi-node setup ---
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
NUM_NODES=$SLURM_NNODES
GPUS_PER_NODE=$SLURM_GPUS_ON_NODE
WORLD_SIZE=$((NUM_NODES * GPUS_PER_NODE))
echo "Master: $MASTER_ADDR:$MASTER_PORT  World size: $WORLD_SIZE (${NUM_NODES}n × ${GPUS_PER_NODE}g)"

# --- Resolve pool paths ---
POOL_SOURCE=$(python -c "from sft.pruning.pool import pool_paths; print(pool_paths('$POOL')['source'])")
POOL_DIR=$(python    -c "from sft.pruning.pool import pool_dir; print(pool_dir('$POOL'))")
PRUNED_DIR="$POOL_DIR/pruned"
mkdir -p "$PRUNED_DIR"

if [ ! -f "$POOL_SOURCE" ]; then
    echo "ERROR: pool source $POOL_SOURCE missing — run submit_download_pool.slurm first."
    exit 1
fi

# --- Iterate cells ---
IFS=',' read -ra _CELLS <<< "$CELLS"

for raw_cell in "${_CELLS[@]}"; do
    cell=$(echo "$raw_cell" | xargs)
    if [ -z "$cell" ]; then continue; fi

    # Parse `strategy[:suffix]`. Suffix means `direction` for ranking
    # strategies (top/bottom) or `s2` / `s3` (seed) for random.
    STRATEGY=$(echo "$cell" | cut -d: -f1)
    SUFFIX=""
    if [[ "$cell" == *":"* ]]; then
        SUFFIX=$(echo "$cell" | cut -d: -f2)
    fi

    if [ "$STRATEGY" = "random" ]; then
        # random: SUFFIX = sN (seed N), default seed 42 ("s1" alias)
        case "$SUFFIX" in
            ""|"s1") SEED=42 ; SEED_TAG="s1" ;;
            s*) SEED="${SUFFIX#s}" ; SEED_TAG="$SUFFIX" ;;
            *) echo "ERROR: random suffix must be 's<N>' (got '$SUFFIX')"; exit 2 ;;
        esac
        CELL_DIR_NAME="$SEED_TAG"
        CELL_TAG="pool59k_random_${SEED_TAG}"
        HF_SUBFOLDER="${HF_PREFIX}/random/${SEED_TAG}"
        PRUNE_CMD="python -m sft.pruning.prune --pool $POOL --strategy random --n $K --seed $SEED"
    else
        # ranking strategies: SUFFIX = top|bottom, falls back to DIRECTION
        CELL_DIRECTION="${SUFFIX:-$DIRECTION}"
        case "$CELL_DIRECTION" in
            top|bottom) ;;
            *) echo "ERROR: bad direction '$CELL_DIRECTION' for $STRATEGY"; exit 2 ;;
        esac
        CELL_DIR_NAME="$CELL_DIRECTION"
        CELL_TAG="pool59k_${SELECT_MODE}_${STRATEGY}_${CELL_DIRECTION}"
        HF_SUBFOLDER="${HF_PREFIX}/${SELECT_MODE}/${STRATEGY}/${CELL_DIRECTION}"
        PRUNE_CMD="python -m sft.pruning.prune --pool $POOL --strategy $STRATEGY \
            --select-mode $SELECT_MODE --direction $CELL_DIRECTION --k $K --seed 42"
        if [ "$SELECT_MODE" = "s1div" ]; then
            PRUNE_CMD="$PRUNE_CMD --weighting $WEIGHTING --domain-key $DOMAIN_KEY"
            if [ "$WEIGHTING" = "softmax" ]; then
                PRUNE_CMD="$PRUNE_CMD --temperature $TEMPERATURE"
            fi
        fi
    fi

    PRUNED_PARQUET="${PRUNED_DIR}/${CELL_TAG}.parquet"
    SFT_PARQUET="${PRUNED_DIR}/${CELL_TAG}_sft.parquet"
    OUTPUT_DIR="checkpoints/${CELL_TAG}"
    MARKER="eval_results/${CELL_TAG}.uploaded"

    echo ""
    echo "=========================================="
    echo "Cell: $CELL_TAG"
    echo "  Hub:    $HF_REPO/$HF_SUBFOLDER"
    echo "  Pruned: $PRUNED_PARQUET"
    echo "  Marker: $MARKER"
    echo "=========================================="

    if [ -f "$MARKER" ]; then
        echo "Already uploaded ($MARKER); skipping."
        continue
    fi

    if ! (
        set -e

        # Step 1: prune (idempotent — reuse if parquet exists).
        if [ ! -f "$PRUNED_PARQUET" ]; then
            echo "Pruning → $PRUNED_PARQUET"
            $PRUNE_CMD --output "$PRUNED_PARQUET"
        else
            echo "Reusing pruned parquet $PRUNED_PARQUET"
        fi

        # Step 2: SFT-format. The formatter is pool-agnostic — it just reads
        # question/solution/thinking_trajectories.
        if [ ! -f "$SFT_PARQUET" ]; then
            python scripts/sft/prepare_s1k_sft.py \
                --input "$PRUNED_PARQUET" \
                --output "$SFT_PARQUET"
        fi

        # Step 3: SFT — paper recipe (5ep cosine, wd 1e-4, batch 16, seq 16384).
        # sft.hf uploads to the Hub when --hf-repo + --hf-subfolder are set.
        if [ ! -f "${OUTPUT_DIR}/config.json" ]; then
            ACCEL_CMD="accelerate launch \
                --config_file ${PROJECT_DIR}/configs/accelerate_fsdp.yaml \
                --num_processes=${WORLD_SIZE} \
                --num_machines=${NUM_NODES} \
                --main_process_ip=${MASTER_ADDR} \
                --main_process_port=${MASTER_PORT} \
                --machine_rank=\${SLURM_PROCID} \
                -m sft.hf \
                --model Qwen/Qwen2.5-32B-Instruct \
                --train-file ${SFT_PARQUET} \
                --output-dir ${OUTPUT_DIR} \
                --num-epochs ${EPOCHS} \
                --batch-size 16 \
                --per-device-batch-size 1 \
                --sequence-length 16384 \
                --lr 1e-5 \
                --lr-scheduler-type cosine \
                --warmup-ratio 0.05 \
                --weight-decay 1e-4 \
                --max-grad-norm 1.0 \
                --save-every-n-epochs ${EPOCHS} \
                --save-final-only \
                --hf-repo ${HF_REPO} \
                --hf-subfolder ${HF_SUBFOLDER} \
                --wandb-project s1-qwen32b-sft \
                --wandb-run-name ${CELL_TAG} \
                --seed 42"
            srun --nodes=${NUM_NODES} --ntasks-per-node=1 --export=ALL \
                bash -c "unset ROCR_VISIBLE_DEVICES; ${ACCEL_CMD}"
        else
            echo "Local checkpoint already exists at ${OUTPUT_DIR}; skipping SFT."
        fi

        # Step 3b: silent-srun-failure check — refuse to mark done if SFT
        # didn't produce a real checkpoint.
        if [ ! -f "${OUTPUT_DIR}/config.json" ]; then
            echo "ERROR: ${OUTPUT_DIR}/config.json missing after SFT — silent launch failure?"
            exit 1
        fi

        # Step 4: completion marker. Only reached if SFT + Hub upload both
        # succeeded (set -e in the subshell).
        touch "$MARKER"
        echo "Marked upload complete: $MARKER"

        # Step 5: reclaim local disk. Hub copy at $HF_REPO/$HF_SUBFOLDER stays.
        if [ -d "$OUTPUT_DIR" ]; then
            echo "Reclaiming $OUTPUT_DIR"
            rm -rf "$OUTPUT_DIR"
        fi
    ); then
        echo "Cell $CELL_TAG FAILED — continuing to next cell"
    fi
done

echo ""
echo "End: $(date)"
echo "=== Done ==="
