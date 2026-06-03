#!/bin/bash
#SBATCH --job-name=s1-sweep-15ep
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --time=24:00:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem=800G
#SBATCH --output=logs/s1-sweep-15ep-%j.out
#SBATCH --error=logs/s1-sweep-15ep-%j.err

# S1K pruning *promotion* sweep — 15 epochs × 333 examples = 312 steps,
# compute-matched to the paper's 5 epochs × 1000 (also 312 steps). Used
# to give the most promising data partitions from the 3-epoch screening
# sweep a "real" training run with the paper's recipe (cosine LR + wd 1e-4),
# so per-cell numbers are comparable to alexauren/s1-pruning/full_runs/
# full_1k_5ep.
#
# Cells are configured via the SWEEP_CELLS env var as a comma-separated
# list of strategy:position pairs. No default — the script errors out if
# unset, so you have to choose explicitly each run.
#
# ⚠️  DO NOT SUBMIT MULTIPLE INSTANCES OF THIS SCRIPT IN PARALLEL.
# sft.hf does the Hub upload IN-PROCESS at the end of training, with
# no native timeout. When ≥3 sweep jobs run concurrent multi-shard
# uploads of ~65 GB checkpoints, HF's rate limit kicks in and
# `upload_folder` retries silently forever, leaving the slurm job
# perpetually "RUNNING". Always batch cells into one SWEEP_CELLS string
# and submit a single slurm.
#
# Examples:
#   SWEEP_CELLS="response_length:bottom,ifd:bottom,air_eap:bottom" \
#   sbatch scripts/sft/submit_prune_sweep_15ep.slurm
#
#   # falsifiability run on the screening losers:
#   SWEEP_CELLS="response_length:top,air_eap:top" \
#   sbatch scripts/sft/submit_prune_sweep_15ep.slurm
#
# Per-cell flow:
#   1. Reuse data/s1K/pruned/screen_<strategy>_<position>.parquet from
#      screening (re-prune only if missing — the partitions are
#      deterministic so reuse is safe).
#   2. Reuse the SFT-formatted parquet if present, otherwise format.
#   3. SFT for 15 epochs, batch 16, cosine LR with 5% warmup, wd 1e-4,
#      bf16, seq 16384 — same recipe as full_runs/full_1k_5ep, just on a
#      pruned third.
#   4. sft.hf uploads the final checkpoint to
#      alexauren/s1-pruning/sweep_15ep/<strategy>/<position>.
#   5. Touch a marker file so a re-submission skips this cell on resume.
#   6. Reclaim local disk.
#
# No inline eval — once cells are Hub-archived, extend the cell list in
# scripts/sft/submit_eval_s1bench.slurm to also pick them up for
# MATH500/AIME24/GPQA evaluation.
#
# Hub layout (parallel to existing folders):
#   alexauren/s1-pruning/
#   ├─ screen/<strategy>/<position>/      (24 cells, 333 × 3ep, constant LR)
#   ├─ baseline/<tag>/                    (random + full_n1000)
#   ├─ full_runs/full_1k_5ep/              (paper-faithful 1000 × 5ep, cosine)
#   └─ sweep_15ep/<strategy>/<position>/   (this script)

set -e

# --- Cell list (required) ---
if [ -z "${SWEEP_CELLS:-}" ]; then
    echo "ERROR: SWEEP_CELLS env var must be set."
    echo ""
    echo "Example:"
    echo "  SWEEP_CELLS=\"response_length:bottom,ifd:bottom\" \\"
    echo "      sbatch scripts/sft/submit_prune_sweep_15ep.slurm"
    exit 2
fi

echo "=========================================="
echo "S1K Pruning Sweep (15 epochs, cosine LR, wd 1e-4)"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Start: $(date)"
echo "SWEEP_CELLS: $SWEEP_CELLS"
echo "=========================================="

mkdir -p logs checkpoints data/s1K/pruned eval_results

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
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME/datasets
mkdir -p $HF_DATASETS_CACHE
export HF_HUB_ENABLE_HF_TRANSFER=1

# --- Slingshot / NCCL / libfabric networking ---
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

# --- Compile / kernel caches pinned to project volume ---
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

echo "Master: $MASTER_ADDR:$MASTER_PORT"
echo "World size: $WORLD_SIZE (${NUM_NODES} nodes × ${GPUS_PER_NODE} GPUs)"

# --- Sanity checks ---
if [ ! -f "data/s1K/s1k.parquet" ]; then
    echo "ERROR: data/s1K/s1k.parquet missing"; exit 1
fi
SKILLS_PATH="data/s1K/s1k_skills.parquet"
if [ ! -f "$SKILLS_PATH" ]; then
    echo "ERROR: $SKILLS_PATH missing — needed for skill_count / skill_coverage strategies."
    exit 1
fi

export PYTHONPATH=${PROJECT_DIR}/src:${PROJECT_DIR}:${PYTHONPATH}

# --- Hyperparameters held constant across the sweep ---
N=333
EPOCHS=15
HF_REPO="alexauren/s1-pruning"

# Parse SWEEP_CELLS (comma-separated strategy:position) into an array.
IFS=',' read -ra _CELLS <<< "$SWEEP_CELLS"

for raw_cell in "${_CELLS[@]}"; do
    # Trim whitespace on the raw entry and split strategy:position.
    cell=$(echo "$raw_cell" | xargs)
    STRATEGY=$(echo "$cell" | cut -d: -f1)
    POSITION=$(echo "$cell" | cut -d: -f2)

    if [ -z "$STRATEGY" ] || [ -z "$POSITION" ] || [ "$STRATEGY" = "$cell" ]; then
        echo "Skipping malformed cell entry: '$raw_cell' (expected 'strategy:position')"
        continue
    fi

    CELL_TAG="sweep_${STRATEGY}_${POSITION}"
    # Random subsets aren't generated by strategies.py — they live under
    # data/s1K/pruned/baseline_random_*.parquet, produced by the screening
    # baseline block + scripts/sft/build_random_complement_subsets.py. We
    # only reuse them here, never regenerate.
    if [ "$STRATEGY" = "random" ]; then
        PRUNED_PARQUET="data/s1K/pruned/baseline_random_${POSITION}.parquet"
        SFT_PARQUET="data/s1K/pruned/baseline_random_${POSITION}_sft.parquet"
    else
        PRUNED_PARQUET="data/s1K/pruned/screen_${STRATEGY}_${POSITION}.parquet"
        SFT_PARQUET="data/s1K/pruned/screen_${STRATEGY}_${POSITION}_sft.parquet"
    fi
    OUTPUT_DIR="checkpoints/s1_${CELL_TAG}"
    MARKER="eval_results/${CELL_TAG}.uploaded"
    HF_SUBFOLDER="sweep_15ep/${STRATEGY}/${POSITION}"

    echo ""
    echo "=========================================="
    echo "Cell: $CELL_TAG (n=$N, $EPOCHS epochs, cosine, wd 1e-4)"
    echo "Hub: $HF_REPO/$HF_SUBFOLDER"
    echo "=========================================="

    if [ -f "$MARKER" ]; then
        echo "Already uploaded ($MARKER); skipping."
        continue
    fi

    if ! (
        set -e

        # Step 1: pruned parquet — reuse from screening if present, otherwise prune.
        if [ ! -f "$PRUNED_PARQUET" ]; then
            if [ "$STRATEGY" = "random" ]; then
                echo "ERROR: $PRUNED_PARQUET missing and random parquets aren't auto-regenerated."
                echo "  - random:n333    → produced by submit_prune_screen.slurm baseline block"
                echo "  - random:b_n333  → scripts/sft/build_random_complement_subsets.py"
                echo "  - random:c_n334  → scripts/sft/build_random_complement_subsets.py"
                exit 1
            fi
            echo "Pruning $STRATEGY/$POSITION → $PRUNED_PARQUET"
            python -m sft.pruning.prune \
                --strategy "$STRATEGY" \
                --position "$POSITION" \
                --n "$N" \
                --seed 42 \
                --input data/s1K/s1k.parquet \
                --skills "$SKILLS_PATH" \
                --output "$PRUNED_PARQUET"
        else
            echo "Reusing pruned parquet $PRUNED_PARQUET"
        fi

        # Step 2: SFT-format the response (prompt + response columns).
        if [ ! -f "$SFT_PARQUET" ]; then
            python scripts/sft/prepare_s1k_sft.py \
                --input "$PRUNED_PARQUET" \
                --output "$SFT_PARQUET"
        fi

        # Step 3: SFT — paper recipe (cosine, wd 1e-4) extended to 15 epochs.
        # sft.hf handles the Hub upload at the end of training when
        # --hf-repo and --hf-subfolder are set; if either step fails the
        # subshell exits non-zero before the marker is touched.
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

        # Step 3b: verify SFT actually produced a checkpoint. srun has been
        # observed to return 0 on transient multi-node coordination failures
        # without launching anything — accelerate exits silently, OUTPUT_DIR
        # never gets created, and we'd otherwise touch the marker as if the
        # cell completed. Refuse to mark complete unless config.json exists.
        if [ ! -f "${OUTPUT_DIR}/config.json" ]; then
            echo "ERROR: ${OUTPUT_DIR}/config.json missing after SFT — silent launch failure?"
            exit 1
        fi

        # Step 3c: verify the Hub upload actually landed. sft.hf's
        # in-process upload has been observed to silently no-op on rare
        # occasions (transient auth or network glitches), leaving Hub
        # empty while local checkpoint + marker look complete — caught
        # this on skill_coverage:middle in the 15ep sweep. Hit the Hub
        # API directly so set -e propagates and the marker never gets
        # touched for a cell whose Hub upload silently failed.
        python -c "
from huggingface_hub import HfApi
files = HfApi().list_repo_files('${HF_REPO}')
prefix = '${HF_SUBFOLDER}/'
if not any(f.startswith(prefix) for f in files):
    raise SystemExit(f'Hub upload verification FAILED: no files under {prefix!r} on ${HF_REPO}')
print(f'Hub upload verified: ${HF_REPO}/${HF_SUBFOLDER}')
"

        # Step 4: durable completion marker. Only reached if SFT + Hub upload
        # both succeeded (set -e in the subshell).
        touch "$MARKER"
        echo "Marked upload complete: $MARKER"

        # Step 5: reclaim local disk. Hub copy at $HF_REPO/$HF_SUBFOLDER remains.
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
