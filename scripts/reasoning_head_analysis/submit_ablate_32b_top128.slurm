#!/bin/bash
#SBATCH --job-name=abl-32b-top128
#SBATCH --account=nn12068k
#SBATCH --partition=accel
#SBATCH --qos=devel
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-task=2
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/abl_32b_top128_%j.log
#SBATCH --error=logs/abl_32b_top128_%j.err

# AIR-style top-5% (top-128) ablation comparison.

set -e

PROJECT_DIR=/cluster/projects/nn12068k/haaklau/llm-training-experiments
cd "$PROJECT_DIR"
mkdir -p logs

module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
source "$PROJECT_DIR/venv/bin/activate"

if [ -f "$PROJECT_DIR/.env" ]; then set -a; source "$PROJECT_DIR/.env"; set +a; fi
export HF_HOME=${HF_HOME:-/cluster/projects/nn12068k/haaklau/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PROJECT_DIR/src:$PYTHONPATH"
export VLLM_USE_V1=1
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
unset ROCR_VISIBLE_DEVICES

chmod +x "$PROJECT_DIR/scripts/reasoning_head_analysis/run_ablate_32b_top128_shard.sh"

echo "==========================================="
echo "Job ID:   $SLURM_JOB_ID"
echo "Nodelist: $SLURM_NODELIST"
echo "Ntasks:   $SLURM_NTASKS"
echo "==========================================="

srun --kill-on-bad-exit=1 \
    --export=ALL,N_SHARDS=$SLURM_NTASKS \
    bash -c 'SHARD_IDX=$SLURM_PROCID exec scripts/reasoning_head_analysis/run_ablate_32b_top128_shard.sh' \
    > "logs/abl_32b_top128_${SLURM_JOB_ID}_inner.log" 2>&1

echo "All shards completed."
