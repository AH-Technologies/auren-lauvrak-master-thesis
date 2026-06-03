#!/bin/bash
# GRPO training on a DSR-sub pick using a CONTROL reward (random / format /
# english) instead of the proper correctness reward. Tests the distribution-
# sharpening hypothesis.
#
# Usage:
#   PICK=dsr435_p25_pred67.1 REWARD=random sbatch ... submit_dsr_control.slurm
#   PICK=dsr435_p25_pred67.1 REWARD=format sbatch ...
#   PICK=dsr435_p25_pred67.1 REWARD=english sbatch ...
set -x

unset ROCR_VISIBLE_DEVICES

MODEL=${MODEL:-"Qwen/Qwen2.5-Math-1.5B"}
DATA_DIR=${DATA_DIR:-"./data"}
PICK=${PICK:?must set PICK}
REWARD=${REWARD:?must set REWARD (random|format|english)}

case "$REWARD" in
    random)  REWARD_FN_NAME="random_reward" ;;
    format)  REWARD_FN_NAME="format_reward" ;;
    english) REWARD_FN_NAME="english_reward" ;;
    *) echo "REWARD must be one of: random, format, english"; exit 1 ;;
esac
REWARD_FN_PATH="src/rlvr/rewards/control_rewards.py"

TRAIN_FILE="${DATA_DIR}/dsr_consensus_picks/${PICK}_r128.parquet"
if [ ! -f "${TRAIN_FILE}" ]; then
    echo "TRAIN_FILE not found: ${TRAIN_FILE}"
    ls ${DATA_DIR}/dsr_consensus_picks/*_r128.parquet 2>/dev/null
    exit 1
fi

VAL_FILE="${DATA_DIR}/math500.parquet"
VAL_BATCH_SIZE=500
EXPERIMENT_NAME="grpo_${PICK}_${REWARD}_reward"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=${TRAIN_FILE} \
    data.val_files=${VAL_FILE} \
    data.train_batch_size=128 \
    data.val_batch_size=${VAL_BATCH_SIZE} \
    data.max_prompt_length=1024 \
    data.max_response_length=3072 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=${MODEL} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=4e-6 \
    actor_rollout_ref.actor.optim.weight_decay=0.01 \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24000 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0.001 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    algorithm.use_kl_in_reward=False \
    custom_reward_function.path=${REWARD_FN_PATH} \
    custom_reward_function.name=${REWARD_FN_NAME} \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='rlvr-grokking-dsr-validation' \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.max_actor_ckpt_to_keep=-1 \
    trainer.val_before_train=True \
    trainer.test_freq=20 \
    trainer.total_epochs=2000 \
    trainer.total_training_steps=2000 \
    "$@"
