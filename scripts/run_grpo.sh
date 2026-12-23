#!/usr/bin/env bash
# Run ViCo Stage-2 RL (GRPO via verl + custom AgentLoop "vico_agent").
#
# Usage:
#   MODEL_PATH=/path/to/Qwen3.5-4B bash scripts/run_grpo.sh [extra hydra overrides...]
#
# Prerequisites: RL environment (verl with verl.experimental.agent_loop, vLLM,
# torch, transformers, opencv-python, matplotlib, pandas/pyarrow) and the
# parquet files built by `python -m vico.rl.prepare_data` under data/rl/.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/rl}"
CKPT_DIR="${CKPT_DIR:-$REPO_ROOT/outputs/checkpoints/vico_rl}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-4B}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

export VICO_WORKDIR_ROOT="${VICO_WORKDIR_ROOT:-$REPO_ROOT/outputs/rl_workspaces}"
export VICO_JUDGE_LOG_DIR="${VICO_JUDGE_LOG_DIR:-$REPO_ROOT/outputs/rl_val_judge}"
export VERL_FILE_LOGGER_PATH="${VERL_FILE_LOGGER_PATH:-$REPO_ROOT/outputs/rl_metrics.jsonl}"
mkdir -p "$CKPT_DIR" "$VICO_WORKDIR_ROOT" "$VICO_JUDGE_LOG_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
N_GPUS=$(python -c "print(len('$CUDA_VISIBLE_DEVICES'.split(',')))")

export VICO_MAX_TURNS="${VICO_MAX_TURNS:-3}"
export VICO_PER_TURN_MAX_TOKENS="${VICO_PER_TURN_MAX_TOKENS:-2048}"
export VICO_EXEC_TIMEOUT="${VICO_EXEC_TIMEOUT:-60}"
export VICO_FEEDBACK_IMAGE="${VICO_FEEDBACK_IMAGE:-1}"
export VICO_SHOW_SIM_IN_OBS="${VICO_SHOW_SIM_IN_OBS:-1}"
export VICO_FORMAT_SCORE="${VICO_FORMAT_SCORE:-0.2}"
export VICO_SIM_SCORE="${VICO_SIM_SCORE:-0.8}"
export VICO_SIM_EMB_W="${VICO_SIM_EMB_W:-0.5}"
export VICO_SIM_SSIM_W="${VICO_SIM_SSIM_W:-0.5}"
export VICO_INK_GUARD="${VICO_INK_GUARD:-1.0}"
export VICO_EMB_FLOOR="${VICO_EMB_FLOOR:-0.69}"
export VICO_MAX_IMAGE_PIXELS="${VICO_MAX_IMAGE_PIXELS:-1400000}"
export VICO_EXEC_PENALTY="${VICO_EXEC_PENALTY:-0.0}"
export VICO_SIM_BACKEND="${VICO_SIM_BACKEND:-dinov2}"
export VICO_SIM_MODEL_PATH="${VICO_SIM_MODEL_PATH:-facebook/dinov2-base}"
export VICO_SIM_DEVICE="${VICO_SIM_DEVICE:-cpu}"

# Optional LLM Judge for validation (observability only, disabled by default)
export VICO_JUDGE_ENABLE="${VICO_JUDGE_ENABLE:-0}"
export VICO_JUDGE_BASE_URL="${VICO_JUDGE_BASE_URL:-http://127.0.0.1:8777/v1}"
export VICO_JUDGE_MODEL="${VICO_JUDGE_MODEL:-qwen3-vl-32b}"
export VICO_JUDGE_VAL_ONLY="${VICO_JUDGE_VAL_ONLY:-1}"

export RAY_DEDUP_LOGS=0
export NCCL_DEBUG=WARN

python -m verl.trainer.main_ppo \
    data.train_files="$DATA_DIR/vico_train.parquet" \
    data.val_files="$DATA_DIR/vico_val.parquet" \
    data.train_batch_size=32 \
    data.return_raw_chat=false \
    data.max_prompt_length=16384 \
    data.max_response_length=16384 \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    algorithm.adv_estimator=grpo \
    +algorithm.filter_groups.enable=True \
    +algorithm.filter_groups.metric=score \
    +algorithm.filter_groups.max_num_gen_batches=4 \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.model.fused_kernel_options.impl_backend=torch \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.entropy_coeff=0.005 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.prompt_length=16384 \
    actor_rollout_ref.rollout.response_length=16384 \
    actor_rollout_ref.rollout.max_model_len=32768 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=3 \
    actor_rollout_ref.rollout.enable_prefix_caching=False \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.agent.default_agent_loop=vico_agent \
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$REPO_ROOT/vico/rl/agent_loop.yaml" \
    actor_rollout_ref.rollout.agent.num_workers=16 \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.total_epochs=2 \
    trainer.total_training_steps=150 \
    trainer.save_freq=50 \
    trainer.test_freq=50 \
    trainer.val_before_train=false \
    trainer.project_name=vico-rl \
    trainer.experiment_name=vico-grpo \
    trainer.default_local_dir="$CKPT_DIR" \
    trainer.logger='[console,file]' \
    "$@"
