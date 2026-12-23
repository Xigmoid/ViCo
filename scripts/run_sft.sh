#!/usr/bin/env bash
# Stage-1 Warmup SFT training script using ms-swift (https://github.com/modelscope/ms-swift).
#
# Prerequisites:
#   pip install ms-swift deepspeed
#   python -m vico.sft.prepare_sft --input-dir ./vico --output data/sft/swift_train.jsonl
#
# Usage:
#   MODEL_PATH=Qwen/Qwen3-VL-8B-Instruct bash scripts/run_sft.sh
#   TRAIN_TYPE=lora NPROC_PER_NODE=4 bash scripts/run_sft.sh

set -euo pipefail

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}"
DATASET_PATH="${DATASET_PATH:-data/sft/swift_train.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/vico_sft}"
TRAIN_TYPE="${TRAIN_TYPE:-full}"          # full | lora
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
DEEPSPEED_CFG="${DEEPSPEED_CFG:-zero3}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
NUM_EPOCHS="${NUM_EPOCHS:-2}"
MAX_LENGTH="${MAX_LENGTH:-32768}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"

if [ ! -f "${DATASET_PATH}" ]; then
  echo "Error: SFT dataset not found at ${DATASET_PATH}" >&2
  echo "Run: python -m vico.sft.prepare_sft --input-dir ./vico --output ${DATASET_PATH}" >&2
  exit 1
fi

NPROC_PER_NODE="${NPROC_PER_NODE}" swift sft \
  --model "${MODEL_PATH}" \
  --train_type "${TRAIN_TYPE}" \
  --dataset "${DATASET_PATH}" \
  --torch_dtype bfloat16 \
  --num_train_epochs "${NUM_EPOCHS}" \
  --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --learning_rate "${LEARNING_RATE}" \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.03 \
  --max_length "${MAX_LENGTH}" \
  --freeze_vit true \
  --freeze_aligner false \
  --freeze_llm false \
  --gradient_checkpointing true \
  --deepspeed "${DEEPSPEED_CFG}" \
  --logging_steps 5 \
  --save_steps 100 \
  --save_total_limit 2 \
  --output_dir "${OUTPUT_DIR}" \
  "$@"
