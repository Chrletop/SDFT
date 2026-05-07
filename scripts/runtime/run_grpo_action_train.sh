#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"
source "${PROJECT_ROOT}/configs/project_paths.env"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export NUM_GPU="${NUM_GPU:-4}"
export num_processes="${num_processes:-4}"
export VLLM_SKIP_P2P_CHECK="${VLLM_SKIP_P2P_CHECK:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_PROJECT="${WANDB_PROJECT:-Agent-Distillation}"
export PYTHONPATH="${PROJECT_ROOT}/training${PYTHONPATH:+:${PYTHONPATH}}"

MODEL_PATH="${CAD_MODEL_PATH:-/data/zyc/models/Qwen2.5-3B-Instruct}"
TRAIN_FILE="${CAD_GRPO_TRAIN_FILE:-${CAD_DISTILLATION_DATA_ROOT}/agent_trajl-v4/alfworld_train.json}"
REWARD_MODE="${CAD_GRPO_REWARD_MODE:-shaped}"
PYTHON_BIN="${CAD_PYTHON:-/data/gwy/miniconda3/envs/sdft/bin/python}"
MAX_TRAIN_SAMPLES="${CAD_GRPO_MAX_TRAIN_SAMPLES:-}"

BASE_NAME="$(basename "${MODEL_PATH}")"
RUN_NAME="GRPO_${BASE_NAME}_alfworld_action_${REWARD_MODE}_$(date +%Y%m%d%H%M%S)"
OUTPUT_DIR="${CAD_CHECKPOINT_ROOT}/${RUN_NAME}"
mkdir -p "${OUTPUT_DIR}"

EXTRA_ARGS=()
if [ -n "${MAX_TRAIN_SAMPLES}" ]; then
  EXTRA_ARGS+=(--max_train_samples "${MAX_TRAIN_SAMPLES}")
fi

"${PYTHON_BIN}" -m accelerate.commands.launch \
  --main_process_port "${CAD_GRPO_MAIN_PROCESS_PORT:-29522}" \
  --config_file="${PROJECT_ROOT}/training/trl/accelerate_configs/zero3.yaml" \
  --num_processes="${num_processes}" \
  "${PROJECT_ROOT}/training/grpo/grpo_action_main.py" \
  --model_name_or_path "${MODEL_PATH}" \
  --train_file "${TRAIN_FILE}" \
  --reward_mode "${REWARD_MODE}" \
  "${EXTRA_ARGS[@]}" \
  --output_dir "${OUTPUT_DIR}" \
  --learning_rate "${CAD_GRPO_LR:-1e-6}" \
  --num_train_epochs "${CAD_GRPO_EPOCHS:-1}" \
  --use_vllm True \
  --vllm_mode colocate \
  --vllm_tensor_parallel_size "${CAD_GRPO_VLLM_TP:-${num_processes}}" \
  --vllm_gpu_memory_utilization "${CAD_GRPO_VLLM_GPU_MEMORY:-0.35}" \
  --vllm_enable_sleep_mode True \
  --temperature "${CAD_GRPO_TEMPERATURE:-0.7}" \
  --top_p "${CAD_GRPO_TOP_P:-0.95}" \
  --num_generations "${CAD_GRPO_NUM_GENERATIONS:-4}" \
  --max_prompt_length "${CAD_GRPO_MAX_PROMPT_LENGTH:-8192}" \
  --max_completion_length "${CAD_GRPO_MAX_COMPLETION_LENGTH:-256}" \
  --per_device_train_batch_size "${CAD_GRPO_PER_DEVICE_BATCH:-1}" \
  --gradient_accumulation_steps "${CAD_GRPO_GRAD_ACCUM:-8}" \
  --logging_steps "${CAD_GRPO_LOGGING_STEPS:-1}" \
  --save_steps "${CAD_GRPO_SAVE_STEPS:-500}" \
  --bf16 True \
  --fp16 False \
  --report_to "${CAD_GRPO_REPORT_TO:-wandb}" \
  --run_name "${RUN_NAME}" \
  --remove_unused_columns False \
  2>&1 | tee "${OUTPUT_DIR}/${RUN_NAME}.log"

echo "saved to ${OUTPUT_DIR}"
