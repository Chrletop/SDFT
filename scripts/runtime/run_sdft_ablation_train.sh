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
TRAIN_FILE="${CAD_SDFT_TRAIN_FILE:-${CAD_DISTILLATION_DATA_ROOT}/agent_trajl-v4/alfworld_train.json}"
PYTHON_BIN="${CAD_PYTHON:-/data/gwy/miniconda3/envs/sdft/bin/python}"

ALPHA="${CAD_SDFT_ALPHA:-0.5}"
FULL_LOGIT_DISTILLATION="${CAD_SDFT_FULL_LOGIT:-True}"
DISTILLATION_TOPK="${CAD_SDFT_TOPK:-100}"
DISTILLATION_ADD_TAIL="${CAD_SDFT_ADD_TAIL:-True}"
DISTILLATION_TOPK_SOURCE="${CAD_SDFT_TOPK_SOURCE:-student}"
ACTION_SPLIT="${CAD_SDFT_ACTION_SPLIT:-True}"
PROMPT_TAG="${CAD_SDFT_PROMPT_TAG:-current}"

if [ "${ALPHA}" = "0" ] || [ "${ALPHA}" = "0.0" ]; then
  KL_TAG="forward"
elif [ "${ALPHA}" = "1" ] || [ "${ALPHA}" = "1.0" ]; then
  KL_TAG="reverse"
else
  KL_TAG="js"
fi

BASE_NAME="$(basename "${MODEL_PATH}")"
DISTILL_TAG="fd${FULL_LOGIT_DISTILLATION}_k${DISTILLATION_TOPK}_tail${DISTILLATION_ADD_TAIL}_src${DISTILLATION_TOPK_SOURCE}_a${ALPHA}"
RUN_NAME="SDFT_${BASE_NAME}_alfworld_${PROMPT_TAG}_${DISTILL_TAG}_${KL_TAG}_action_${ACTION_SPLIT}_$(date +%Y%m%d%H%M%S)"
OUTPUT_DIR="${CAD_CHECKPOINT_ROOT}/${RUN_NAME}"
mkdir -p "${OUTPUT_DIR}"

cp "$0" "${OUTPUT_DIR}/$(basename "$0")"

"${PYTHON_BIN}" -m accelerate.commands.launch \
  --main_process_port "${CAD_SDFT_MAIN_PROCESS_PORT:-29512}" \
  --config_file="${PROJECT_ROOT}/training/trl/accelerate_configs/zero3.yaml" \
  --num_processes="${num_processes}" \
  "${PROJECT_ROOT}/training/sdft/distill_main.py" \
  --model_name_or_path "${MODEL_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --learning_rate "${CAD_SDFT_LR:-2e-5}" \
  --num_train_epochs "${CAD_SDFT_EPOCHS:-1}" \
  --use_vllm True \
  --vllm_mode colocate \
  --vllm_tensor_parallel_size "${CAD_SDFT_VLLM_TP:-${num_processes}}" \
  --vllm_gpu_memory_utilization "${CAD_SDFT_VLLM_GPU_MEMORY:-0.5}" \
  --vllm_enable_sleep_mode True \
  --warmup_ratio "${CAD_SDFT_WARMUP_RATIO:-0.1}" \
  --lr_scheduler_type cosine \
  --logging_steps "${CAD_SDFT_LOGGING_STEPS:-1}" \
  --bf16 True \
  --fp16 False \
  --per_device_train_batch_size "${CAD_SDFT_PER_DEVICE_BATCH:-2}" \
  --gradient_accumulation_steps "${CAD_SDFT_GRAD_ACCUM:-32}" \
  --max_prompt_length "${CAD_SDFT_MAX_PROMPT_LENGTH:-8192}" \
  --max_completion_length "${CAD_SDFT_MAX_COMPLETION_LENGTH:-2048}" \
  --save_steps "${CAD_SDFT_SAVE_STEPS:-1000}" \
  --max_grad_norm "${CAD_SDFT_MAX_GRAD_NORM:-1.0}" \
  --report_to "${CAD_SDFT_REPORT_TO:-wandb}" \
  --run_name "${RUN_NAME}" \
  --log_completions False \
  --sync_ref_model True \
  --ref_model_sync_steps "${CAD_SDFT_REF_SYNC_STEPS:-1}" \
  --ref_model_mixup_alpha "${CAD_SDFT_REF_MIXUP_ALPHA:-0.01}" \
  --alpha "${ALPHA}" \
  --full_logit_distillation "${FULL_LOGIT_DISTILLATION}" \
  --distillation_topk "${DISTILLATION_TOPK}" \
  --distillation_add_tail "${DISTILLATION_ADD_TAIL}" \
  --distillation_topk_source "${DISTILLATION_TOPK_SOURCE}" \
  --vllm_importance_sampling_correction "${CAD_SDFT_TIS:-True}" \
  --num_loss_tokens_to_skip "${CAD_SDFT_SKIP_TOKENS:-3}" \
  --action_split_enabled "${ACTION_SPLIT}" \
  --train_file "${TRAIN_FILE}" \
  2>&1 | tee "${OUTPUT_DIR}/${RUN_NAME}.log"

echo "saved to ${OUTPUT_DIR}"
