#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [ -f "${PROJECT_ROOT}/configs/project_paths.env" ]; then
  source "${PROJECT_ROOT}/configs/project_paths.env"
fi
OUTPUT_ROOT="${CAD_OUTPUT_ROOT:-"${PROJECT_ROOT}/outputs"}"
DISTILLATION_DATA_ROOT="${CAD_DISTILLATION_DATA_ROOT:-"${PROJECT_ROOT}/data/self_distillation"}"

DATASET_PATH="${1:-"${DISTILLATION_DATA_ROOT}/agent_trajl-sft/babyai_train.json"}"
MODEL_PATH="${2:-"${CAD_MODEL_PATH:-"/data/szs/250010072/public/models/Qwen2.5-3B-Instruct"}"}"
OUTPUT_DIR="${3:-"${OUTPUT_ROOT}/plots/sft_logp_filter"}"
PREFIX="${4:-babyai_train}"


python "$SCRIPT_DIR/1_sft_logp_filter.py" \
  --dataset_path "$DATASET_PATH" \
  --model_path "$MODEL_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --prefix "$PREFIX"













