#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1

#"/data/szs/share/Qwen2.5-7B-Instruct"
#"/data/szs/250010072/public/models/Qwen2.5-3B-Instruct"
# Environment & Config
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [ -f "${PROJECT_ROOT}/configs/project_paths.env" ]; then
    source "${PROJECT_ROOT}/configs/project_paths.env"
fi
OUTPUT_ROOT="${CAD_OUTPUT_ROOT:-"${PROJECT_ROOT}/outputs"}"
DISTILLATION_DATA_ROOT="${CAD_DISTILLATION_DATA_ROOT:-"${PROJECT_ROOT}/data/self_distillation"}"

MODEL="${CAD_MODEL_PATH:-"/data/szs/share/Qwen2.5-7B-Instruct"}"
base_name=$(basename "$MODEL")
# Set the directory containing the files
DATA_DIR="${CAD_LOGP_DATA_DIR:-"${DISTILLATION_DATA_ROOT}/agent_trajl-sft"}"

# Define the list of files to process
FILES=(
    "alfworld_train.json"
    "babyai_train.json"
    "textcraft_train.json"
    "sciworld_train.json"
)

# Loop through each file
for filename in "${FILES[@]}"; do
    FILE="$DATA_DIR/$filename"
    
    if [ ! -f "$FILE" ]; then
        echo "Warning: File $FILE not found, skipping."
        continue
    fi

    name=$(basename "$FILE" .json)
    out_dir="${OUTPUT_ROOT}/plots/logp_entropy/${base_name}_$name"
    mkdir -p "$out_dir"

    echo "Processing $name..."

    #    --limit_samples 2000 \
    #    --dataset_path "$FILE" \
    python3 "${SCRIPT_DIR}/1_logp_entropy_analyse.py" \
        --dataset_path "$FILE" \
        --model_path "$MODEL" \
        --output_dir "$out_dir" \
        --prefix "$name" \
        --max_new_tokens 256
        
    echo "Finished $name"
done
