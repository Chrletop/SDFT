#!/bin/bash

# Configuration
# Path to the data file (can be .csv or .json)
# Defaulting to the latest generated JSON file if available, otherwise CSV
# You can manually set DATA_PATH to a specific file
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [ -f "${PROJECT_ROOT}/configs/project_paths.env" ]; then
    source "${PROJECT_ROOT}/configs/project_paths.env"
fi
OUTPUT_ROOT="${CAD_OUTPUT_ROOT:-"${PROJECT_ROOT}/outputs"}"

task="${CAD_PLOT_TASK:-"Qwen2.5-7B-Instruct_textcraft_train"}"
DATA_PATH="${CAD_PLOT_DATA_PATH:-"${OUTPUT_ROOT}/plots/logp_entropy/${task}/textcraft_train_full_results.json"}"
OUTPUT_DIR="${CAD_PLOT_OUTPUT_DIR:-"${OUTPUT_ROOT}/plots/${task}/plots"}"
PREFIX="$task"

echo "Plotting data from: $DATA_PATH"
echo "Output directory: $OUTPUT_DIR"

python3 "$SCRIPT_DIR/1_plot_show.py" \
    --data_path "$DATA_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --prefix "$PREFIX"

echo "Plotting finished."
