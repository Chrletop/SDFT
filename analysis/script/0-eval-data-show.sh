#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [ -f "${PROJECT_ROOT}/configs/project_paths.env" ]; then
      source "${PROJECT_ROOT}/configs/project_paths.env"
fi

python "${SCRIPT_DIR}/0-eval-data-show.py" \
      --input_path "${CAD_AGENTGYM_RESULT_DIR:-"${PROJECT_ROOT}/outputs/eval_results/agentgym"}" \
      --output_csv "${CAD_CSV_REPORT_DIR:-"${PROJECT_ROOT}/outputs/csv_reports"}"
