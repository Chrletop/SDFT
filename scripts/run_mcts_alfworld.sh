#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

source "${PROJECT_ROOT}/configs/project_paths.env"

bash "${CAD_SEARCH_ROOT}/run_qwen_alfworld_random_puct.sh"
