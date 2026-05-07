export VLLM_USE_MODELSCOPE=0
export CUDA_VISIBLE_DEVICES=2,3
export VLLM_WORKER_MULTIPROC_METHOD=spawn

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
AGENTENV_ROOT="$(cd "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
PROJECT_ROOT="$(cd "${AGENTENV_ROOT}/../.." &>/dev/null && pwd)"
if [ -f "${PROJECT_ROOT}/configs/project_paths.env" ]; then
    source "${PROJECT_ROOT}/configs/project_paths.env"
fi
OUTPUT_ROOT="${CAD_OUTPUT_ROOT:-"${PROJECT_ROOT}/outputs"}"

cd "${CAD_ENVIRONMENTS_ROOT:-"${PROJECT_ROOT}/environments"}/alfworld"
nohup alfworld --host 0.0.0.0 --port 36001 > alfworld_server.log 2>&1 &
ALFWORLD_PID=$!
echo "Alfworld 已启动，PID: $ALFWORLD_PID"
sleep 10
cd "${AGENTENV_ROOT}"

cleanup() {
    if [ -n "$ALFWORLD_PID" ]; then
        echo "正在关闭 Alfworld (PID: $ALFWORLD_PID)..."
        kill $ALFWORLD_PID
    fi
}
trap cleanup EXIT

seed="42"

#/data/public/model/Qwen2.5-7B-Instruct
#/data3/public/model/Qwen2.5-3B-Instruct
#/data3/public/model/Qwen2.5-14B-Instruct
model_path="${CAD_MODEL_PATH:-"/data3/public/model/Qwen2.5-3B-Instruct"}"
base_name="Qwen2.5-3B-Instruct"

inference_file="${CAD_ALFWORLD_EVAL_FILE:-"${PROJECT_ROOT}/data/agent_eval/alfworld_test.json"}"

mkdir -p "${OUTPUT_ROOT}/eval_results/agentgym/${base_name}_alfworld"
output_file="${OUTPUT_ROOT}/eval_results/agentgym/${base_name}_alfworld/${base_name}_alfworld_result.jsonl"

chat_template="chatml"
action_format="react"

# environment parameters
task_name="alfworld"
max_round="10"
env_server_base="http://127.0.0.1:36001"

python -u base_eval.py \
        --model_path "${model_path}" \
        --inference_file "${inference_file}" \
        --output_file "${output_file}" \
        --task_name "${task_name}" \
        --seed "${seed}" \
        --max_round "${max_round}" \
        --env_server_base "${env_server_base}" \
        --chat_template "${chat_template}" \
        --action_format "${action_format}" \
        --use_vllm
