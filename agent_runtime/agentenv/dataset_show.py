import json
import os
from pathlib import Path
# Example result path can be provided with CAD_AGENTGYM_RESULT_FILE.
#json读取文件内容

AGENTENV_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = AGENTENV_ROOT.parents[1]
data_path = os.environ.get(
    "CAD_AGENTGYM_RESULT_FILE",
    str(PROJECT_ROOT / "outputs" / "eval_results" / "agentgym" / "SDFTv1-2-Qwen2.5-3B-Instruct" / "SDFTv1-2-Qwen2.5-3B-Instruct_alfworld_result.jsonl"),
)
with open(data_path, "r", encoding="utf-8") as f:
    data = [json.loads(line) for line in f]

print(len(data))
print(data[0].keys())

total_turn = 0
for item in data:
    conv = item['conversations']
    total_turn += len(conv)

print("Avg turn:", total_turn / len(data)//2)
