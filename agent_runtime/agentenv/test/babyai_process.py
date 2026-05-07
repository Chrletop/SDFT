import sys
import json
import re
import json
import os
from pathlib import Path

AGENTENV_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = AGENTENV_ROOT.parents[1]
sys.path.insert(0, str(AGENTENV_ROOT))
from agentenv.envs import BabyAITask

#babyai --host 0.0.0.0 --port 36003
# Configuration matching run_alfworld_eval.sh
ENV_SERVER_BASE = "http://127.0.0.1:36003"
# Define environment arguments as expected by BabyAITask/BabyAIEnvClient
env_args = {
    "env_server_base": ENV_SERVER_BASE,
    "data_len": 200,  # Default value, required by constructor but not critical for single reset
    "timeout": 300,
    "action_format": "react",
}
task = BabyAITask(client_args=env_args, n_clients=1)
client = task.clients[0]
    

def test():
    game_idx = "babyai_0"
    game_idx = int(game_idx.split("_")[-1]) 
    print(f"Targeting Game Index: {game_idx}")
    print(f"Connecting to AlfWorld server at {ENV_SERVER_BASE}...")
    reset_result = client.reset(data_idx=game_idx)
    print("\n" + "="*20 + " Reset Result " + "="*20)
    observation = reset_result.get("observation", "")
    available_actions = reset_result.get("available_actions", [])
    print("\n--- Observation ---")
    print(observation)
    print("\n" + "="*20 + " Test End " + "="*20)

import tqdm

def process_dataset():
    distillation_data_root = Path(os.environ.get("CAD_DISTILLATION_DATA_ROOT", PROJECT_ROOT / "data" / "self_distillation"))
    dataset_path = os.environ.get("CAD_BABYAI_TRAJL_FILE", str(distillation_data_root / "agent_trajl-sft" / "babyai_train.json"))
    
    output_data = []
    error_count = 0
    with open(dataset_path, "r") as f:
        data = json.load(f)
        pattern = r'-(\d+)_trial'

        for item in tqdm.tqdm(data):
            try:
                item_id = item["item_id"]
                conversation = item["conversations"]
                game_idx = int(item_id.split("_")[-1]) 
                print(f"item_id: {item_id}, game_idx: {game_idx}")
                
                reset_result = client.reset(data_idx=game_idx)
                observation = reset_result.get("observation", "")
                env_state = client.observe()
            except:
                error_count += 1
                continue
            for conv in conversation[2:]:
                role = conv["from"]
                if role == "human":
                    state = conv["value"]
                    conv["value"] = env_state
                elif role == "gpt":
                    action = conv["value"]
                    step_output = client.step(action)
                    origin_state = step_output.state
                    done = step_output.done
                    if done:
                        error_count += 1
                        break
                    env_state = client.observe()
            output_data.append(item)
 
    print(f"error_count: {error_count}/{len(data)}")
    #将修改后的数据保存回文件
    output_path = os.environ.get("CAD_BABYAI_REPLAY_OUTPUT", str(distillation_data_root / "babyai_replayed" / "babyai_train.json"))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=4)
            
if __name__ == "__main__":
    test()
    process_dataset()











        
        
