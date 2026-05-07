import sys
import json
import os
import re
import tqdm
import time
import multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

AGENTENV_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = AGENTENV_ROOT.parents[1]
sys.path.insert(0, str(AGENTENV_ROOT))
from agentenv.envs import AlfWorldTask

# Configuration
# Get from environment variables to match shell script
try:
    NUM_WORKERS = int(os.environ.get("ALFWORLD_NUM_WORKERS", 8))
    START_PORT = int(os.environ.get("ALFWORLD_START_PORT", 36003))
except ValueError:
    NUM_WORKERS = 8
    START_PORT = 36003

DISTILLATION_DATA_ROOT = Path(os.environ.get("CAD_DISTILLATION_DATA_ROOT", PROJECT_ROOT / "data" / "self_distillation"))
MAP_PATH = os.environ.get("CAD_ALFWORLD_MAPPING_FILE", str(PROJECT_ROOT / "environments" / "alfworld" / "configs" / "mappings_train.json"))
DATASET_PATH = os.environ.get("CAD_ALFWORLD_TRAJL_FILE", str(DISTILLATION_DATA_ROOT / "agent_trajl-sft" / "alfworld_train.json"))
OUTPUT_PATH = os.environ.get("CAD_ALFWORLD_REPLAY_OUTPUT", str(DISTILLATION_DATA_ROOT / "alfworld_replayed" / "alfworld_train.json"))

# Get range from environment variables
try:
    START_IDX = int(os.environ.get("START_IDX", 0))
    END_IDX = int(os.environ.get("END_IDX", 2420))
except ValueError:
    START_IDX = 0
    END_IDX = 2420

# Update output path to include range
base_name, ext = os.path.splitext(OUTPUT_PATH)
OUTPUT_PATH = f"{base_name}_{START_IDX}_{END_IDX}{ext}"


# Global variables for workers
worker_client = None
worker_mappings = None

def load_mappings(mapping_file_path=MAP_PATH):
    if not os.path.exists(mapping_file_path):
        print(f"Error: Mapping file not found at {mapping_file_path}")
        return None
    try:
        with open(mapping_file_path, 'r') as f:
            return json.load(f)
    except json.JSONDecodeError:
        print("Error: Failed to decode JSON file.")
        return None

def get_env_idx_from_string(combined_str, mappings):
    """
    解析组合字符串 (TaskType_TrialID) 并从 mapping 文件中查找对应的 index。
    """
    split_marker = "_trial_"
    if split_marker not in combined_str:
        return -1
        
    parts = combined_str.split(split_marker)
    task_type = parts[0]
    task_id = "trial_" + parts[1]
    
    if mappings is None:
        return -1

    for idx, item in enumerate(mappings):
        if item.get("task_type") == task_type and item.get("task_id") == task_id:
            return idx
            
    return -1

def get_role(turn):
    return turn.get("from") or turn.get("role")

def get_content(turn):
    return turn.get("value") or turn.get("content") or ""

def set_content(turn, value):
    if "value" in turn:
        turn["value"] = value
    else:
        turn["content"] = value

def make_item_id_from_index(index, mappings):
    if mappings is None or index < 0 or index >= len(mappings):
        return str(index)
    mapping = mappings[index]
    return f"{mapping.get('task_type', '')}_trial_{mapping.get('task_id', '')}"

def init_worker(port_queue):
    """Initialize the worker process with a client and mappings."""
    global worker_client, worker_mappings
    
    # Initialize Mappings
    worker_mappings = load_mappings()
    
    # Get a unique port for this worker
    try:
        port = port_queue.get(timeout=5)
        env_server_base = f"http://127.0.0.1:{port}"
        print(f"Worker {os.getpid()} initializing with server: {env_server_base}", flush=True)
    except Exception as e:
        print(f"Worker {os.getpid()} failed to get port: {e}", flush=True)
        worker_client = None
        return

    # Initialize Client
    env_args = {
        "env_server_base": env_server_base,
        "data_len": 200,
        "timeout": 300,
        "action_format": "react",
    }
    try:
        # Create a new client for this worker
        task = AlfWorldTask(client_args=env_args, n_clients=1)
        worker_client = task.clients[0]
    except Exception as e:
        print(f"Worker {os.getpid()} initialization failed on port {port}: {e}", flush=True)
        worker_client = None

def process_single_item(item, data_idx):
    """Process a single dataset item."""
    global worker_client, worker_mappings
    
    if worker_client is None:
        return None, False

    item_id = item.get("item_id")
    conversation_key = "conversations" if "conversations" in item else "messages"
    conversation = item.get(conversation_key, [])
    game_idx = get_env_idx_from_string(item_id, worker_mappings) if item_id else data_idx
    if not item_id:
        item_id = make_item_id_from_index(game_idx, worker_mappings)
    
    if game_idx == -1:
        # print(f"Game index not found for {item_id}")
        return None, False

    # Reset environment
    #try:
    # print(f"Worker {os.getpid()} starting item {item_id}", flush=True)
    reset_result = worker_client.reset(game=game_idx, world_type="Text")
    # observation = reset_result.get("observation", "") # Unused
    
    # Add explicit check for None observation from reset if needed, though usually reset returns dict
    if reset_result is None:
            print(f"Error: Reset failed for item {item_id}", flush=True)
            return None, False

    env_state = worker_client.observe()
    
    # Process conversation
    new_item = item.copy()
    new_conversations = [c.copy() for c in conversation]
    
    turn_num = 0
    done = False
    reward = 0.0
    for conv in new_conversations[2:]:
        turn_num += 1
        if turn_num > 30:
            return None, False
        
        role = get_role(conv)
        if role in ("human", "user"):
            set_content(conv, env_state)
        elif role in ("gpt", "assistant"):
            action = get_content(conv)
            step_output = worker_client.step(action)
            done = step_output.done
            env_state = worker_client.observe()
            reward = step_output.reward
            if done:
                break
    new_item["done"] = done
    new_item[conversation_key] = new_conversations
    if "item_id" not in new_item:
        new_item["item_id"] = item_id

    return new_item, done


def process_dataset():
    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    print(f"Loading dataset from {DATASET_PATH}...")
    with open(DATASET_PATH, "r") as f:
        data = json.load(f)
    
    # Process from index 1500 onwards
    if END_IDX > len(data):
        data_to_process = data[START_IDX:]
    else:
        data_to_process = data[START_IDX:END_IDX]
        
    print(f"Processing range [{START_IDX}:{END_IDX}]. Total items to process: {len(data_to_process)}")
    
    output_data = []
    error_count = 0
    processed_count = 0
    done_count = 0
    print(f"Starting parallel processing with {NUM_WORKERS} workers on ports {START_PORT} to {START_PORT + NUM_WORKERS - 1}...", flush=True)
    
    # Create a manager to handle the queue across processes
    m = multiprocessing.Manager()
    port_queue = m.Queue()
    port_queue.put(START_PORT)  # Only use one port
    
    # Initialize worker once in the main process
    init_worker(port_queue)
    
    print(f"Starting sequential processing...", flush=True)

    for i, item in enumerate(data_to_process):
        new_item, done = process_single_item(item, START_IDX + i)
        processed_count += 1
        
        if i % 10 == 0:
             print(f"Processed {processed_count}/{len(data_to_process)} items", flush=True)

        if new_item is not None:
            output_data.append(new_item)
        else:
            error_count += 1
        
        if done:
            done_count += 1
            
        # Save every 50 processed items
        if processed_count % 50 == 0:
            print(f"\nSaving checkpoint at {processed_count} items...", flush=True)
            with open(OUTPUT_PATH, "w") as f:
                json.dump(output_data, f, indent=4)
                    
    print(f"\nProcessing complete. Total errors: {error_count}, Total processed: {processed_count}, Total done: {done_count}", flush=True)
    print(f"Saving final results to {OUTPUT_PATH}", flush=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output_data, f, indent=4)

def test():
    """Test processing a single item."""
    global worker_client, worker_mappings

    # Initialize worker (this sets up global worker_client and worker_mappings)
    print("Initializing worker for testing...", flush=True)
    m = multiprocessing.Manager()
    port_queue = m.Queue()
    port_queue.put(START_PORT)
    init_worker(port_queue)
    
    if worker_client is None:
        print("Failed to initialize worker client.", flush=True)
        return

    # Load dataset to get a real item
    print(f"Loading dataset from {DATASET_PATH}...", flush=True)
    with open(DATASET_PATH, "r") as f:
        data = json.load(f)
    
    # Or pick from dataset
    test_index = min(12, len(data) - 1)
    item = data[test_index]
    item_id = item.get("item_id")
    conversation_key = "conversations" if "conversations" in item else "messages"
    conversation = item.get(conversation_key, [])
    #item_id = "pick_cool_then_place_in_recep-Apple-None-SinkBasin-11_trial_T20190908_234448_681050"

    print(f"Testing item_id: {item_id}", flush=True)
    
    game_idx = get_env_idx_from_string(item_id, worker_mappings) if item_id else test_index
    if not item_id:
        item_id = make_item_id_from_index(game_idx, worker_mappings)
    
    print(f"Game Index: {game_idx}", flush=True)
    
    if game_idx == -1:
        print("Error: Game index not found.", flush=True)
        return

    print("Resetting environment...", flush=True)
    reset_result = worker_client.reset(game=game_idx, world_type="Text")

    env_state = worker_client.observe()
    print(f"Observation: {env_state}", flush=True)
    output_data = []
    done = False
    reward = 0.0
    for conv in conversation[2:]:
        role = get_role(conv)
        if role in ("human", "user"):
            set_content(conv, env_state)
        elif role in ("gpt", "assistant"):
            action = get_content(conv)
            if action == "Action: put winebottle 1 in/on cabinet 1 ":
                action = "Action: put winebottle 1 in cabinet 1 "
            step_output = worker_client.step(action)
            done = step_output.done
            env_state = worker_client.observe()
            reward = step_output.reward
            if done:
                break
    output_data.append(item)
    print(f"Final done status: {done}")
    print(f"Final environment state: {env_state}")
    print(f"Final reward: {reward}")
    #保存
    test_output_path = os.environ.get("CAD_ALFWORLD_REPLAY_TEST_OUTPUT", str(PROJECT_ROOT / "outputs" / "alfworld_replay_test.json"))
    with open(test_output_path, "w") as f:
        json.dump(output_data, f, indent=4)
    

if __name__ == "__main__":
    #test()
    process_dataset()
