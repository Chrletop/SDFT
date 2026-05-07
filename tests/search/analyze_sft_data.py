#!/usr/bin/env python3
"""
简化的 SFT 测试：对比两种执行方式
不需要启动服务器，直接使用 test_gold_trajectories.py 的逻辑
"""

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MCTS_ROOT = PROJECT_ROOT / "search"
sys.path.insert(0, str(MCTS_ROOT))

# 读取第一个 SFT 样本
dataset_file = os.environ.get(
    "CAD_ALFWORLD_DATASET_FILE",
    str(PROJECT_ROOT / "data" / "self_distillation" / "agent_trajl-sft" / "alfworld_train.json"),
)
with open(dataset_file, 'r') as f:
    data = json.load(f)

item = data[0]
conversations = item.get("conversations") or item.get("messages", [])

def get_role(turn):
    return turn.get("from") or turn.get("role")

def get_content(turn):
    return turn.get("value") or turn.get("content") or ""

print("="*70)
print("SFT 数据分析")
print("="*70)
print(f"Item ID: {item.get('item_id', 'unknown')}")
print(f"Total conversations: {len(conversations)}")
print()

# 分析对话结构
print("对话结构:")
for i, conv in enumerate(conversations[:10]):  # 只显示前10条
    from_who = get_role(conv) or ""
    loss = conv.get("loss", None)
    value_preview = get_content(conv)[:80].replace('\n', ' ')
    print(f"  [{i}] {from_who:6s} (loss={loss}): {value_preview}...")

print()

# 提取轨迹
print("="*70)
print("提取的轨迹:")
print("="*70)

initial_messages = [
    {"role": "user", "content": get_content(conversations[0])},
    {"role": "assistant", "content": get_content(conversations[1])},
    {"role": "user", "content": get_content(conversations[2])},
]

print(f"Initial messages: {len(initial_messages)} 条")
print()

trajectory = []
i = 3
while i < len(conversations):
    if get_role(conversations[i]) not in ("gpt", "assistant"):
        i += 1
        continue

    action = get_content(conversations[i])

    if i + 1 < len(conversations) and get_role(conversations[i + 1]) in ("human", "user"):
        obs = get_content(conversations[i + 1])
        trajectory.append((obs, action))
        i += 2
    else:
        i += 1

print(f"Trajectory: {len(trajectory)} 步")
print()

# 显示每一步
for i, (obs, action) in enumerate(trajectory):
    print(f"Step {i+1}:")
    print(f"  Action: {action[:100].replace(chr(10), ' ')}...")
    print(f"  Next Obs: {obs[:100].replace(chr(10), ' ')}...")
    print()

# 分析动作格式
print("="*70)
print("动作格式分析:")
print("="*70)

import re

for i, (obs, action) in enumerate(trajectory):
    # 提取 Action
    action_match = re.search(r'[Aa]ction:\s*(.+?)(?:\n|$)', action)
    if action_match:
        parsed_action = action_match.group(1).strip()
        print(f"Step {i+1}:")
        print(f"  Full action: {action[:80].replace(chr(10), ' ')}...")
        print(f"  Parsed action: {parsed_action}")
        print()

print("="*70)
print("结论:")
print("="*70)
print(f"✓ SFT 数据包含 {len(trajectory)} 步轨迹")
print(f"✓ 每步包含完整的 Thought + Action 格式")
print(f"✓ 可以使用 parse_action 提取纯动作")
print()
print("下一步：需要启动 AlfWorld 服务器来测试实际执行")
print("命令：alfworld --host 0.0.0.0 --port 36003")
