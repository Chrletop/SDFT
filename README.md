# Critical Agent Distillation

这是一个面向多步 Agent 任务的训练、蒸馏、搜索和测评工程，当前主要关注 ALFWorld 场景下的 SFT、SDFT/KL 蒸馏、GRPO 动作匹配训练，以及 AgentGym 风格的环境交互测评。

工程整合了三个方向：

- `agent_runtime`：AgentEnv runtime 和 AgentGym 风格测评入口。
- `environments`：ALFWorld、BabyAI、SciWorld、WebShop 等环境服务。
- `search`：LLM-MCTS 搜索与专家轨迹采样，当前主要用于 ALFWorld。
- `training`：SFT、SDFT/KL 蒸馏、GRPO 训练代码。
- `data/self_distillation`：蒸馏数据和轨迹处理数据，默认不上传到 GitHub。

## 目录结构

```text
critical_agent_distillation/
├── configs/
│   └── project_paths.env             # 项目路径配置
├── agent_runtime/
│   └── agentenv/                     # 测评 runtime 和 base_eval.py
├── environments/                     # 环境服务
│   └── alfworld/
├── search/                           # MCTS 搜索与轨迹采样
├── training/
│   ├── sft/                          # 多轮 SFT
│   ├── sdft/                         # SDFT / KL 蒸馏
│   ├── grpo/                         # GRPO 动作匹配训练
│   └── trl/                          # 项目内置 TRL
├── data/
│   ├── agent_eval/                   # 测评数据，本仓库默认忽略
│   └── self_distillation/            # 训练数据，本仓库默认忽略
├── outputs/                          # checkpoint、eval、日志，本仓库默认忽略
├── scripts/
│   ├── run_agentgym_eval.sh
│   ├── run_mcts_alfworld.sh
│   ├── run_sdft_train.sh
│   ├── run_sft_train.sh
│   └── runtime/
└── docs/
    ├── feishu_train_eval_workflow.md # 训练与测评流程文档
    └── github_release_checklist.md   # 发布前检查清单
```

## 基本数据流

```text
环境服务 + AgentEnv runtime
        |
        v
LLM-MCTS 搜索 / 专家轨迹采样
        |
        v
SFT 多轮轨迹训练
        |
        v
SDFT / KL 蒸馏 或 GRPO 动作匹配训练
        |
        v
AgentGym / ALFWorld 交互式测评
```

## 路径配置

大多数脚本会从项目根目录自动解析路径，也可以通过环境变量覆盖。推荐先加载默认配置：

```bash
source configs/project_paths.env
```

常用变量：

| 变量 | 说明 |
|---|---|
| `CAD_AGENTENV_ROOT` | AgentEnv runtime 路径 |
| `CAD_ENVIRONMENTS_ROOT` | 环境服务路径 |
| `CAD_SEARCH_ROOT` | MCTS/search 路径 |
| `CAD_TRAINING_ROOT` | 训练代码路径 |
| `CAD_DISTILLATION_DATA_ROOT` | 蒸馏数据根目录 |
| `CAD_MODEL_PATH` | base model 或 checkpoint 路径 |
| `CAD_OUTPUT_ROOT` | 输出根目录 |
| `CAD_CHECKPOINT_ROOT` | checkpoint 输出目录 |

## ALFWorld 测评

推荐入口：

```bash
scripts/runtime/run_single_alfworld_eval.sh
```

示例：

```bash
cd /data/zyc/critical_agent_distillation

CAD_EVAL_MODEL_PATH=/data/zyc/models/Qwen2.5-3B-Instruct \
CAD_EVAL_RUN_ID=base_qwen25_3b_action_aligned \
CAD_EVAL_OUT_ROOT=/data/zyc/critical_agent_distillation/outputs/eval_results/agentenv_official_alfworld_action_aligned \
CAD_EVAL_GPU=0 \
CAD_EVAL_PORT=36021 \
CAD_EVAL_TEMPERATURE=0.0 \
CAD_EVAL_ACTION_FORMAT=react \
bash scripts/runtime/run_single_alfworld_eval.sh
```

输出位置：

```text
outputs/eval_results/<eval_group>/<run_id>/
├── <run_id>_result.jsonl
└── eval.log
```

`eval.log` 末尾会包含最终成功率：

```text
Final Score: ...
Final Success: ...
```

## SFT 训练

SFT 使用多轮 `messages` 格式轨迹数据：

```text
data/self_distillation/agent_trajl-sft/
```

启动命令：

```bash
cd /data/zyc/critical_agent_distillation

CUDA_VISIBLE_DEVICES=0,1,2,3 \
num_processes=4 \
CAD_MODEL_PATH=/data/zyc/models/Qwen2.5-3B-Instruct \
CAD_SFT_DATASET_PATH=/data/zyc/critical_agent_distillation/data/self_distillation/agent_trajl-sft \
bash training/sft/sft_train.sh
```

主要入口：

```text
training/sft/sft_train.sh
training/sft/sft_main.py
```

## SDFT / KL 蒸馏训练

主要入口：

```text
training/sdft/distill_train.sh
training/sdft/distill_main.py
training/sdft/distil_trainer.py
```

单步 ALFWorld SDFT 通常使用：

```text
data/self_distillation/agent_trajl-v4-official_sdft/alfworld_train.json
```

三种 KL 通过 `alpha` 区分：

| 算法 | `alpha` |
|---|---:|
| forward KL | `0.0` |
| JS KL | `0.5` |
| reverse KL | `1.0` |

关键参数包括：

- `full_logit_distillation=True`
- `distillation_topk=100`
- `distillation_add_tail=True`
- `distillation_topk_source=student`
- `action_split_enabled=True`

详细命令和参数解释见：

```text
docs/feishu_train_eval_workflow.md
```

## GRPO 动作匹配训练

主要入口：

```text
scripts/runtime/run_grpo_action_train.sh
training/grpo/grpo_action_main.py
training/grpo/action_match_reward.py
```

示例：

```bash
cd /data/zyc/critical_agent_distillation

CUDA_VISIBLE_DEVICES=0,1 \
num_processes=2 \
CAD_MODEL_PATH=/data/zyc/models/Qwen2.5-3B-Instruct \
CAD_GRPO_TRAIN_FILE=/data/zyc/critical_agent_distillation/data/self_distillation/agent_trajl-v4/alfworld_train.json \
CAD_GRPO_REWARD_MODE=shaped \
CAD_GRPO_MAX_TRAIN_SAMPLES=1024 \
CAD_GRPO_LR=1e-6 \
CAD_GRPO_EPOCHS=1 \
WANDB_MODE=online \
bash scripts/runtime/run_grpo_action_train.sh
```

## 当前实验结论摘要

在 ALFWorld action-aligned 测评中，当前观察到：

- JS KL 在三种 KL 中最稳，但提升较小。
- forward KL 更容易出现隐式知识过度注入和状态幻觉。
- reverse KL 更容易破坏 `Thought/Action` 输出格式。
- KL 蒸馏能降低动作越界和重复动作，但没有解决 clean/cool/heat 这类 transformation bottleneck。
- 单步/offline SDFT 更像是在学习局部 action policy，不足以稳定提升完整多步任务成功率。

更完整的实验记录和图表见：

```text
docs/feishu_train_eval_workflow.md
```

## 安全与发布说明

本仓库默认忽略大数据、模型权重、训练输出和日志：

```text
data/self_distillation/
data/agent_eval/
outputs/
checkpoints/
models/
wandb/
```

请不要提交：

- W&B API key
- OpenRouter/OpenAI/HuggingFace API key
- 服务器密码
- 私有模型权重
- 大规模训练数据

需要 API key 的脚本应通过环境变量读取，例如：

```bash
export OPENROUTER_API_KEY=...
export WANDB_API_KEY=...
```

发布前检查清单见：

```text
docs/github_release_checklist.md
```
