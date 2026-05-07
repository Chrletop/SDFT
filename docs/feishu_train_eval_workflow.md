# Critical Agent Distillation 训练与测评流程说明

> 适用项目路径：`/data/zyc/critical_agent_distillation`  
> 本文档按飞书文档导入 Markdown 的格式整理，重点说明当前工程如何测评模型、如何训练 SFT/SDFT/GRPO，以及实验结果如何落盘。

## 1. 项目结构

```text
critical_agent_distillation/
├── agent_runtime/agentenv/          # AgentGym 风格 eval runtime，核心入口 base_eval.py
├── environments/alfworld/           # ALFWorld 环境服务
├── training/
│   ├── sft/                         # 多轮 trajectory SFT
│   ├── sdft/                        # SDFT / KL 蒸馏训练
│   ├── grpo/                        # GRPO 动作匹配训练
│   └── trl/                         # 项目内置 TRL
├── data/
│   ├── agent_eval/                  # eval 数据，例如 alfworld_test.json
│   └── self_distillation/           # 训练数据
├── scripts/runtime/                 # 实验运行脚本
├── outputs/
│   ├── checkpoints/                 # 训练得到的模型
│   ├── eval_results/                # 测评结果
│   ├── logs/                        # 训练/环境日志
│   └── analysis/                    # 分析 CSV/图
└── configs/project_paths.env        # 默认路径配置
```

## 2. 数据格式

### 2.1 多轮 SFT 数据

路径：

```text
data/self_distillation/agent_trajl-sft/alfworld_train.json
data/self_distillation/agent_trajl-sft/train_data.json
```

格式是一条样本保留完整 trajectory：

```json
{
  "data_source": "alfworld",
  "messages": [
    {"role": "user", "content": "system/task instruction"},
    {"role": "assistant", "content": "OK..."},
    {"role": "user", "content": "observation + task + AVAILABLE ACTIONS"},
    {"role": "assistant", "content": "Thought: ...\nAction: ..."},
    {"role": "user", "content": "next observation"},
    {"role": "assistant", "content": "Action: ..."}
  ],
  "num_turns": 10
}
```

当前检查结果：

| 文件 | 样本数 | 平均 message 数 | 平均 assistant turn |
|---|---:|---:|---:|
| `agent_trajl-sft/alfworld_train.json` | 2420 | 23.76 | 11.88 |
| `agent_trajl-sft/train_data.json` | 5724 | 14.82 | 7.41 |

注意：部分 assistant turn 只有 `Action: ...`，不一定都有完整 `Thought + Action`。

### 2.2 单步 SDFT 数据

路径：

```text
data/self_distillation/agent_trajl-v4/alfworld_train.json
data/self_distillation/agent_trajl-v4-official_sdft/alfworld_train.json
```

格式是将多轮轨迹拆成单步：

```json
{
  "prompt": [{"role": "user", "content": "current state"}],
  "teacher_prompt": [{"role": "user", "content": "current state + teacher demo"}],
  "response": "Thought: ...\nAction: ...",
  "golden_action": "Action: ...",
  "idx": 0,
  "item_idx": 1
}
```

其中 `agent_trajl-v4-official_sdft` 是 official SDFT 风格 teacher prompt 版本。

## 3. ALFWorld 测评流程

### 3.1 测评入口

当前推荐使用：

```bash
scripts/runtime/run_single_alfworld_eval.sh
```

该脚本会完成：

1. 启动 ALFWorld server。
2. 设置 `PYTHONPATH` 指向 `agent_runtime/agentenv`。
3. 调用 `agent_runtime/agentenv/base_eval.py`。
4. 使用 vLLM 推理模型。
5. 将结果写入 `outputs/eval_results/...`。

### 3.2 单模型测评命令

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

关键参数：

| 变量 | 作用 | 推荐值 |
|---|---|---|
| `CAD_EVAL_MODEL_PATH` | 待测模型路径 | base 或 checkpoint |
| `CAD_EVAL_RUN_ID` | 本次 eval 名称 | 自定义 |
| `CAD_EVAL_OUT_ROOT` | 结果根目录 | `outputs/eval_results/...` |
| `CAD_EVAL_GPU` | 使用哪张卡 eval | 空闲 GPU |
| `CAD_EVAL_PORT` | ALFWorld server 端口 | 避免冲突 |
| `CAD_EVAL_TEMPERATURE` | 推理温度 | `0.0` |
| `CAD_EVAL_ACTION_FORMAT` | 输出解析格式 | `react` |
| `CAD_EVAL_MAX_ROUND` | 最大交互轮数 | `30` |

### 3.3 测评输出

每次测评输出目录：

```text
outputs/eval_results/<eval_group>/<run_id>/
├── <run_id>_result.jsonl
└── eval.log
```

`result.jsonl` 每行是一条 episode：

```json
{
  "item_id": "alfworld_xxxx",
  "success": 0,
  "reward": 0.0,
  "conversations": [...]
}
```

最终分数在 `eval.log` 末尾：

```text
Final Score: 0.1850 ± 0.0000
Final Success: 0.1850 ± 0.0000
```

## 4. SFT 训练流程

### 4.1 数据

默认使用多轮 messages 数据：

```text
data/self_distillation/agent_trajl-sft/
```

### 4.2 启动命令

```bash
cd /data/zyc/critical_agent_distillation

CUDA_VISIBLE_DEVICES=0,1,2,3 \
num_processes=4 \
CAD_MODEL_PATH=/data/zyc/models/Qwen2.5-3B-Instruct \
CAD_SFT_DATASET_PATH=/data/zyc/critical_agent_distillation/data/self_distillation/agent_trajl-sft \
bash training/sft/sft_train.sh
```

脚本入口：

```text
training/sft/sft_train.sh
training/sft/sft_main.py
```

核心设置：

| 参数 | 当前脚本默认 |
|---|---|
| epoch | 3 |
| max_seq_length | 8192 |
| per_device_train_batch_size | 8 |
| gradient_accumulation_steps | 4 |
| assistant_only_loss | True |
| loss_type | nll |
| packing | enabled |
| learning_rate | 2e-5 |
| scheduler | cosine |

输出：

```text
outputs/checkpoints/SFT_<BaseModelName>/
```

## 5. SDFT / KL 蒸馏训练流程

### 5.1 训练入口

```text
training/sdft/distill_train.sh
training/sdft/distill_main.py
training/sdft/distil_trainer.py
training/sdft/distil_config.py
```

### 5.2 推荐单步 ALFWorld SDFT 命令

```bash
cd /data/zyc/critical_agent_distillation

CUDA_VISIBLE_DEVICES=0,1 \
num_processes=2 \
CAD_MODEL_PATH=/data/zyc/models/Qwen2.5-3B-Instruct \
CAD_SDFT_TRAIN_FILE=/data/zyc/critical_agent_distillation/data/self_distillation/agent_trajl-v4-official_sdft/alfworld_train.json \
WANDB_MODE=online \
python3 -m accelerate.commands.launch \
  --main_process_port 29502 \
  --config_file training/trl/accelerate_configs/zero3.yaml \
  --num_processes 2 \
  training/sdft/distill_main.py \
  --model_name_or_path /data/zyc/models/Qwen2.5-3B-Instruct \
  --output_dir outputs/checkpoints/SDFT_Qwen2.5-3B-Instruct_alfworld_js \
  --learning_rate 5e-6 \
  --num_train_epochs 1 \
  --use_vllm True \
  --vllm_mode colocate \
  --vllm_tensor_parallel_size 2 \
  --vllm_gpu_memory_utilization 0.22 \
  --vllm_enable_sleep_mode True \
  --warmup_ratio 0.1 \
  --lr_scheduler_type cosine \
  --logging_steps 1 \
  --bf16 True \
  --fp16 False \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --max_prompt_length 8192 \
  --max_completion_length 2048 \
  --save_only_model True \
  --save_steps 1000 \
  --report_to wandb \
  --run_name SDFT_Qwen2.5-3B-Instruct_alfworld_js \
  --alpha 0.5 \
  --full_logit_distillation True \
  --distillation_topk 100 \
  --distillation_add_tail True \
  --distillation_topk_source student \
  --vllm_importance_sampling_correction True \
  --num_loss_tokens_to_skip 3 \
  --action_split_enabled True \
  --train_file /data/zyc/critical_agent_distillation/data/self_distillation/agent_trajl-v4-official_sdft/alfworld_train.json
```

### 5.3 三种 KL 对应 alpha

当前实现里用 `alpha` 控制 KL 方向：

| 算法 | `alpha` | 说明 |
|---|---:|---|
| forward KL | `0.0` | 更覆盖 teacher 分布 |
| JS KL | `0.5` | 折中，当前最稳 |
| reverse KL | `1.0` | 更 mode-seeking |

其他关键参数：

| 参数 | 作用 | 当前推荐 |
|---|---|---|
| `full_logit_distillation` | 使用完整 logits 蒸馏 | `True` |
| `distillation_topk` | top-k 截断 | `100` |
| `distillation_add_tail` | 保留 tail mass | `True` |
| `distillation_topk_source` | top-k 来源 | `student` |
| `action_split_enabled` | action 分段统计/训练 | `True` |
| `max_completion_length` | 最大生成长度 | `2048` |
| `vllm_gpu_memory_utilization` | vLLM 显存占比 | `0.22` 起步 |

### 5.4 训练后接测评

```bash
CAD_EVAL_MODEL_PATH=/data/zyc/critical_agent_distillation/outputs/checkpoints/<checkpoint_dir> \
CAD_EVAL_RUN_ID=<run_id> \
CAD_EVAL_OUT_ROOT=/data/zyc/critical_agent_distillation/outputs/eval_results/agentenv_official_alfworld_action_aligned_kl \
CAD_EVAL_GPU=0 \
CAD_EVAL_PORT=36144 \
CAD_EVAL_TEMPERATURE=0.0 \
bash scripts/runtime/run_single_alfworld_eval.sh
```

## 6. GRPO 训练流程

### 6.1 训练入口

```text
scripts/runtime/run_grpo_action_train.sh
training/grpo/grpo_action_main.py
training/grpo/action_match_reward.py
```

`action_match_reward.py` 中实现动作匹配奖励，主要用于比较 GRPO 和 SDFT 的差异。

### 6.2 启动命令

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
CAD_GRPO_NUM_GENERATIONS=4 \
CAD_GRPO_MAX_COMPLETION_LENGTH=256 \
CAD_GRPO_VLLM_GPU_MEMORY=0.35 \
WANDB_MODE=online \
bash scripts/runtime/run_grpo_action_train.sh
```

关键参数：

| 变量 | 作用 |
|---|---|
| `CAD_GRPO_REWARD_MODE` | reward 版本，例如 `shaped` |
| `CAD_GRPO_MAX_TRAIN_SAMPLES` | smoke 样本数；为空表示全量 |
| `CAD_GRPO_NUM_GENERATIONS` | 每个 prompt 采样数量 |
| `CAD_GRPO_BETA` | KL penalty，当前脚本默认 `0.0` |
| `CAD_GRPO_LOSS_TYPE` | 默认 `dapo` |
| `CAD_GRPO_SCALE_REWARDS` | 默认 `batch` |

输出：

```text
outputs/checkpoints/GRPO_<BaseModel>_alfworld_action_<reward_mode>_<timestamp>/
```

## 7. 当前 ALFWorld action-aligned 测评结论

统一测评配置：

| 配置 | 值 |
|---|---|
| eval file | `data/agent_eval/alfworld_test.json` |
| data_len | 200 |
| max_round | 30 |
| temperature | 0.0 |
| action_format | `react` |
| chat_template | `chatml` |

总分：

| 模型 | Success |
|---|---:|
| base | 34/200 = 0.170 |
| forward KL | 33/200 = 0.165 |
| JS KL | 37/200 = 0.185 |
| reverse KL | 27/200 = 0.135 |

分任务：

| 模型 | clean | cool | heat | look | place | two |
|---|---:|---:|---:|---:|---:|---:|
| base | 0/37 | 2/28 | 2/25 | 8/19 | 20/46 | 2/45 |
| forward | 0/37 | 0/28 | 0/25 | 10/19 | 22/46 | 1/45 |
| JS | 0/37 | 0/28 | 0/25 | 10/19 | 25/46 | 2/45 |
| reverse | 1/37 | 0/28 | 0/25 | 9/19 | 17/46 | 0/45 |

主要发现：

1. JS KL 当前最稳，但只有小幅正收益。
2. forward KL 容易产生隐式知识过度注入和状态幻觉。
3. reverse KL 容易破坏输出格式，当前不适合作为主线。
4. KL 蒸馏能降低动作越界和重复动作，但没有解决 clean/cool/heat bottleneck。
5. 当前 offline/单步 SDFT 更像在学习局部 action policy，不足以稳定提升多步任务成功率。

## 8. 诊断与分析脚本产物

当前分析结果保存在：

```text
outputs/analysis/trajectory_kl_instability_20260507/
```

本地同步副本：

```text
analysis_outputs/
```

关键图表：

```text
trajectory_instability_relative_position.png
success_by_category.png
```

关键 CSV：

```text
summary.csv
bucket_metrics.csv
turn_metrics.csv
relative_position_metrics.csv
category_metrics.csv
direct_answer_hallucination.csv
gold_answer_leakage_metrics.csv
```

## 9. GitHub 上传注意事项

上传前必须排除：

```text
outputs/
wandb/
*.log
__pycache__/
*.pyc
.DS_Store
data/self_distillation/
data/agent_eval/
models/
checkpoints/
```

不要上传：

1. W&B API key。
2. 服务器密码。
3. 私有模型权重。
4. 大规模训练数据。
5. eval 输出中的敏感 prompt 或 token。

推荐只上传代码、脚本、轻量文档和必要的配置模板。

