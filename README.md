# Critical Agent Distillation

This repository is a consolidated workspace for three related components:

- `agent_runtime`: the `agentenv` runtime package and AgentGym-style evaluation entry points.
- `environments`: environment services and service-specific assets/configuration.
- `search`: LLM-driven MCTS search and trajectory collection, mainly for ALFWorld.
- `training`: SFT/SDFT training code.
- `data/self_distillation`: distillation datasets and derived distillation data.

The original algorithmic logic is kept intact. This consolidation only normalizes directory layout and internal path references.

## Directory Layout

```text
critical_agent_distillation/
├── configs/
│   └── project_paths.env
├── agent_runtime/
│   └── agentenv/
├── environments/
├── search/
├── training/
├── data/
│   ├── agent_eval/
│   └── self_distillation/
├── outputs/
│   ├── checkpoints/
│   ├── eval_results/
│   ├── logs/
│   └── mcts_results/
└── scripts/
    ├── run_agentgym_eval.sh
    ├── run_mcts_alfworld.sh
    ├── run_sdft_train.sh
    └── run_sft_train.sh
```

## Data Flow

```text
AgentEnv runtime + environment services
        |
        v
LLM-MCTS search and sampled trajectory collection
        |
        v
SFT / SDFT dataset processing, training, and evaluation
```

## Path Configuration

Most moved scripts now resolve paths from this project root. Machine-specific paths can still be overridden with environment variables:

- `CAD_AGENTENV_ROOT`: defaults to `agent_runtime/agentenv`
- `CAD_ENVIRONMENTS_ROOT`: defaults to `environments`
- `CAD_SEARCH_ROOT`: defaults to `search`
- `CAD_TRAINING_ROOT`: defaults to `training`
- `CAD_DISTILLATION_DATA_ROOT`: defaults to `data/self_distillation`
- `CAD_ALFWORLD_DATASET_FILE`: defaults to `data/self_distillation/agent_trajl-sft/alfworld_train.json`
- `CAD_ALFWORLD_MAPPING_FILE`: defaults to `environments/alfworld/configs/mappings_train.json`
- `CAD_MODEL_PATH`: model/checkpoint path for local runs
- `CAD_OUTPUT_ROOT`: defaults to `outputs`
- `CAD_CHECKPOINT_ROOT`: defaults to `outputs/checkpoints`

Load the default layout variables with:

```bash
source configs/project_paths.env
```

## Common Entry Points

Run ALFWorld MCTS collection:

```bash
bash scripts/run_mcts_alfworld.sh
```

Run SDFT training:

```bash
bash scripts/run_sdft_train.sh
```

Run SFT training:

```bash
bash scripts/run_sft_train.sh
```

Run AgentGym evaluation:

```bash
bash scripts/run_agentgym_eval.sh
```

If a required dataset directory is missing, point the corresponding `CAD_*` variable to the external copy.
