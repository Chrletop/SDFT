# GitHub 发布整理清单

## 必须保留

- `README.md`
- `configs/`
- `agent_runtime/`
- `training/`
- `scripts/`
- `data_pipeline/`
- `docs/`

## 默认不上传

- `outputs/`
- `wandb/`
- `data/self_distillation/`
- `data/agent_eval/`
- `checkpoints/`
- `models/`
- `*.log`
- `__pycache__/`
- `.DS_Store`
- `*.pyc`

## 上传前检查

```bash
grep -RInE "wandb_v1_|WANDB_API_KEY|password|ghp_|github_pat|hf_" . \
  --exclude-dir=.git \
  --exclude-dir=outputs \
  --exclude-dir=wandb \
  --exclude-dir=__pycache__
```

如果发现密钥，必须改成环境变量：

```bash
export WANDB_API_KEY=...
export WANDB_MODE=online
```

脚本中只能写：

```bash
if [ "${WANDB_MODE:-offline}" != "offline" ] && [ -n "${WANDB_API_KEY:-}" ]; then
  wandb login --relogin "${WANDB_API_KEY}"
fi
```

## 推荐初始化仓库

```bash
cd /data/zyc/critical_agent_distillation
git init
git add README.md configs agent_runtime training scripts data_pipeline docs .gitignore
git commit -m "Initial critical agent distillation framework"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```

## 推荐上传方式

优先上传到一个新的空仓库，例如：

```text
github.com/<user>/critical_agent_distillation
```

如果目标仓库已经存在，先确认是否需要保留原内容，避免强推覆盖。

