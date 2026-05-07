import json
import os
from pathlib import Path
from datasets import load_dataset


# Example source: data/envscaler_trajl-v1/envscaler_train.json
#只取前40000条数据并另存为envscaler_train_40000.json
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DISTILLATION_DATA_ROOT = Path(os.environ.get("CAD_DISTILLATION_DATA_ROOT", PROJECT_ROOT / "data" / "self_distillation"))
data_path = os.environ.get("CAD_ENVSCALER_SAMPLE_FILE", str(DISTILLATION_DATA_ROOT / "envscaler_trajl-v1" / "envscaler_train_40000.json"))
with open(data_path, "r", encoding="utf-8") as f:
    data = json.load(f)

print(data[0])
