#!/usr/bin/env python3
"""GRPO training entry for action matching on agent trajectories."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from datasets import Dataset
from transformers import HfArgumentParser

# The local TRL snapshot expects vLLM 0.10.x, while the server environment
# currently has vLLM 0.12.x. Patch the small API drift before importing GRPO.
try:
    import vllm.sampling_params as vllm_sampling_params

    class CompatGuidedDecodingParams:
        def __init__(self, regex: str | None = None, **kwargs):
            self.regex = regex
            self.kwargs = kwargs

    if not hasattr(vllm_sampling_params, "GuidedDecodingParams"):
        vllm_sampling_params.GuidedDecodingParams = CompatGuidedDecodingParams
except Exception:
    pass

from trl import GRPOConfig, GRPOTrainer, ModelConfig, get_peft_config

try:
    import trl.trainer.grpo_trainer as grpo_trainer_module
    from vllm import SamplingParams as OriginalSamplingParams

    def CompatSamplingParams(*args, guided_decoding=None, **kwargs):
        if guided_decoding is not None and "structured_outputs" not in kwargs:
            regex = getattr(guided_decoding, "regex", None)
            if regex:
                kwargs["structured_outputs"] = {"regex": regex}
        return OriginalSamplingParams(*args, **kwargs)

    grpo_trainer_module.SamplingParams = CompatSamplingParams
except Exception:
    pass

from grpo.action_match_reward import action_match_reward, strict_action_match_reward


@dataclass
class ScriptArguments:
    train_file: str = field(metadata={"help": "JSON file with prompt and golden_action columns."})
    reward_mode: str = field(
        default="shaped",
        metadata={"help": "Reward mode: shaped or strict."},
    )
    max_train_samples: Optional[int] = field(default=None)


def main() -> None:
    parser = HfArgumentParser((ScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_into_dataclasses()

    train_dataset = Dataset.from_json(script_args.train_file)
    if script_args.max_train_samples is not None:
        train_dataset = train_dataset.select(range(min(script_args.max_train_samples, len(train_dataset))))

    reward_func = strict_action_match_reward if script_args.reward_mode == "strict" else action_match_reward

    trainer = GRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=[reward_func],
        args=training_args,
        train_dataset=train_dataset,
        peft_config=get_peft_config(model_args),
    )
    trainer.train()
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    main()
