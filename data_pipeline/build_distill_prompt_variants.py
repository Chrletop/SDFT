#!/usr/bin/env python3
"""Build SDFT datasets with alternative teacher-prompt styles."""

from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Any


ACTION_RE = re.compile(r"Action:\s*(.+?)(?:\n|$)", re.IGNORECASE | re.DOTALL)


def normalize_action(text: str) -> str:
    text = text.strip()
    if text.lower().startswith("action:"):
        text = text.split(":", 1)[1]
    return re.sub(r"\s+", " ", text).strip().rstrip(".")


def action_verb(action: str) -> str:
    action = normalize_action(action)
    return action.split(" ", 1)[0] if action else ""


def rewrite_last_user(prompt: list[dict[str, str]], suffix: str) -> list[dict[str, str]]:
    teacher_prompt = copy.deepcopy(prompt)
    for msg in reversed(teacher_prompt):
        if msg.get("role") == "user":
            msg["content"] = msg["content"].rstrip() + "\n\n" + suffix.strip()
            return teacher_prompt
    raise ValueError("prompt has no user message")


def make_teacher_prompt(example: dict[str, Any], variant: str) -> list[dict[str, str]]:
    prompt = example["prompt"]
    golden = normalize_action(example.get("golden_action", ""))
    verb = action_verb(golden)

    if variant == "original":
        suffix = (
            "This is an example for a response to the question:\n"
            f"{golden}\n"
            "Now answer with a response of your own, including the thinking process."
        )
    elif variant == "no_gold":
        suffix = (
            "Answer the next step from the current observation only. "
            "Do not assume hidden state, and choose an action only if it is grounded in the observation."
        )
    elif variant == "verb_hint":
        suffix = (
            f"Expert hint: the next step uses the action type `{verb}`. "
            "Do not copy a hidden answer; infer the concrete valid action from the current observation and available actions."
        )
    elif variant == "grounded_react":
        suffix = (
            "Before answering, identify what is currently observable, what is still unknown, "
            "and whether the proposed action is listed as available. Then output one grounded next action. "
            "Do not mention or rely on any hidden expert answer."
        )
    else:
        raise ValueError(f"unknown variant: {variant}")

    return rewrite_last_user(prompt, suffix)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--variant",
        choices=["original", "no_gold", "verb_hint", "grounded_react"],
        required=True,
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    if args.limit is not None:
        data = data[: args.limit]

    for example in data:
        example["teacher_prompt"] = make_teacher_prompt(example, args.variant)
        example["prompt_variant"] = args.variant

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(data)} examples to {args.output}")


if __name__ == "__main__":
    main()
