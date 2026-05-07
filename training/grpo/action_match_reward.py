"""Reward functions for agent-action GRPO training."""

from __future__ import annotations

import re
from typing import Any


ACTION_RE = re.compile(r"Action:\s*(.+?)(?:\n|$)", re.IGNORECASE | re.DOTALL)
AVAILABLE_RE = re.compile(r"AVAILABLE ACTIONS:\s*([^\n]+)", re.IGNORECASE)


def normalize_action(text: str | None) -> str:
    if not text:
        return ""
    text = text.strip()
    if text.lower().startswith("action:"):
        text = text.split(":", 1)[1]
    text = re.sub(r"\s+", " ", text)
    return text.strip().rstrip(".").lower()


def extract_action(text: str | None) -> str:
    if not text:
        return ""
    match = ACTION_RE.search(text)
    if match:
        return normalize_action(match.group(1))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) == 1 and not lines[0].lower().startswith("thought:"):
        return normalize_action(lines[0])
    return ""


def completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return last.get("content") or last.get("value") or ""
    return str(completion)


def prompt_to_available_actions(prompt: Any) -> set[str]:
    if isinstance(prompt, list):
        text = "\n".join((msg.get("content") or msg.get("value") or "") for msg in prompt if isinstance(msg, dict))
    else:
        text = str(prompt)
    matches = AVAILABLE_RE.findall(text)
    if not matches:
        return set()
    return {normalize_action(part) for part in matches[-1].split(",") if part.strip()}


def action_verb(action: str) -> str:
    return action.split(" ", 1)[0] if action else ""


def action_match_reward(
    prompts: list[Any],
    completions: list[Any],
    golden_action: list[str],
    **_: Any,
) -> list[float]:
    """Reward exact expert-action matches, with small shaping for format and legal actions."""
    rewards = []
    for prompt, completion, gold in zip(prompts, completions, golden_action):
        text = completion_to_text(completion)
        pred = extract_action(text)
        target = normalize_action(gold)
        available = prompt_to_available_actions(prompt)

        if not pred:
            rewards.append(-0.2)
            continue

        reward = 0.0
        if "thought:" in text.lower():
            reward += 0.05
        if pred == target:
            reward += 1.0
        elif action_verb(pred) == action_verb(target):
            reward += 0.15
        if available:
            reward += 0.2 if pred in available else -0.2
        rewards.append(reward)
    return rewards


def strict_action_match_reward(
    prompts: list[Any],
    completions: list[Any],
    golden_action: list[str],
    **_: Any,
) -> list[float]:
    """Sparse reward: 1 only when the generated Action exactly matches the expert action."""
    del prompts
    return [
        1.0 if extract_action(completion_to_text(completion)) == normalize_action(gold) else 0.0
        for completion, gold in zip(completions, golden_action)
    ]
