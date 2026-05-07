#!/usr/bin/env python3
"""Diagnose agent evaluation responses for action grounding issues."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


ACTION_RE = re.compile(r"Action:\s*(.+?)(?:\n|$)", re.IGNORECASE | re.DOTALL)
AVAILABLE_RE = re.compile(r"AVAILABLE ACTIONS:\s*(.*)", re.IGNORECASE | re.DOTALL)


def normalize_action(text: str | None) -> str:
    if not text:
        return ""
    text = text.strip()
    if text.lower().startswith("action:"):
        text = text.split(":", 1)[1]
    text = re.sub(r"\s+", " ", text)
    return text.strip().rstrip(".")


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


def extract_available_actions(obs: str | None) -> set[str]:
    if not obs:
        return set()
    match = AVAILABLE_RE.search(obs)
    if not match:
        return set()
    block = match.group(1).strip()
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    if lines and lines[0].startswith("-"):
        actions = []
        for line in lines:
            if not line.startswith("-"):
                break
            actions.append(line[1:].strip())
        return {normalize_action(action) for action in actions if action}
    first_line = lines[0] if lines else block
    return {normalize_action(part) for part in first_line.split(",") if part.strip()}


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def get_turn_content(turn: dict[str, Any]) -> str:
    return turn.get("value") or turn.get("content") or ""


def get_turn_role(turn: dict[str, Any]) -> str:
    return turn.get("from") or turn.get("role") or ""


def analyze_file(path: Path, sample_limit: int) -> dict[str, Any]:
    rows = iter_jsonl(path)
    counters = Counter()
    bad_samples = []
    repeat_samples = []
    action_counter = Counter()

    for row_idx, row in enumerate(rows):
        conversations = row.get("conversations") or row.get("messages") or []
        prev_obs = ""
        prev_action = ""
        prev_feedback = ""
        for turn_idx, turn in enumerate(conversations):
            role = get_turn_role(turn)
            content = get_turn_content(turn)
            if role in {"human", "user"}:
                prev_feedback = content
                prev_obs = content
                continue
            if role not in {"gpt", "assistant"}:
                continue
            if content.startswith("OK. I'll follow your instructions"):
                continue

            counters["assistant_turns"] += 1
            action = extract_action(content)
            action_counter[action or "<missing>"] += 1
            if not action:
                counters["missing_action"] += 1
                if len(bad_samples) < sample_limit:
                    bad_samples.append((row_idx, turn_idx, "missing_action", content[:500], prev_obs[:500]))
                continue

            available = extract_available_actions(prev_obs)
            if available:
                counters["turns_with_available_actions"] += 1
                if action not in available:
                    counters["illegal_action"] += 1
                    if len(bad_samples) < sample_limit:
                        bad_samples.append((row_idx, turn_idx, "illegal_action", action, prev_obs[:700]))

            if prev_feedback.strip().lower().startswith("nothing happens") and action == prev_action:
                counters["repeat_after_nothing_happens"] += 1
                if len(repeat_samples) < sample_limit:
                    repeat_samples.append((row_idx, turn_idx, action, content[:500]))

            if "Thought:" not in content and "thought:" not in content:
                counters["missing_thought"] += 1
            prev_action = action

        if row.get("success") or row.get("reward"):
            counters["successful_episodes"] += 1

    assistant_turns = counters["assistant_turns"]
    with_avail = counters["turns_with_available_actions"]
    return {
        "file": str(path),
        "episodes": len(rows),
        "success_rate": counters["successful_episodes"] / len(rows) if rows else 0.0,
        "assistant_turns": assistant_turns,
        "missing_action_rate": counters["missing_action"] / assistant_turns if assistant_turns else 0.0,
        "missing_thought_rate": counters["missing_thought"] / assistant_turns if assistant_turns else 0.0,
        "illegal_action_rate_when_available": counters["illegal_action"] / with_avail if with_avail else None,
        "turns_with_available_actions": with_avail,
        "repeat_after_nothing_happens": counters["repeat_after_nothing_happens"],
        "top_actions": action_counter.most_common(20),
        "bad_samples": bad_samples,
        "repeat_samples": repeat_samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", nargs="+", type=Path)
    parser.add_argument("--sample-limit", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    reports = [analyze_file(path, args.sample_limit) for path in args.jsonl]
    text = json.dumps(reports, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
