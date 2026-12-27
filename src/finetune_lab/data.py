"""Instruction dataset loading, chat formatting and deterministic splitting."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no} 不是合法 JSON：{exc}") from exc
        if not isinstance(record, dict) or not str(record.get("instruction", "")).strip():
            raise ValueError(f"{path}:{line_no} 缺少 instruction")
        if not str(record.get("output", "")).strip():
            raise ValueError(f"{path}:{line_no} 缺少 output")
        records.append(record)
    if not records:
        raise ValueError(f"{path} 没有数据")
    return records


def format_prompt(record: dict[str, Any]) -> str:
    instruction = str(record.get("instruction", "")).strip()
    input_text = str(record.get("input", "")).strip()
    output = str(record.get("output", "")).strip()
    parts = ["### 指令", instruction]
    if input_text:
        parts += ["", "### 输入", input_text]
    parts += ["", "### 回答", output]
    return "\n".join(parts)


def to_chat_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    instruction = str(record.get("instruction", "")).strip()
    input_text = str(record.get("input", "")).strip()
    user = f"{instruction}\n\n{input_text}" if input_text else instruction
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": str(record.get("output", "")).strip()},
    ]


def split_records(
    records: list[dict[str, Any]], eval_ratio: float = 0.2, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    eval_count = max(1, int(len(shuffled) * eval_ratio)) if len(shuffled) > 1 and eval_ratio > 0 else 0
    eval_count = min(eval_count, max(0, len(shuffled) - 1))
    eval_records = shuffled[:eval_count]
    train_records = shuffled[eval_count:]
    return train_records, eval_records


def dataset_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    instruction_lengths = [len(str(r.get("instruction", ""))) for r in records]
    output_lengths = [len(str(r.get("output", ""))) for r in records]
    return {
        "count": len(records),
        "avg_instruction_chars": sum(instruction_lengths) / len(records),
        "avg_output_chars": sum(output_lengths) / len(records),
        "max_output_chars": max(output_lengths),
        "has_input": sum(1 for r in records if str(r.get("input", "")).strip()),
    }
