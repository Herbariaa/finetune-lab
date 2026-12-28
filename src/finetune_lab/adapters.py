"""Offline adapters for public instruction datasets (Stanford Alpaca, Databricks Dolly).

Only local files are read; nothing is downloaded and no network call is made.
The user is responsible for obtaining the source files from the official
locations and for complying with their licenses (see README).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Sequence

from .contamination import deduplicate

SCHEMA_FIELDS = ("instruction", "input", "output")
SUPPORTED_FORMATS = ("alpaca", "dolly")
_WRAPPER_KEYS = ("data", "examples", "records", "rows", "instances")


def _clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _build_record(instruction: Any, input_text: Any, output: Any, *, source: str, index: int) -> dict[str, str]:
    instruction_text = _clean(instruction)
    output_text = _clean(output)
    if not instruction_text:
        raise ValueError(f"{source}[{index}] 缺少非空的 instruction")
    if not output_text:
        raise ValueError(f"{source}[{index}] 缺少非空的 output/response")
    return {
        "instruction": instruction_text,
        "input": _clean(input_text),
        "output": output_text,
    }


def convert_alpaca(records: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """Normalize Stanford Alpaca records (instruction / input / output)."""
    converted: list[dict[str, str]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"alpaca[{index}] 不是 JSON 对象")
        if "instruction" not in record or "output" not in record:
            raise ValueError(f"alpaca[{index}] 需要 instruction 和 output 字段，实际字段：{sorted(record)}")
        converted.append(
            _build_record(
                record.get("instruction"),
                record.get("input", ""),
                record.get("output"),
                source="alpaca",
                index=index,
            )
        )
    return converted


def convert_dolly(records: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """Normalize Databricks Dolly records (instruction / context / response).

    ``context`` is mapped to ``input`` (empty when absent); ``category`` and any
    other extra fields are dropped so the output stays on the project schema.
    """
    converted: list[dict[str, str]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"dolly[{index}] 不是 JSON 对象")
        if "instruction" not in record or "response" not in record:
            raise ValueError(f"dolly[{index}] 需要 instruction 和 response 字段，实际字段：{sorted(record)}")
        converted.append(
            _build_record(
                record.get("instruction"),
                record.get("context", ""),
                record.get("response"),
                source="dolly",
                index=index,
            )
        )
    return converted


def detect_format(records: Sequence[dict[str, Any]]) -> str:
    """Detect 'alpaca' or 'dolly' from record keys (first record decides)."""
    if not records:
        raise ValueError("没有记录，无法推断数据格式")
    first = records[0]
    if not isinstance(first, dict):
        raise ValueError("记录必须是 JSON 对象")
    if "response" in first or "context" in first:
        return "dolly"
    if "output" in first:
        return "alpaca"
    raise ValueError(f"无法从字段 {sorted(first)} 推断格式，请显式指定 --format alpaca|dolly")


def load_source_records(path: str | Path) -> list[dict[str, Any]]:
    """Load a local .jsonl/.ndjson or .json file into a list of dicts.

    Supported layouts: JSON Lines, a top-level JSON array, a JSON object with a
    list under data/examples/records/rows/instances, or a single JSON object.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError(f"{path} 是空文件")
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        return _parse_jsonl(text, path)
    if suffix == ".json":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as whole_error:
            # Some sources ship JSONL content under a .json extension.
            try:
                return _parse_jsonl(text, path)
            except ValueError:
                raise ValueError(f"{path} 不是合法 JSON：{whole_error}") from whole_error
        return _records_from_json(parsed, path)
    raise ValueError(f"{path} 不支持的扩展名（需要 .json / .jsonl / .ndjson）")


def _parse_jsonl(text: str, path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no} 不是合法 JSON：{exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_no} 不是 JSON 对象")
        records.append(record)
    if not records:
        raise ValueError(f"{path} 没有数据")
    return records


def _records_from_json(parsed: Any, path: Path) -> list[dict[str, Any]]:
    if isinstance(parsed, dict):
        for key in _WRAPPER_KEYS:
            if isinstance(parsed.get(key), list):
                parsed = parsed[key]
                break
        else:
            parsed = [parsed]
    if not isinstance(parsed, list):
        raise ValueError(f"{path} 顶层必须是 JSON 数组或对象")
    records = []
    for index, record in enumerate(parsed):
        if not isinstance(record, dict):
            raise ValueError(f"{path}[{index}] 不是 JSON 对象")
        records.append(record)
    if not records:
        raise ValueError(f"{path} 没有数据")
    return records


def convert_records(
    records: Sequence[dict[str, Any]],
    fmt: str = "auto",
    *,
    limit: int | None = None,
    sample: int | None = None,
    seed: int = 42,
    dedupe: bool = False,
) -> list[dict[str, str]]:
    """Convert records to the project schema, optionally subsetting and deduplicating.

    ``sample`` selects a deterministic random subset (seeded, original order
    preserved); ``limit`` then keeps the first N records.  ``dedupe`` drops
    normalized-exact duplicates, keeping the first occurrence.
    """
    if fmt not in (*SUPPORTED_FORMATS, "auto"):
        raise ValueError(f"不支持的格式：{fmt}（可选 {', '.join(SUPPORTED_FORMATS)} 或 auto）")
    if limit is not None and limit < 1:
        raise ValueError("limit 必须 >= 1")
    if sample is not None and sample < 1:
        raise ValueError("sample 必须 >= 1")
    if not records:
        raise ValueError("没有可转换的记录")
    resolved = detect_format(records) if fmt == "auto" else fmt
    if resolved == "alpaca":
        converted = convert_alpaca(records)
    elif resolved == "dolly":
        converted = convert_dolly(records)
    else:  # pragma: no cover - guarded above
        raise ValueError(f"不支持的格式：{resolved}")
    if sample is not None and sample < len(converted):
        indices = sorted(random.Random(seed).sample(range(len(converted)), sample))
        converted = [converted[i] for i in indices]
    if limit is not None:
        converted = converted[:limit]
    if dedupe:
        converted, _ = deduplicate(converted)
    return converted


def write_jsonl(path: str | Path, records: Sequence[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def convert_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    fmt: str = "auto",
    limit: int | None = None,
    sample: int | None = None,
    seed: int = 42,
    dedupe: bool = False,
) -> dict[str, Any]:
    """Convert a local public-dataset file to project JSONL and return a summary."""
    source_records = load_source_records(input_path)
    resolved = detect_format(source_records) if fmt == "auto" else fmt
    converted = convert_records(
        source_records, resolved, limit=limit, sample=sample, seed=seed, dedupe=dedupe
    )
    write_jsonl(output_path, converted)
    digest = hashlib.sha256(Path(output_path).read_bytes()).hexdigest()
    return {
        "format": resolved,
        "input": str(input_path),
        "output": str(output_path),
        "source_records": len(source_records),
        "written": len(converted),
        "limit": limit,
        "sample": sample,
        "seed": seed,
        "dedupe": dedupe,
        "output_sha256": digest,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m finetune_lab.adapters",
        description="Offline conversion of local Alpaca / Dolly files to project JSONL",
    )
    parser.add_argument("--input", required=True, help="本地原始文件 (.json / .jsonl / .ndjson)")
    parser.add_argument("--output", required=True, help="输出 JSONL 路径")
    parser.add_argument("--format", choices=(*SUPPORTED_FORMATS, "auto"), default="auto")
    parser.add_argument("--limit", type=int, default=None, help="只保留前 N 条")
    parser.add_argument("--sample", type=int, default=None, help="用 --seed 做确定性抽样，取 N 条")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dedupe", action="store_true", help="丢弃归一化后完全重复的样本")
    args = parser.parse_args(argv)
    try:
        summary = convert_file(
            args.input,
            args.output,
            fmt=args.format,
            limit=args.limit,
            sample=args.sample,
            seed=args.seed,
            dedupe=args.dedupe,
        )
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
