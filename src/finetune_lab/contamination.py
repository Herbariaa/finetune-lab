"""Train/eval contamination checks and deterministic deduplication.

Two different keys are used on purpose:

* ``example_key`` (instruction + input + output) identifies a whole example and
  is used for deduplication inside one split.
* ``prompt_key`` (instruction + input) identifies the question and is used for
  train/eval overlap detection, so a leaked question is caught even when the
  answer text differs.

Normalization is deliberately lightweight and fully offline: Unicode NFKC,
lower-casing, punctuation-to-space and whitespace collapsing.  Near duplicates
are scored with character n-gram Jaccard similarity (default: bigrams), which
works for both Chinese and English text without tokenizers or models.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any, Sequence

from .data import load_jsonl
from .metrics import normalize_text

DEFAULT_NGRAM = 2
DEFAULT_THRESHOLD = 0.8
DEFAULT_MAX_PAIRS = 200


def normalize_example_text(text: Any) -> str:
    """Normalize text for matching: NFKC, lower-case, strip punctuation/spaces."""
    normalized = unicodedata.normalize("NFKC", str(text or "")).lower()
    return normalize_text(normalized)


def prompt_key(record: dict[str, Any]) -> str:
    """Key for train/eval overlap: normalized (instruction, input)."""
    instruction = normalize_example_text(record.get("instruction", ""))
    input_text = normalize_example_text(record.get("input", ""))
    return f"{instruction}\n{input_text}"


def example_key(record: dict[str, Any]) -> str:
    """Key for deduplication: normalized (instruction, input, output)."""
    output = normalize_example_text(record.get("output", ""))
    return f"{prompt_key(record)}\n{output}"


def deduplicate(records: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Drop normalized exact duplicates, keeping the first occurrence.

    Returns ``(unique_records, duplicate_records)`` where each duplicate entry
    records its original ``index`` and the ``duplicate_of`` index that was kept.
    Input order is preserved, so the result is deterministic.
    """
    seen: dict[str, int] = {}
    unique: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        key = example_key(record)
        if key in seen:
            duplicates.append(
                {
                    "index": index,
                    "duplicate_of": seen[key],
                    "instruction": str(record.get("instruction", "")),
                    "input": str(record.get("input", "")),
                }
            )
            continue
        seen[key] = index
        unique.append(record)
    return unique, duplicates


def char_ngrams(text: str, n: int = DEFAULT_NGRAM) -> set[str]:
    """Return the set of character n-grams of normalized text (spaces removed)."""
    if n < 1:
        raise ValueError("n 必须 >= 1")
    normalized = normalize_example_text(text).replace(" ", "")
    if not normalized:
        return set()
    if len(normalized) < n:
        return {normalized}
    return {normalized[i : i + n] for i in range(len(normalized) - n + 1)}


def ngram_similarity(a: str, b: str, n: int = DEFAULT_NGRAM) -> float:
    """Character n-gram Jaccard similarity in [0, 1]."""
    return _jaccard(char_ngrams(a, n), char_ngrams(b, n))


def _jaccard(grams_a: set[str], grams_b: set[str]) -> float:
    if not grams_a and not grams_b:
        return 1.0
    if not grams_a or not grams_b:
        return 0.0
    return len(grams_a & grams_b) / len(grams_a | grams_b)


def check_contamination(
    train_records: Sequence[dict[str, Any]],
    eval_records: Sequence[dict[str, Any]],
    *,
    ngram: int = DEFAULT_NGRAM,
    threshold: float = DEFAULT_THRESHOLD,
    max_pairs: int | None = DEFAULT_MAX_PAIRS,
) -> dict[str, Any]:
    """Check train/eval overlap and in-split duplicates, returning a JSON-ready report.

    Exact overlaps are pairs with the same normalized prompt (instruction +
    input).  Near overlaps are remaining pairs whose character n-gram Jaccard
    similarity is >= ``threshold``.  ``*_overlap_count`` counts all pairs;
    ``exact_overlaps`` / ``near_overlaps`` may be truncated to ``max_pairs``
    entries in total (set ``max_pairs=None`` for no truncation).
    """
    if ngram < 1:
        raise ValueError("ngram 必须 >= 1")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold 必须在 (0, 1] 内")
    if max_pairs is not None and max_pairs < 0:
        raise ValueError("max_pairs 必须 >= 0 或 None")

    unique_train, train_duplicates = deduplicate(train_records)
    unique_eval, eval_duplicates = deduplicate(eval_records)

    # Keep original indices of the first occurrences.
    train_items = []
    seen: set[str] = set()
    for index, record in enumerate(train_records):
        key = example_key(record)
        if key in seen:
            continue
        seen.add(key)
        train_items.append((index, prompt_key(record), record))
    eval_items = []
    seen = set()
    for index, record in enumerate(eval_records):
        key = example_key(record)
        if key in seen:
            continue
        seen.add(key)
        eval_items.append((index, prompt_key(record), record))

    # Precompute train n-gram sets once: near-duplicate scoring is O(N*M).
    train_prompt_texts = [normalize_example_text(_prompt_text(record)) for _, _, record in train_items]
    train_grams = [char_ngrams(prompt_text, ngram) for prompt_text in train_prompt_texts]

    exact_overlaps: list[dict[str, Any]] = []
    near_overlaps: list[dict[str, Any]] = []
    contaminated_eval: set[int] = set()
    exact_total = 0
    near_total = 0
    for eval_index, eval_key, eval_record in eval_items:
        eval_prompt = normalize_example_text(_prompt_text(eval_record))
        eval_grams = char_ngrams(eval_prompt, ngram)
        for (train_index, train_key, train_record), grams_train, train_prompt in zip(
            train_items, train_grams, train_prompt_texts
        ):
            if eval_key == train_key:
                exact_total += 1
                contaminated_eval.add(eval_index)
                exact_overlaps.append(
                    {
                        "eval_index": eval_index,
                        "train_index": train_index,
                        "instruction": str(eval_record.get("instruction", "")),
                        "input": str(eval_record.get("input", "")),
                        "same_output": normalize_example_text(eval_record.get("output", ""))
                        == normalize_example_text(train_record.get("output", "")),
                    }
                )
                continue
            similarity = _jaccard(eval_grams, grams_train)
            if similarity >= threshold:
                near_total += 1
                contaminated_eval.add(eval_index)
                near_overlaps.append(
                    {
                        "eval_index": eval_index,
                        "train_index": train_index,
                        "similarity": round(similarity, 6),
                        "instruction": str(eval_record.get("instruction", "")),
                        "train_instruction": str(train_record.get("instruction", "")),
                    }
                )

    shown_exact = exact_overlaps
    shown_near = near_overlaps
    if max_pairs is not None:
        shown_exact = exact_overlaps[:max_pairs]
        remaining = max(0, max_pairs - len(shown_exact))
        shown_near = near_overlaps[:remaining]

    return {
        "schema_version": 1,
        "check": "train_eval_contamination",
        "train_count": len(train_records),
        "eval_count": len(eval_records),
        "train_unique_count": len(unique_train),
        "eval_unique_count": len(unique_eval),
        "train_duplicate_count": len(train_duplicates),
        "eval_duplicate_count": len(eval_duplicates),
        "train_duplicates": train_duplicates,
        "eval_duplicates": eval_duplicates,
        "exact_overlap_count": exact_total,
        "near_overlap_count": near_total,
        "overlap_pair_count": exact_total + near_total,
        "contaminated_eval_count": len(contaminated_eval),
        "has_contamination": bool(exact_total or near_total),
        "truncated": len(shown_exact) < exact_total or len(shown_near) < near_total,
        "exact_overlaps": shown_exact,
        "near_overlaps": shown_near,
        "config": {
            "normalization": "nfkc_lower_punctuation_space",
            "similarity": "char_ngram_jaccard",
            "ngram": ngram,
            "threshold": threshold,
            "max_pairs": max_pairs,
        },
    }


def _prompt_text(record: dict[str, Any]) -> str:
    instruction = str(record.get("instruction", ""))
    input_text = str(record.get("input", ""))
    return f"{instruction}\n{input_text}" if input_text else instruction


def dedupe_file(input_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    """Write normalized-exact deduplicated records (first occurrence kept)."""
    records = load_jsonl(input_path)
    unique, duplicates = deduplicate(records)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in unique:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {
        "input": str(input_path),
        "output": str(output_path),
        "input_count": len(records),
        "unique_count": len(unique),
        "duplicate_count": len(duplicates),
        "duplicates": duplicates,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m finetune_lab.contamination",
        description="Check train/eval overlap and normalized-exact duplicates",
    )
    parser.add_argument("--train", required=True, help="训练集 JSONL")
    parser.add_argument("--eval", required=True, help="评测集 JSONL")
    parser.add_argument("--ngram", type=int, default=DEFAULT_NGRAM, help="字符 n-gram 长度 (默认 2)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="n-gram Jaccard 阈值 (默认 0.8)")
    parser.add_argument("--max-pairs", type=int, default=DEFAULT_MAX_PAIRS, help="报告中最多保留的碰撞对数")
    parser.add_argument("--out", default="", help="可选：写入报告 JSON 文件")
    parser.add_argument("--fail-on-collision", action="store_true", help="发现重叠时返回非零退出码")
    args = parser.parse_args(argv)
    try:
        report = check_contamination(
            load_jsonl(args.train),
            load_jsonl(args.eval),
            ngram=args.ngram,
            threshold=args.threshold,
            max_pairs=None if args.max_pairs < 0 else args.max_pairs,
        )
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    if args.fail_on_collision and report["has_contamination"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
