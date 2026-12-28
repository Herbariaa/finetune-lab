from __future__ import annotations

import json
from pathlib import Path

import pytest

from finetune_lab import adapters as adapters_module
from finetune_lab.adapters import (
    SCHEMA_FIELDS,
    convert_alpaca,
    convert_dolly,
    convert_file,
    convert_records,
    detect_format,
    load_source_records,
)
from finetune_lab.cli import main
from finetune_lab.contamination import (
    char_ngrams,
    check_contamination,
    dedupe_file,
    deduplicate,
    example_key,
    ngram_similarity,
    normalize_example_text,
    prompt_key,
)
from finetune_lab.data import load_jsonl

FIXTURES = Path(__file__).parent / "fixtures"
ALPACA_FIXTURE = FIXTURES / "alpaca_tiny.json"
DOLLY_FIXTURE = FIXTURES / "dolly_tiny.jsonl"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Dataset adapters
# ---------------------------------------------------------------------------


def test_convert_alpaca_fixture_is_offline_and_repeatable(tmp_path):
    out_a = tmp_path / "a" / "alpaca.jsonl"
    out_b = tmp_path / "b" / "alpaca.jsonl"
    first = convert_file(ALPACA_FIXTURE, out_a)
    second = convert_file(ALPACA_FIXTURE, out_b)

    assert {k: v for k, v in first.items() if k != "output"} == {
        k: v for k, v in second.items() if k != "output"
    }
    assert first["format"] == "alpaca"
    assert first["source_records"] == 5 and first["written"] == 5
    assert out_a.read_bytes() == out_b.read_bytes()
    assert first["output_sha256"] == second["output_sha256"]

    records = _read_jsonl(out_a)
    assert len(records) == 5
    assert all(list(record) == list(SCHEMA_FIELDS) for record in records)
    assert records[0] == {
        "instruction": "What is the capital of France?",
        "input": "",
        "output": "Paris.",
    }
    assert records[1]["input"] == "Good morning" and records[1]["output"] == "Bonjour"
    assert "extra_field" not in records[3]


def test_convert_dolly_maps_context_and_drops_category(tmp_path):
    out = tmp_path / "dolly.jsonl"
    summary = convert_file(DOLLY_FIXTURE, out, fmt="auto")
    assert summary["format"] == "dolly"
    assert summary["written"] == 3
    records = _read_jsonl(out)
    assert all(list(record) == list(SCHEMA_FIELDS) for record in records)
    assert records[0] == {"instruction": "What is the capital of Japan?", "input": "", "output": "Tokyo."}
    assert records[1]["input"] == "The museum opened in 1990 and closed in 2020."
    assert records[1]["output"] == "The museum operated from 1990 to 2020."
    assert "category" not in records[1]


def test_adapters_accept_json_array_and_wrapper_object(tmp_path):
    source = load_source_records(DOLLY_FIXTURE)
    wrapper = tmp_path / "dolly_wrapped.json"
    wrapper.write_text(json.dumps({"data": source}, ensure_ascii=False), encoding="utf-8")
    plain = tmp_path / "dolly_plain.json"
    plain.write_text(json.dumps(source, ensure_ascii=False), encoding="utf-8")

    out_wrapper = tmp_path / "wrapper.jsonl"
    out_plain = tmp_path / "plain.jsonl"
    assert convert_file(wrapper, out_wrapper)["format"] == "dolly"
    assert convert_file(plain, out_plain)["format"] == "dolly"
    assert out_wrapper.read_bytes() == out_plain.read_bytes()


def test_convert_records_limit_sample_and_dedupe_are_deterministic():
    source = load_source_records(ALPACA_FIXTURE)
    limited = convert_records(source, "alpaca", limit=2)
    assert [r["instruction"] for r in limited] == [
        "What is the capital of France?",
        "Translate the greeting to French.",
    ]

    sampled_a = convert_records(source, "alpaca", sample=3, seed=7)
    sampled_b = convert_records(source, "alpaca", sample=3, seed=7)
    assert sampled_a == sampled_b and len(sampled_a) == 3
    full_marker = {(r["instruction"], r["input"], r["output"]) for r in convert_records(source, "alpaca")}
    assert {(r["instruction"], r["input"], r["output"]) for r in sampled_a} <= full_marker

    deduped = convert_records(source, "alpaca", dedupe=True)
    assert len(deduped) == 4
    assert deduped[0]["output"] == "Paris."
    assert sum(1 for r in deduped if normalize_example_text(r["instruction"]) == "what is the capital of france") == 1


def test_detect_format_and_conversion_errors(tmp_path):
    assert detect_format([{"instruction": "q", "input": "", "output": "a"}]) == "alpaca"
    assert detect_format([{"instruction": "q", "context": "", "response": "a"}]) == "dolly"

    with pytest.raises(ValueError, match="instruction 和 output"):
        convert_alpaca([{"instruction": "q"}])
    with pytest.raises(ValueError, match="instruction 和 response"):
        convert_dolly([{"instruction": "q"}])
    with pytest.raises(ValueError, match="非空"):
        convert_alpaca([{"instruction": " ", "input": "", "output": "a"}])
    with pytest.raises(ValueError, match="没有可转换的记录"):
        convert_records([], "alpaca")
    with pytest.raises(ValueError, match="无法从字段"):
        detect_format([{"question": "q", "answer": "a"}])
    with pytest.raises(ValueError, match="limit"):
        convert_records([{"instruction": "q", "output": "a"}], "alpaca", limit=0)

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"instruction": "q", "output": "a"}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:2"):
        load_source_records(bad_jsonl)
    empty = tmp_path / "empty.json"
    empty.write_text("  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="空文件"):
        load_source_records(empty)


def test_cli_convert_then_plan_compatible_dataset(tmp_path, capsys):
    out = tmp_path / "converted.jsonl"
    rc = main(["convert", "--input", str(DOLLY_FIXTURE), "--output", str(out), "--dedupe", "--limit", "2"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["format"] == "dolly" and summary["written"] == 2 and summary["dedupe"] is True
    assert len(load_jsonl(out)) == 2

    module_out = tmp_path / "module.jsonl"
    assert adapters_module.main(["--input", str(ALPACA_FIXTURE), "--output", str(module_out), "--sample", "2", "--seed", "42"]) == 0
    assert len(load_jsonl(module_out)) == 2


# ---------------------------------------------------------------------------
# Contamination checks and deduplication
# ---------------------------------------------------------------------------


def _contamination_fixtures():
    train = [
        {"instruction": "What is RAG?", "input": "", "output": "Retrieval augmented generation."},
        {"instruction": "what is rag", "input": "", "output": "retrieval augmented generation"},
        {
            "instruction": "Explain retrieval augmented generation in one sentence.",
            "input": "",
            "output": "It retrieves context and generates an answer.",
        },
        {"instruction": "What is BM25?", "input": "", "output": "A lexical ranking function."},
    ]
    eval_ = [
        {"instruction": "WHAT IS RAG", "input": "", "output": "A different answer text."},
        {"instruction": "Explain retrieval augmented generation in two sentences.", "input": "", "output": "..."},
        {"instruction": "What is LoRA?", "input": "", "output": "A low-rank adapter."},
    ]
    return train, eval_


def test_normalization_and_ngram_similarity():
    assert normalize_example_text("  Ｗhat is RAG？！ ") == normalize_example_text("what is rag")
    assert "hi" in normalize_example_text("Hi，世界")  # NFKC lower + punctuation to space
    assert ngram_similarity("What is RAG?", "what is rag") == 1.0
    assert ngram_similarity("What is RAG?", "What is LoRA?") < 0.8
    assert ngram_similarity("", "") == 1.0
    assert ngram_similarity("", "abc") == 0.0
    assert char_ngrams("a b c", 2) == {"ab", "bc"}
    with pytest.raises(ValueError):
        char_ngrams("abc", 0)

    record = {"instruction": "What is RAG?", "input": "", "output": "X"}
    assert prompt_key(record) == prompt_key({"instruction": "what is rag", "input": "", "output": "Y"})
    assert example_key(record) != example_key({"instruction": "What is RAG?", "input": "", "output": "Y"})


def test_deduplicate_keeps_first_and_reports_duplicates(tmp_path):
    train, _ = _contamination_fixtures()
    unique, duplicates = deduplicate(train)
    assert len(unique) == 3
    assert unique[0]["output"] == "Retrieval augmented generation."
    assert duplicates == [
        {"index": 1, "duplicate_of": 0, "instruction": "what is rag", "input": ""}
    ]

    src = tmp_path / "train.jsonl"
    src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train), encoding="utf-8")
    out = tmp_path / "train_unique.jsonl"
    summary = dedupe_file(src, out)
    assert summary["input_count"] == 4 and summary["unique_count"] == 3 and summary["duplicate_count"] == 1
    assert load_jsonl(out) == unique


def test_check_contamination_reports_exact_near_and_duplicates():
    train, eval_ = _contamination_fixtures()
    similarity = ngram_similarity(
        "Explain retrieval augmented generation in one sentence.",
        "Explain retrieval augmented generation in two sentences.",
        n=2,
    )
    assert similarity >= 0.8

    report = check_contamination(train, eval_, ngram=2, threshold=0.8)
    assert report["train_count"] == 4 and report["eval_count"] == 3
    assert report["train_unique_count"] == 3 and report["eval_unique_count"] == 3
    assert report["train_duplicate_count"] == 1 and report["eval_duplicate_count"] == 0
    assert report["exact_overlap_count"] == 1 and report["near_overlap_count"] == 1
    assert report["overlap_pair_count"] == 2 and report["contaminated_eval_count"] == 2
    assert report["has_contamination"] is True and report["truncated"] is False
    assert report["exact_overlaps"] == [
        {
            "eval_index": 0,
            "train_index": 0,
            "instruction": "WHAT IS RAG",
            "input": "",
            "same_output": False,
        }
    ]
    assert report["near_overlaps"][0]["eval_index"] == 1
    assert report["near_overlaps"][0]["train_index"] == 2
    assert report["near_overlaps"][0]["similarity"] == pytest.approx(similarity, abs=1e-6)
    assert report["config"]["ngram"] == 2 and report["config"]["threshold"] == 0.8


def test_check_contamination_clean_truncation_and_validation():
    train = [{"instruction": "What is RAG?", "input": "", "output": "A"}]
    clean_eval = [{"instruction": "How do I bake bread?", "input": "", "output": "B"}]
    clean = check_contamination(train, clean_eval)
    assert clean["has_contamination"] is False and clean["overlap_pair_count"] == 0

    train, eval_ = _contamination_fixtures()
    truncated = check_contamination(train, eval_, max_pairs=0)
    assert truncated["exact_overlap_count"] == 1 and truncated["near_overlap_count"] == 1
    assert truncated["exact_overlaps"] == [] and truncated["near_overlaps"] == []
    assert truncated["truncated"] is True

    with pytest.raises(ValueError):
        check_contamination(train, eval_, ngram=0)
    with pytest.raises(ValueError):
        check_contamination(train, eval_, threshold=0.0)
    with pytest.raises(ValueError):
        check_contamination(train, eval_, max_pairs=-1)


def test_cli_check_contamination_and_fail_flag(tmp_path, capsys):
    train, eval_ = _contamination_fixtures()
    train_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    train_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train), encoding="utf-8")
    eval_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in eval_), encoding="utf-8")
    report_path = tmp_path / "reports" / "contamination.json"

    rc = main([
        "check-contamination",
        "--train", str(train_path),
        "--eval", str(eval_path),
        "--ngram", "2",
        "--threshold", "0.8",
        "--out", str(report_path),
        "--fail-on-collision",
    ])
    assert rc == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["has_contamination"] is True
    assert json.loads(report_path.read_text(encoding="utf-8"))["exact_overlap_count"] == 1

    clean_eval_path = tmp_path / "eval_clean.jsonl"
    clean_eval_path.write_text(json.dumps({"instruction": "How do I bake bread?", "input": "", "output": "B"}) + "\n", encoding="utf-8")
    assert main(["check-contamination", "--train", str(train_path), "--eval", str(clean_eval_path), "--fail-on-collision"]) == 0
    clean_report = json.loads(capsys.readouterr().out)
    assert clean_report["has_contamination"] is False
    assert clean_report["train_duplicate_count"] == 1
