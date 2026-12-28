from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from finetune_lab import bertscore_metric, llm_judge
from finetune_lab.bertscore_metric import compute_bertscore
from finetune_lab.cli import main
from finetune_lab.evaluate import build_result, load_human_samples, score_files
from finetune_lab.llm_judge import (
    build_judge_messages,
    judge_files,
    judge_pairs,
    parse_judge_response,
    request_chat_completion,
)


def _write_jsonl(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


class FakeScalar:
    """Stands in for a scalar torch tensor: supports float(x) via callable .item()."""

    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class FakeScorer:
    def __init__(self, precision, recall, f1):
        self.precision, self.recall, self.f1 = precision, recall, f1
        self.calls = []

    def score(self, predictions, references):
        self.calls.append((list(predictions), list(references)))
        return (
            [FakeScalar(value) for value in self.precision],
            [FakeScalar(value) for value in self.recall],
            [FakeScalar(value) for value in self.f1],
        )


def _score_inputs(tmp_path: Path):
    preds = _write_jsonl(
        tmp_path / "preds.jsonl",
        [
            {"instruction": "What is RAG?", "output": "Retrieval augmented generation"},
            {"instruction": "Name a primary color.", "output": "Green"},
        ],
    )
    refs = _write_jsonl(
        tmp_path / "refs.jsonl",
        [
            {"instruction": "What is RAG?", "output": "Retrieval augmented generation."},
            {"instruction": "Name a primary color.", "output": "Red"},
        ],
    )
    return preds, refs


# ---------------------------------------------------------------------------
# BERTScore
# ---------------------------------------------------------------------------


def test_compute_bertscore_with_injected_scorer_aggregates_corpus_means():
    scorer = FakeScorer([0.8, 1.0], [0.6, 1.0], [0.7, 1.0])
    result = compute_bertscore(
        ["a", "b"], ["a", "c"], model_type="fake-model", device="cpu", batch_size=4, scorer=scorer
    )
    assert scorer.calls == [(["a", "b"], ["a", "c"])]
    assert result["metric"] == "bertscore"
    assert result["metric_type"] == "automatic_model_based"
    assert result["count"] == 2
    assert result["precision"] == pytest.approx(0.9)
    assert result["recall"] == pytest.approx(0.8)
    assert result["f1"] == pytest.approx(0.85)
    assert result["model_type"] == "fake-model"
    assert result["device"] == "cpu"
    assert result["batch_size"] == 4
    assert result["implementation"] == "injected"


def test_compute_bertscore_accepts_plain_float_scorers():
    class FloatScorer:
        def score(self, predictions, references):
            return [0.5, 0.7], [0.4, 0.8], [0.45, 0.75]

    result = compute_bertscore(["a", "b"], ["a", "b"], scorer=FloatScorer())
    assert result["precision"] == pytest.approx(0.6)
    assert result["recall"] == pytest.approx(0.6)
    assert result["f1"] == pytest.approx(0.6)


def test_compute_bertscore_validates_inputs_and_reports_missing_dependency(monkeypatch):
    scorer = FakeScorer([1.0], [1.0], [1.0])
    with pytest.raises(ValueError, match="至少一条样本"):
        compute_bertscore([], [], scorer=scorer)
    with pytest.raises(ValueError, match="数量不一致"):
        compute_bertscore(["a", "b"], ["a"], scorer=scorer)

    monkeypatch.setitem(sys.modules, "bert_score", None)
    with pytest.raises(RuntimeError, match=r"bert-score|\.\[eval\]"):
        compute_bertscore(["a"], ["b"])


def test_bertscore_module_cli_with_injected_scorer_not_applicable_but_cli_reports_missing_dep(tmp_path, capsys, monkeypatch):
    preds, refs = _score_inputs(tmp_path)
    monkeypatch.setitem(sys.modules, "bert_score", None)
    rc = main(["bertscore", str(preds), str(refs)])
    assert rc == 1
    assert "BERTScore" in capsys.readouterr().err


@pytest.mark.skipif(
    os.environ.get("FINETUNE_LAB_RUN_BERTSCORE_INTEGRATION") != "1",
    reason="真实 BERTScore 模型集成测试默认跳过（需要下载模型）；设置 FINETUNE_LAB_RUN_BERTSCORE_INTEGRATION=1 后运行",
)
def test_real_bertscore_model_integration_optional():
    pytest.importorskip("bert_score")
    result = compute_bertscore(
        ["Retrieval augmented generation"], ["Retrieval augmented generation"], model_type="distilbert-base-uncased"
    )
    assert result["implementation"] == "bert_score.BERTScorer"
    assert 0.0 <= result["f1"] <= 1.0


# ---------------------------------------------------------------------------
# Evaluation schema: automatic metrics vs human samples
# ---------------------------------------------------------------------------


def test_score_files_defaults_to_em_and_f1_only(tmp_path):
    preds, refs = _score_inputs(tmp_path)
    result = score_files(preds, refs)
    assert result["schema_version"] == 2
    assert result["count"] == 2
    assert result["automatic_metrics"]["exact_match"] == pytest.approx(0.5)
    assert result["automatic_metrics"]["bertscore"] is None
    assert result["metric_sources"]["bertscore"] == "not_computed"
    assert result["human_samples"] == []
    # legacy flat keys are preserved for existing report consumers
    assert result["exact_match"] == pytest.approx(0.5) and "token_f1" in result


def test_score_files_with_fake_bertscore_and_human_samples(tmp_path):
    preds, refs = _score_inputs(tmp_path)
    human_path = _write_jsonl(
        tmp_path / "human.jsonl",
        [{"instruction": "What is RAG?", "prediction": "Retrieval augmented generation", "reviewer": "alice", "preference": "tie"}],
    )
    baseline = score_files(preds, refs)
    scorer = FakeScorer([0.9, 0.7], [0.8, 0.6], [0.85, 0.65])
    result = score_files(preds, refs, bertscore=True, bertscore_scorer=scorer, human_samples_path=human_path)

    assert result["automatic_metrics"]["exact_match"] == baseline["automatic_metrics"]["exact_match"]
    assert result["automatic_metrics"]["token_f1"] == baseline["automatic_metrics"]["token_f1"]
    bert = result["automatic_metrics"]["bertscore"]
    assert bert["f1"] == pytest.approx(0.75) and bert["implementation"] == "injected"
    assert bert["metric_type"] == "automatic_model_based"
    assert result["metric_sources"] == {
        "exact_match": "automatic",
        "token_f1": "automatic",
        "bertscore": "automatic_model_based",
        "human_samples": "manual_optional",
    }
    assert result["count"] == 2  # human samples are not part of automatic metric computation
    assert result["human_samples"] == [
        {"instruction": "What is RAG?", "prediction": "Retrieval augmented generation", "reviewer": "alice", "preference": "tie"}
    ]
    assert "human_samples" not in baseline["automatic_metrics"]


def test_load_human_samples_and_cli_score(tmp_path, capsys, monkeypatch):
    preds, refs = _score_inputs(tmp_path)
    human_path = _write_jsonl(tmp_path / "human.jsonl", [{"sample_id": 1, "verdict": "better"}])
    assert load_human_samples(human_path) == [{"sample_id": 1, "verdict": "better"}]


    out_path = tmp_path / "reports" / "eval_v2.json"
    rc = main(["score", str(preds), str(refs), "--human-samples", str(human_path), "--out", str(out_path)])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(out_path.read_text(encoding="utf-8"))
    assert printed["schema_version"] == 2
    assert printed["human_samples"] == [{"sample_id": 1, "verdict": "better"}]
    assert printed["automatic_metrics"]["bertscore"] is None

    monkeypatch.setitem(sys.modules, "bert_score", None)
    rc = main(["score", str(preds), str(refs), "--bertscore"])
    assert rc == 1
    assert "BERTScore" in capsys.readouterr().err


def test_build_result_records_extra_metadata():
    result = build_result(
        "generate",
        ["a"],
        ["a"],
        extra={"predictions": [{"instruction": "q", "prediction": "a"}]},
    )
    assert result["mode"] == "generate"
    assert result["automatic_metrics"]["exact_match"] == 1.0
    assert result["predictions"] == [{"instruction": "q", "prediction": "a"}]


# ---------------------------------------------------------------------------
# LLM-as-judge
# ---------------------------------------------------------------------------


def _judge_inputs(tmp_path: Path):
    preds = _write_jsonl(
        tmp_path / "preds.jsonl",
        [
            {"instruction": "What is RAG?", "output": "Retrieval augmented generation"},
            {"instruction": "Name a primary color.", "output": "Green"},
        ],
    )
    refs = _write_jsonl(
        tmp_path / "refs.jsonl",
        [
            {"instruction": "What is RAG?", "output": "Retrieval augmented generation."},
            {"instruction": "Name a primary color.", "output": "Red"},
        ],
    )
    return preds, refs


def test_build_messages_and_parse_judge_response():
    messages = build_judge_messages(
        {"instruction": "Q?", "input": "", "output": "A"},
        {"instruction": "Q?", "input": "", "output": "B"},
    )
    assert messages[0]["role"] == "system" and "JSON" in messages[0]["content"]
    assert "Q?" in messages[1]["content"] and "A" in messages[1]["content"] and "B" in messages[1]["content"]

    assert parse_judge_response('{"score": 4, "rationale": "close"}') == (4.0, "close")
    assert parse_judge_response('```json\n{"score": 2, "rationale": "wrong"}\n```') == (2.0, "wrong")
    with pytest.raises(ValueError, match="没有包含 score"):
        parse_judge_response("not json at all")
    with pytest.raises(ValueError, match="score"):
        parse_judge_response('{"score": 9, "rationale": "out of range"}')
    with pytest.raises(ValueError, match="score"):
        parse_judge_response('{"rationale": "missing score"}')


def test_judge_pairs_with_fake_chat_fn_reports_usage_and_cost(tmp_path):
    preds, refs = _judge_inputs(tmp_path)
    calls = []

    def fake_chat(messages, **kwargs):
        calls.append((messages, kwargs))
        content = '{"score": 5, "rationale": "matches"}' if "RAG" in messages[1]["content"] else '{"score": 3, "rationale": "different color"}'
        return {
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        }

    report = judge_files(
        preds,
        refs,
        api_key="sk-unit-test-secret",
        base_url="https://example.invalid/v1",
        model="fake-judge",
        price_input_per_1m=1.0,
        price_output_per_1m=2.0,
        chat_fn=fake_chat,
    )
    assert len(calls) == 2
    assert calls[0][1] == {
        "model": "fake-judge",
        "api_key": "sk-unit-test-secret",
        "base_url": "https://example.invalid/v1",
        "temperature": 0.0,
        "timeout": 60.0,
    }
    assert report["schema_version"] == 1 and report["metric"] == "llm_as_judge"
    assert report["automatic_metrics"] is False and report["metric_type"] == "llm_as_judge"
    assert report["count"] == 2
    assert [item["score"] for item in report["items"]] == [5.0, 3.0]
    assert [item["rationale"] for item in report["items"]] == ["matches", "different color"]
    assert report["mean_score"] == 4.0 and report["min_score"] == 3.0 and report["max_score"] == 5.0
    assert report["usage"] == {"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220}
    assert report["usage_reported_items"] == 2
    assert report["estimated_cost_usd"] == pytest.approx(2 * (100 / 1_000_000 * 1.0 + 10 / 1_000_000 * 2.0))
    assert report["model"] == "fake-judge" and report["base_url"] == "https://example.invalid/v1"
    assert "sk-unit-test-secret" not in json.dumps(report)


def test_judge_cost_is_none_without_prices_or_usage(tmp_path):
    preds, refs = _judge_inputs(tmp_path)
    response = {"choices": [{"message": {"content": '{"score": 4, "rationale": "ok"}'}}]}

    no_prices = judge_files(preds, refs, api_key="k", chat_fn=lambda messages, **kwargs: response)
    assert no_prices["usage"] is None and no_prices["usage_reported_items"] == 0
    assert no_prices["estimated_cost_usd"] is None

    no_usage = judge_files(
        preds, refs, api_key="k", price_input_per_1m=1.0, price_output_per_1m=1.0, chat_fn=lambda messages, **kwargs: response
    )
    assert no_usage["usage"] is None and no_usage["estimated_cost_usd"] is None
    assert no_usage["pricing"] == {"input_per_1m_tokens_usd": 1.0, "output_per_1m_tokens_usd": 1.0}

    with pytest.raises(ValueError, match="同时提供"):
        judge_files(preds, refs, api_key="k", price_input_per_1m=1.0, chat_fn=lambda messages, **kwargs: response)
    with pytest.raises(ValueError, match="负数"):
        judge_files(preds, refs, api_key="k", price_input_per_1m=-1.0, price_output_per_1m=1.0, chat_fn=lambda messages, **kwargs: response)


def test_judge_validation_errors(tmp_path, monkeypatch):
    preds, refs = _judge_inputs(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        judge_files(preds, refs)

    bad_score = {"choices": [{"message": {"content": '{"score": 7, "rationale": "x"}'}}]}
    with pytest.raises(ValueError, match="score"):
        judge_files(preds, refs, api_key="k", chat_fn=lambda messages, **kwargs: bad_score)
    with pytest.raises(ValueError, match="无法解析"):
        judge_files(preds, refs, api_key="k", chat_fn=lambda messages, **kwargs: {"choices": [{"message": {"content": "nope"}}]})

    with pytest.raises(ValueError, match="条数不一致"):
        judge_pairs([{"instruction": "q"}], [], model="m", api_key="k", chat_fn=lambda messages, **kwargs: bad_score)
    with pytest.raises(ValueError, match="limit"):
        judge_files(preds, refs, api_key="k", limit=0, chat_fn=lambda messages, **kwargs: bad_score)


def test_cli_judge_with_fake_fn_and_missing_key(tmp_path, capsys, monkeypatch):
    preds, refs = _judge_inputs(tmp_path)
    secret = "sk-cli-secret-value"
    monkeypatch.setenv("OPENAI_API_KEY", secret)

    def fake_chat(messages, **kwargs):
        return {"choices": [{"message": {"content": '{"score": 4, "rationale": "ok"}'}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

    monkeypatch.setattr(llm_judge, "request_chat_completion", fake_chat)
    out = tmp_path / "judge.json"
    rc = main(["judge", str(preds), str(refs), "--limit", "1", "--out", str(out)])
    assert rc == 0
    stdout = capsys.readouterr().out
    report = json.loads(stdout)
    assert report["count"] == 1 and report["mean_score"] == 4.0
    assert secret not in stdout and secret not in out.read_text(encoding="utf-8")
    assert json.loads(out.read_text(encoding="utf-8"))["metric"] == "llm_as_judge"

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    rc = main(["judge", str(preds), str(refs)])
    assert rc == 1
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_request_chat_completion_against_local_loopback_server(tmp_path, monkeypatch):
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
            payload = {
                "choices": [{"message": {"content": '{"score": 4, "rationale": "close enough"}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55},
            }
            data = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}/v1"
        preds, refs = _judge_inputs(tmp_path)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-loopback-test")
        report = judge_files(preds, refs, base_url=base_url, model="local-judge", limit=1)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert len(received) == 1
    assert received[0]["path"] == "/v1/chat/completions"
    assert received[0]["auth"] == "Bearer sk-loopback-test"
    assert received[0]["body"]["model"] == "local-judge"
    assert received[0]["body"]["messages"][0]["role"] == "system"
    assert report["mean_score"] == 4.0 and report["items"][0]["rationale"] == "close enough"
    assert report["usage"]["total_tokens"] == 55


def test_request_chat_completion_errors(monkeypatch):
    with pytest.raises(RuntimeError, match="API Key"):
        request_chat_completion([{"role": "user", "content": "hi"}], model="m", api_key="")
    with pytest.raises(RuntimeError, match="网络"):
        request_chat_completion(
            [{"role": "user", "content": "hi"}], model="m", api_key="k", base_url="http://127.0.0.1:1/v1", timeout=1.0
        )
