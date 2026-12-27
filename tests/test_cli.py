from __future__ import annotations

import json

from finetune_lab.cli import main
from finetune_lab.evaluate import score_files


def test_cli_info_and_plan(capsys):
    assert main(["info"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["config"]["model_name"].startswith("Qwen")
    assert data["train"] + data["eval"] == 16

    assert main(["plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "dry-run"
    assert plan["train_examples"] + plan["eval_examples"] == 16
    assert "### 指令" in plan["sample_prompt"]


def test_score_files(tmp_path):
    preds = tmp_path / "preds.jsonl"
    refs = tmp_path / "refs.jsonl"
    preds.write_text(
        json.dumps({"instruction": "q1", "output": "hello world"}) + "\n"
        + json.dumps({"instruction": "q2", "output": "foo bar"}) + "\n",
        encoding="utf-8",
    )
    refs.write_text(
        json.dumps({"instruction": "q1", "output": "hello world"}) + "\n"
        + json.dumps({"instruction": "q2", "output": "foo baz"}) + "\n",
        encoding="utf-8",
    )
    result = score_files(preds, refs)
    assert result["count"] == 2
    assert result["exact_match"] == 0.5
    assert 0 < result["token_f1"] < 1
