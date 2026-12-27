from __future__ import annotations

import json

import pytest

from finetune_lab.config import QLoRAConfig
from finetune_lab.data import dataset_stats, format_prompt, load_jsonl, split_records, to_chat_messages
from finetune_lab.metrics import evaluate_predictions, exact_match, normalize_text, token_f1


def test_config_loads_and_validates():
    config = QLoRAConfig.from_json("configs/qlora_qwen05b.json")
    assert config.model_name == "Qwen/Qwen2.5-0.5B-Instruct"
    assert config.load_in_4bit is True
    assert "q_proj" in config.target_modules
    with pytest.raises(ValueError):
        QLoRAConfig(lora_r=0).validate()
    with pytest.raises(ValueError):
        QLoRAConfig(bnb_4bit_quant_type="int8").validate()


def test_dataset_format_and_split():
    records = load_jsonl("data/sample_instructions.jsonl")
    assert len(records) >= 10
    prompt = format_prompt(records[0])
    assert "### 指令" in prompt and "### 回答" in prompt
    messages = to_chat_messages(records[0])
    assert messages[0]["role"] == "user" and messages[1]["role"] == "assistant"
    train, eval_ = split_records(records, 0.2, 42)
    assert len(train) + len(eval_) == len(records)
    assert len(eval_) >= 1 and len(train) >= 1
    stats = dataset_stats(records)
    assert stats["count"] == len(records)
    assert stats["avg_output_chars"] > 0


def test_metrics():
    assert normalize_text("你好，世界！ ") == "你好 世界"
    assert exact_match("RAG 是检索增强生成。", "rag 是检索增强生成") == 1.0
    assert token_f1("a b c", "a b d") == pytest.approx(2 * (2 / 3) * (2 / 3) / (4 / 3))
    result = evaluate_predictions(["a b", "x"], ["a b", "y"])
    assert result["count"] == 2
    assert 0 <= result["exact_match"] <= 1 and 0 <= result["token_f1"] <= 1
    with pytest.raises(ValueError):
        evaluate_predictions(["a"], ["a", "b"])
