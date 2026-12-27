"""QLoRA training entry point for small instruction-tuned models.

Heavy dependencies (torch / transformers / peft / datasets / bitsandbytes) are
imported lazily so ``--dry-run`` and the unit tests work without a GPU stack.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import QLoRAConfig
from .data import format_prompt, load_jsonl, split_records, to_chat_messages


def build_plan(config: QLoRAConfig) -> dict:
    records = load_jsonl(config.dataset_path)
    train_records, eval_records = split_records(records, config.eval_ratio, config.seed)
    return {
        "mode": "dry-run",
        "config": config.to_dict(),
        "train_examples": len(train_records),
        "eval_examples": len(eval_records),
        "sample_prompt": format_prompt(train_records[0])[:240],
        "sample_messages": to_chat_messages(train_records[0]),
        "required_packages": ["torch", "transformers", "peft", "datasets", "accelerate", "bitsandbytes"],
        "note": "真实训练需要 NVIDIA GPU；在 RTX 3070 上按 docs/RTX3070_QLORA_RUNBOOK.md 运行。",
    }


def _tokenize_example(example: dict, tokenizer, max_seq_len: int) -> dict:
    prompt = format_prompt(example)
    answer = str(example.get("output", "")).strip()
    # 对 prompt 部分做 mask，只在 answer 上计算 loss。
    prompt_ids = tokenizer(prompt + "\n", add_special_tokens=False, truncation=True, max_length=max_seq_len)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False, truncation=True, max_length=max_seq_len)["input_ids"]
    input_ids = (prompt_ids + answer_ids)[:max_seq_len]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_seq_len]
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def train(config: QLoRAConfig) -> dict:
    """Run QLoRA training. Requires the `train` extra and an NVIDIA GPU."""
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForSeq2Seq,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError(
            "缺少训练依赖，请执行 `pip install -e '.[train]'`（需要 NVIDIA GPU 与 bitsandbytes）"
        ) from exc

    records = load_jsonl(config.dataset_path)
    train_records, eval_records = split_records(records, config.eval_ratio, config.seed)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = BitsAndBytesConfig(
        load_in_4bit=config.load_in_4bit,
        bnb_4bit_quant_type=config.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=getattr(torch, config.bnb_4bit_compute_dtype),
        bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        quantization_config=quant_config if config.load_in_4bit else None,
        device_map="auto",
        torch_dtype=getattr(torch, config.bnb_4bit_compute_dtype),
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    def tokenize_batch(batch: dict) -> dict:
        rows = [_tokenize_example({k: batch[k][i] for k in batch}, tokenizer, config.max_seq_len) for i in range(len(batch["instruction"]))]
        return {
            "input_ids": [row["input_ids"] for row in rows],
            "attention_mask": [row["attention_mask"] for row in rows],
            "labels": [row["labels"] for row in rows],
        }

    train_ds = Dataset.from_list(train_records).map(tokenize_batch, batched=True, remove_columns=list(train_records[0].keys()))
    eval_ds = None
    if eval_records:
        eval_ds = Dataset.from_list(eval_records).map(tokenize_batch, batched=True, remove_columns=list(eval_records[0].keys()))

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        save_total_limit=2,
        seed=config.seed,
        bf16=False,
        fp16=True,
        report_to=[],
        remove_unused_columns=False,
    )
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
    )
    result = trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    summary = {
        "model_name": config.model_name,
        "output_dir": str(output_dir),
        "train_examples": len(train_records),
        "eval_examples": len(eval_records),
        "train_loss": getattr(result, "training_loss", None),
        "global_step": getattr(result, "global_step", None),
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QLoRA training for small instruction models")
    parser.add_argument("--config", default="configs/qlora_qwen05b.json")
    parser.add_argument("--dry-run", action="store_true", help="只检查数据与配置，不加载模型")
    args = parser.parse_args(argv)
    config = QLoRAConfig.from_json(args.config)
    if args.dry_run:
        print(json.dumps(build_plan(config), ensure_ascii=False, indent=2))
        return 0
    summary = train(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
