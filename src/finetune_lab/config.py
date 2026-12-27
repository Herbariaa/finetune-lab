"""QLoRA configuration loading and validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass
class QLoRAConfig:
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    dataset_path: str = "data/sample_instructions.jsonl"
    eval_ratio: float = 0.2
    output_dir: str = "outputs/qwen05b-qlora"
    max_seq_len: int = 512
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(DEFAULT_TARGET_MODULES))
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True
    num_train_epochs: float = 2.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    logging_steps: int = 5
    save_steps: int = 50
    seed: int = 42

    def validate(self) -> "QLoRAConfig":
        if not self.model_name.strip():
            raise ValueError("model_name 不能为空")
        if self.max_seq_len < 32:
            raise ValueError("max_seq_len 至少为 32")
        if self.lora_r < 1 or self.lora_alpha < 1:
            raise ValueError("lora_r / lora_alpha 必须为正整数")
        if not 0.0 <= self.lora_dropout < 1.0:
            raise ValueError("lora_dropout 必须在 [0, 1) 内")
        if not 0.0 <= self.eval_ratio < 1.0:
            raise ValueError("eval_ratio 必须在 [0, 1) 内")
        if self.bnb_4bit_quant_type not in {"nf4", "fp4"}:
            raise ValueError("bnb_4bit_quant_type 只能是 nf4 或 fp4")
        if self.bnb_4bit_compute_dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError("bnb_4bit_compute_dtype 只能是 bfloat16 / float16 / float32")
        if not self.target_modules:
            raise ValueError("target_modules 不能为空")
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "QLoRAConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data).validate()
