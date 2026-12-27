# finetune-lab

小模型 LoRA / QLoRA 微调与评测实验项目：提供可复现的配置、数据格式化、训练/评测脚本和合成指令数据，目标是在消费级 GPU（如 RTX 3070 8GB）上完成一个小模型的完整微调闭环。

- 当前状态：**训练/评测代码与 5 个单元测试已就绪；真实 GPU 训练结果待 RTX 3070 运行后提交**（见 Issue，绝不预填指标）
- 默认模型：`Qwen/Qwen2.5-0.5B-Instruct`
- 默认方法：4-bit NF4 QLoRA（`r=8, alpha=16`，7 个投影层），`max_seq_len=512`

## 覆盖内容

| 模块 | 文件 | 说明 |
| --- | --- | --- |
| 配置 | `configs/qlora_qwen05b.json`、`src/finetune_lab/config.py` | QLoRA 超参数、校验、JSON 加载 |
| 数据 | `data/sample_instructions.jsonl`、`src/finetune_lab/data.py` | 合成指令数据；加载、校验、chat/文本格式化、确定性切分 |
| 训练 | `src/finetune_lab/train_qlora.py` | 4-bit 加载、LoRA 注入、仅对 answer 计算 loss、保存适配器与 summary；支持 `--dry-run` |
| 评测 | `src/finetune_lab/evaluate.py`、`metrics.py` | 预测文件打分（Exact Match / Token F1，CPU 可跑）；加载适配器生成评测（GPU） |
| CLI | `src/finetune_lab/cli.py` | `finetune-lab info / plan / score` |
| 测试 | `tests/` | 配置校验、数据格式化与切分、指标、CLI 与打分 |

## 快速开始（无需 GPU）

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                         # 5 个测试，纯 CPU
finetune-lab info
finetune-lab plan                 # 检查数据与训练配置，不加载模型
```

## 在 RTX 3070 上运行 QLoRA

需要 NVIDIA GPU、Linux 或 WSL2、Python 3.10–3.12：

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[train]"

# 1) 先 dry-run 确认数据
python -m finetune_lab.train_qlora --config configs/qlora_qwen05b.json --dry-run

# 2) 正式训练（Qwen2.5-0.5B-Instruct 4-bit QLoRA，8GB 显存足够）
python -m finetune_lab.train_qlora --config configs/qlora_qwen05b.json

# 3) 用适配器生成并打分
python -m finetune_lab.evaluate \
  --config configs/qlora_qwen05b.json \
  --eval-file data/sample_instructions.jsonl --limit 4 \
  --out results/eval.json
```

也可以直接运行 `scripts/run_qlora_3070.sh`。完整步骤、检查清单与给 DSH 的任务说明见 [docs/RTX3070_QLORA_RUNBOOK.md](docs/RTX3070_QLORA_RUNBOOK.md)。

> 首次运行会下载 Qwen2.5-0.5B-Instruct（约 1GB）以及 bitsandbytes 等依赖；模型权重与 `outputs/` 不提交到仓库，只提交适配器评测结果与配置。

## 设计说明

- **只在 answer 上计算 loss**：prompt 部分的 label 设为 `-100`，避免模型学习复述指令。
- **4-bit QLoRA**：`BitsAndBytesConfig` 使用 NF4 + double quant，LoRA 注入 7 个投影层；显存占用低，适合 8GB 显卡。
- **无 GPU 也能验证流程**：配置/数据/指标/打分全部是纯 Python，`--dry-run` 与 `finetune-lab plan` 可在 CI 中运行；训练与生成依赖懒加载。
- **数据合成**：`data/sample_instructions.jsonl` 为 16 条合成问答（RAG、优化、Agent、量化等主题），仅用于验证流程，不来自公司数据，也不代表模型真实能力。
- **评测口径**：当前用 Exact Match 与 Token F1 做快速回归；后续可加入 BERTScore / LLM-as-judge，并补充通用能力退化检查。

## 已知限制

- 真实 GPU 训练结果尚未提交；没有 GPU 的机器只能跑测试与 dry-run。
- 16 条合成样本太少，只能验证训练链路，不能得出模型效果结论。
- 仅支持单卡训练；未实现多轮对话模板、数据去重、评测集污染检查。
- 训练脚本使用 `transformers.Trainer` 而不是 TRL 的 SFTTrainer，避免额外 API 变动；chat 模板后续可接入 `tokenizer.apply_chat_template`。

## License

[MIT](LICENSE) © 2026 Chenglin Du
