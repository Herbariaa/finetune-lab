# finetune-lab

小模型 LoRA / QLoRA 微调与评测实验项目：提供可复现的配置、数据格式化、训练/评测脚本和合成指令数据，目标是在消费级 GPU（如 RTX 3070 8GB）上完成一个小模型的完整微调闭环。

- 当前状态：**训练/评测代码与 5 个单元测试已就绪；已在 AutoDL RTX 4090 24GB 上完成一次真实 4-bit QLoRA 训练与生成评测**，结果见 [results/eval.json](results/eval.json) 与 [results/training_summary_rtx4090.json](results/training_summary_rtx4090.json)。Issue #1 指定的是 RTX 3070，仍保持开放等待 3070 运行，不用 4090 结果代替。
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

## 真实 GPU 结果（RTX 4090 24GB，流程验证）

在 AutoDL 单卡 RTX 4090 24GB（驱动 580.105.08）上实际运行了一次配置 `configs/qlora_qwen05b.json`：

| 项目 | 实测值 |
| --- | --- |
| 环境 | Python 3.12.3、PyTorch 2.5.1+cu124、CUDA 12.4.131、transformers 4.48.3、peft 0.14.0、bitsandbytes 0.50.2 |
| 模型与量化 | Qwen2.5-0.5B-Instruct，本地镜像目录加载；4-bit NF4、double quant、bfloat16 compute |
| 数据切分 | 13 条训练 / 3 条验证（16 条合成样本，seed=42，eval_ratio=0.2） |
| 训练 | 2 epoch，batch=1，gradient accumulation=4，共 6 个 global step，耗时 6.2261 s |
| train_loss | 0.10015729752679665 |
| 生成评测 | 按 runbook 对 `data/sample_instructions.jsonl` 前 4 条生成，limit=4 |
| Exact Match / Token F1 | 0.0 / 0.06166666666666667 |

复现时仅把临时配置中的 `model_name` 指向从 ModelScope 下载的本地目录（其余参数不变），并在训练/评测时设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`：

```bash
python -m finetune_lab.train_qlora --config /path/to/qlora_local.json
python -m finetune_lab.evaluate \
  --config /path/to/qlora_local.json \
  --eval-file data/sample_instructions.jsonl --limit 4 \
  --out results/eval.json
```

这次运行证明代码、4-bit 量化、LoRA 注入、保存与生成评测链路能在真实 NVIDIA GPU 上跑通。它**不是** RTX 3070 的结果，也不代表模型效果：16 条合成样本、train_loss 0.10 与很低的 EM/Token F1 同时出现，说明样本太少时 loss 不能作为效果结论；评测前 4 条也没有严格取自验证切分。

## 设计说明

- **只在 answer 上计算 loss**：prompt 部分的 label 设为 `-100`，避免模型学习复述指令。
- **4-bit QLoRA**：`BitsAndBytesConfig` 使用 NF4 + double quant，LoRA 注入 7 个投影层；显存占用低，适合 8GB 显卡。
- **无 GPU 也能验证流程**：配置/数据/指标/打分全部是纯 Python，`--dry-run` 与 `finetune-lab plan` 可在 CI 中运行；训练与生成依赖懒加载。
- **数据合成**：`data/sample_instructions.jsonl` 为 16 条合成问答（RAG、优化、Agent、量化等主题），仅用于验证流程，不来自公司数据，也不代表模型真实能力。
- **评测口径**：当前用 Exact Match 与 Token F1 做快速回归；后续可加入 BERTScore / LLM-as-judge，并补充通用能力退化检查。

## 已知限制

- 已有 RTX 4090 的真实流程验证结果；指定的 RTX 3070 8GB 结果仍待运行。没有 GPU 的机器只能跑测试与 dry-run。
- 16 条合成样本太少，只能验证训练链路，不能得出模型效果结论。
- 仅支持单卡训练；未实现多轮对话模板、数据去重、评测集污染检查。
- 训练脚本使用 `transformers.Trainer` 而不是 TRL 的 SFTTrainer，避免额外 API 变动；chat 模板后续可接入 `tokenizer.apply_chat_template`。

## License

[MIT](LICENSE) © 2026 Chenglin Du
