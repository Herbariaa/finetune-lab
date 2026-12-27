# RTX 3070 QLoRA runbook（给协作者 / DSH）

目标：在 RTX 3070 8GB（`sm_86`）上对 `Qwen/Qwen2.5-0.5B-Instruct` 做 4-bit QLoRA 微调，提交真实训练摘要与评测结果。

> 只提交真实结果。依赖安装失败、OOM 或模型下载失败时，记录报错并开 Issue/PR 说明，不要编造指标。

## 环境

- WSL2 Ubuntu 22.04 / 24.04（Windows 推荐）或原生 Linux
- `nvidia-smi` 显示 RTX 3070 8GB；关闭其他占显存程序
- Python 3.10–3.12

```bash
git clone https://github.com/Herbariaa/finetune-lab.git
cd finetune-lab
git checkout -b bench/rtx3070-qlora
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[train]"
pip install -e ".[dev]"
```

## 运行

```bash
pytest -q
python -m finetune_lab.train_qlora --config configs/qlora_qwen05b.json --dry-run
python -m finetune_lab.train_qlora --config configs/qlora_qwen05b.json
python -m finetune_lab.evaluate \
  --config configs/qlora_qwen05b.json \
  --eval-file data/sample_instructions.jsonl --limit 4 \
  --out results/eval.json
```

检查：

- `outputs/qwen05b-qlora/training_summary.json` 中 `train_examples` / `eval_examples` 合理，`train_loss` 为有限值；
- `results/eval.json` 包含 `exact_match`、`token_f1` 与 `predictions`；
- 若 OOM：降低 `max_seq_len`（如 256）、提高 `gradient_accumulation_steps`、确认没有其他进程占用显存；
- 若 bitsandbytes 安装失败：记录 CUDA / Python / 报错；不要改用未量化的全量训练冒充 QLoRA。

## 提交 PR

```bash
git add results/eval.json
git commit -m "bench: add RTX 3070 QLoRA results for Qwen2.5-0.5B"
git push -u origin bench/rtx3070-qlora
```

只提交 `results/eval.json`（以及必要的文档修正）；不要提交 `.venv/`、`outputs/` 权重或 Hugging Face 缓存。PR 正文附：环境、命令、训练步数/耗时、loss、EM/F1 与备注。

## 给 DSH 的任务说明（可复制）

```text
请帮我完成 finetune-lab 的 RTX 3070 QLoRA 微调任务。

仓库：https://github.com/Herbariaa/finetune-lab
先阅读 docs/RTX3070_QLORA_RUNBOOK.md 与 Issue #1。我的机器是 RTX 3070 8GB（WSL2 Ubuntu）。

要求：
1. 克隆仓库并创建分支 bench/rtx3070-qlora，不要直接修改 main。
2. 检查 nvidia-smi、Python 版本；创建虚拟环境并安装 `.[train]` 与 `.[dev]`。
3. 先运行 pytest -q 与 `python -m finetune_lab.train_qlora --config configs/qlora_qwen05b.json --dry-run`。
4. 按 runbook 运行 QLoRA 训练与评测，生成 outputs/qwen05b-qlora/training_summary.json 与 results/eval.json。
5. 检查训练 loss 与评测 EM/F1 为有限值；如 OOM 按 runbook 降 max_seq_len 后重试，并记录。
6. 只提交 results/eval.json（不要提交 outputs/ 权重、.venv/ 或缓存），推送分支并创建到 main 的 PR，引用 Issue #1。
7. 如果安装失败或 OOM 无法解决，停下并贴完整错误与环境，不要编造训练/评测结果。
```
