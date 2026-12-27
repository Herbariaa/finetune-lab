#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[train]"

python -m finetune_lab.train_qlora --config configs/qlora_qwen05b.json
python -m finetune_lab.evaluate --config configs/qlora_qwen05b.json \
  --eval-file data/sample_instructions.jsonl --limit 4 --out results/eval.json
