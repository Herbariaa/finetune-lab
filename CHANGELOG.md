# Changelog

## Unreleased

- [ ] Run QLoRA training + evaluation on RTX 3070 and commit results/eval.json (#1)
- [ ] Add public dataset adapters and contamination checks (#2)
- [ ] Add BERTScore / LLM-as-judge evaluation (#3)

## v0.1.0 — 2026-12-27

- Initial public release: QLoRA config/validation, synthetic 16-example instruction dataset, prompt/chat formatting, deterministic split, QLoRA training script (4-bit NF4, LoRA on 7 projection layers, answer-only loss), adapter generation evaluation, Exact Match / Token F1 scoring, CLI (`info` / `plan` / `score`), RTX 3070 runbook and 5 unit tests.
