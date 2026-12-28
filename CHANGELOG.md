# Changelog

## Unreleased

- [ ] Run QLoRA training + evaluation on RTX 3070 and commit results/eval.json (#1)

## v0.2.0 — 2026-12-29

- [x] Add public dataset adapters and contamination checks (#2): offline `finetune-lab convert` for local Stanford Alpaca (`instruction` / `input` / `output`) and Databricks Dolly 15k (`instruction` / `context` / `response`) files, normalized to the project JSONL schema with deterministic `--sample` / `--seed`, `--limit` and `--dedupe`; `finetune-lab dedupe` and `finetune-lab check-contamination` report within-split normalized-exact duplicates, train/eval prompt-key exact overlap and character n-gram Jaccard near duplicates (with `--fail-on-collision`); README documents source URLs, licenses (Alpaca data CC BY-NC 4.0, Dolly CC BY-SA 3.0 — not Apache-2.0) and preprocessing commands; tiny synthetic fixtures and unit tests, no public or company data committed.
- [x] Add BERTScore / LLM-as-judge evaluation (#3): optional `eval` extra (`bert-score>=0.3.13`), CPU-capable BERTScore (or `finetune-lab bertscore`), lazy model loading and injectable scorer; evaluation report `schema_version` 2 separates `automatic_metrics` (`exact_match`, `token_f1`, `bertscore`) from optional `human_samples` while keeping legacy top-level `exact_match` / `token_f1`; optional `finetune-lab judge` calls an OpenAI-compatible chat completions API with a user-provided key (env var, never written to the report), 1–5 rubric, usage aggregation and optional cost estimate; docs cover metric definitions, cost and limits. Real BERTScore model and real judge APIs are not exercised in CI/tests (fake scorers, fake chat_fn and loopback mock only); `.[eval]` installed in a temporary venv, but the real BERTScore run was aborted because the model download was too slow, so no real BERTScore scores are committed.
- [x] Ran a real 4-bit QLoRA training + generation evaluation on an AutoDL RTX 4090 24GB and committed `results/eval.json` and `results/training_summary_rtx4090.json`; this is RTX 4090 evidence and does not close the RTX 3070 issue (#1). `results/eval.json` is kept as the historical v0.1.0-schema report.
- CLI additions: `convert`, `dedupe`, `check-contamination`, `bertscore`, `judge`; new modules `adapters.py`, `contamination.py`, `bertscore_metric.py`, `llm_judge.py`; 32 unit tests (31 pass by default, 1 real-BERTScore integration test skipped).

## v0.1.0 — 2026-12-27

- Initial public release: QLoRA config/validation, synthetic 16-example instruction dataset, prompt/chat formatting, deterministic split, QLoRA training script (4-bit NF4, LoRA on 7 projection layers, answer-only loss), adapter generation evaluation, Exact Match / Token F1 scoring, CLI (`info` / `plan` / `score`), RTX 3070 runbook and 5 unit tests.
