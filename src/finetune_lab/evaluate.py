"""Evaluate saved answers (CPU) or run generation with a trained adapter (GPU).

Result schema (version 2) separates automatic metrics from optional manual
samples:

* ``automatic_metrics`` holds ``exact_match`` / ``token_f1`` and, when
  requested with ``--bertscore``, ``bertscore`` (or ``None`` when not computed).
* ``human_samples`` holds unaggregated manual examples loaded from
  ``--human-samples``; they never contribute to automatic metrics.
* Top-level ``exact_match`` / ``token_f1`` remain as legacy aliases.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .bertscore_metric import (
    DEFAULT_BERTSCORE_BATCH_SIZE,
    DEFAULT_BERTSCORE_DEVICE,
    DEFAULT_BERTSCORE_MODEL,
    compute_bertscore,
)
from .data import format_prompt, load_jsonl
from .metrics import evaluate_predictions

RESULT_SCHEMA_VERSION = 2


def load_human_samples(path: str | Path) -> list[dict[str, Any]]:
    """Load optional manual review samples (JSONL of arbitrary JSON objects)."""
    samples: list[dict[str, Any]] = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            sample = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no} 不是合法 JSON：{exc}") from exc
        if not isinstance(sample, dict):
            raise ValueError(f"{path}:{line_no} 不是 JSON 对象")
        samples.append(sample)
    if not samples:
        raise ValueError(f"{path} 没有数据")
    return samples


def build_result(
    mode: str,
    predictions: Sequence[str],
    references: Sequence[str],
    *,
    bertscore: bool = False,
    bertscore_model: str = DEFAULT_BERTSCORE_MODEL,
    bertscore_device: str = DEFAULT_BERTSCORE_DEVICE,
    bertscore_batch_size: int = DEFAULT_BERTSCORE_BATCH_SIZE,
    bertscore_num_layers: int | None = None,
    bertscore_rescale_with_baseline: bool = False,
    bertscore_lang: str = "en",
    bertscore_scorer: Any = None,
    human_samples: Sequence[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the version-2 evaluation result shared by scoring and generation."""
    base = evaluate_predictions(predictions, references)
    bertscore_result = None
    if bertscore and base["count"] > 0:
        bertscore_result = compute_bertscore(
            predictions,
            references,
            model_type=bertscore_model,
            device=bertscore_device,
            batch_size=bertscore_batch_size,
            num_layers=bertscore_num_layers,
            rescale_with_baseline=bertscore_rescale_with_baseline,
            lang=bertscore_lang,
            scorer=bertscore_scorer,
        )
    automatic_metrics = {
        "exact_match": base["exact_match"],
        "token_f1": base["token_f1"],
        "bertscore": bertscore_result,
    }
    result: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "mode": mode,
        "count": base["count"],
        # Legacy flat aliases kept for backward compatibility; prefer automatic_metrics.
        "exact_match": base["exact_match"],
        "token_f1": base["token_f1"],
        "automatic_metrics": automatic_metrics,
        "human_samples": list(human_samples) if human_samples else [],
        "metric_sources": {
            "exact_match": "automatic",
            "token_f1": "automatic",
            "bertscore": "automatic_model_based" if bertscore_result is not None else "not_computed",
            "human_samples": "manual_optional",
        },
    }
    if extra:
        result.update(extra)
    return result


def score_files(
    predictions_path: str | Path,
    references_path: str | Path,
    *,
    bertscore: bool = False,
    bertscore_model: str = DEFAULT_BERTSCORE_MODEL,
    bertscore_device: str = DEFAULT_BERTSCORE_DEVICE,
    bertscore_batch_size: int = DEFAULT_BERTSCORE_BATCH_SIZE,
    bertscore_num_layers: int | None = None,
    bertscore_rescale_with_baseline: bool = False,
    bertscore_lang: str = "en",
    bertscore_scorer: Any = None,
    human_samples_path: str | Path | None = None,
) -> dict[str, Any]:
    preds = load_jsonl(predictions_path)
    refs = load_jsonl(references_path)
    if len(preds) != len(refs):
        raise ValueError("predictions 与 references 条数不一致")
    human_samples = load_human_samples(human_samples_path) if human_samples_path else []
    return build_result(
        "score",
        [str(r.get("output", "")) for r in preds],
        [str(r.get("output", "")) for r in refs],
        bertscore=bertscore,
        bertscore_model=bertscore_model,
        bertscore_device=bertscore_device,
        bertscore_batch_size=bertscore_batch_size,
        bertscore_num_layers=bertscore_num_layers,
        bertscore_rescale_with_baseline=bertscore_rescale_with_baseline,
        bertscore_lang=bertscore_lang,
        bertscore_scorer=bertscore_scorer,
        human_samples=human_samples,
    )


def generate(
    config_path: str | Path,
    eval_path: str | Path,
    limit: int = 20,
    *,
    bertscore: bool = False,
    bertscore_model: str = DEFAULT_BERTSCORE_MODEL,
    bertscore_device: str = DEFAULT_BERTSCORE_DEVICE,
    bertscore_batch_size: int = DEFAULT_BERTSCORE_BATCH_SIZE,
    bertscore_num_layers: int | None = None,
    bertscore_rescale_with_baseline: bool = False,
    bertscore_lang: str = "en",
    bertscore_scorer: Any = None,
    human_samples_path: str | Path | None = None,
) -> dict[str, Any]:
    from .config import QLoRAConfig

    config = QLoRAConfig.from_json(config_path)
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("生成评测需要 `pip install -e '.[train]'`") from exc

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, config.output_dir)
    model.eval()
    rows = load_jsonl(eval_path)[:limit]
    human_samples = load_human_samples(human_samples_path) if human_samples_path else []
    predictions = []
    for row in rows:
        prompt = format_prompt(row).rsplit("### 回答", 1)[0] + "### 回答\n"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        text = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        predictions.append({"instruction": row.get("instruction", ""), "output": text.strip()})
    references = [{"output": row.get("output", "")} for row in rows]
    return build_result(
        "generate",
        [p["output"] for p in predictions],
        [r["output"] for r in references],
        bertscore=bertscore,
        bertscore_model=bertscore_model,
        bertscore_device=bertscore_device,
        bertscore_batch_size=bertscore_batch_size,
        bertscore_num_layers=bertscore_num_layers,
        bertscore_rescale_with_baseline=bertscore_rescale_with_baseline,
        bertscore_lang=bertscore_lang,
        bertscore_scorer=bertscore_scorer,
        human_samples=human_samples,
        extra={"predictions": predictions},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate predictions or generate with an adapter")
    parser.add_argument("--predictions", default="")
    parser.add_argument("--references", default="")
    parser.add_argument("--config", default="configs/qlora_qwen05b.json")
    parser.add_argument("--eval-file", default="data/sample_instructions.jsonl")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--bertscore", action="store_true", help="同时计算 BERTScore（CPU 可跑，需 .[eval]）")
    parser.add_argument("--bertscore-model", default=DEFAULT_BERTSCORE_MODEL)
    parser.add_argument("--bertscore-device", default=DEFAULT_BERTSCORE_DEVICE)
    parser.add_argument("--bertscore-batch-size", type=int, default=DEFAULT_BERTSCORE_BATCH_SIZE)
    parser.add_argument("--bertscore-num-layers", type=int, default=None)
    parser.add_argument("--bertscore-rescale-with-baseline", action="store_true")
    parser.add_argument("--bertscore-lang", default="en")
    parser.add_argument("--human-samples", default="", help="可选：人工样例 JSONL，单列在 human_samples 中")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    options = dict(
        bertscore=args.bertscore,
        bertscore_model=args.bertscore_model,
        bertscore_device=args.bertscore_device,
        bertscore_batch_size=args.bertscore_batch_size,
        bertscore_num_layers=args.bertscore_num_layers,
        bertscore_rescale_with_baseline=args.bertscore_rescale_with_baseline,
        bertscore_lang=args.bertscore_lang,
        human_samples_path=args.human_samples or None,
    )
    try:
        if args.predictions and args.references:
            result = score_files(args.predictions, args.references, **options)
        else:
            result = generate(args.config, args.eval_file, args.limit, **options)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
