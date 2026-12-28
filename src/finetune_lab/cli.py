"""Command line entry point: ``finetune-lab``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .adapters import SUPPORTED_FORMATS, convert_file
from .bertscore_metric import (
    DEFAULT_BERTSCORE_BATCH_SIZE,
    DEFAULT_BERTSCORE_DEVICE,
    DEFAULT_BERTSCORE_MODEL,
    score_files as bertscore_score_files,
)
from .config import QLoRAConfig
from .contamination import (
    DEFAULT_MAX_PAIRS,
    DEFAULT_NGRAM,
    DEFAULT_THRESHOLD,
    check_contamination,
    dedupe_file,
)
from .data import load_jsonl, split_records
from .evaluate import score_files
from .llm_judge import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL as DEFAULT_JUDGE_MODEL,
    DEFAULT_TIMEOUT as DEFAULT_JUDGE_TIMEOUT,
    judge_files,
)
from .train_qlora import build_plan


def _add_bertscore_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bertscore", action="store_true", help="同时计算 BERTScore（CPU 可跑，需 .[eval]）")
    parser.add_argument("--bertscore-model", default=DEFAULT_BERTSCORE_MODEL)
    parser.add_argument("--bertscore-device", default=DEFAULT_BERTSCORE_DEVICE)
    parser.add_argument("--bertscore-batch-size", type=int, default=DEFAULT_BERTSCORE_BATCH_SIZE)
    parser.add_argument("--bertscore-num-layers", type=int, default=None)
    parser.add_argument("--bertscore-rescale-with-baseline", action="store_true")
    parser.add_argument("--bertscore-lang", default="en")


def _bertscore_kwargs(args: argparse.Namespace) -> dict:
    return {
        "bertscore": args.bertscore,
        "bertscore_model": args.bertscore_model,
        "bertscore_device": args.bertscore_device,
        "bertscore_batch_size": args.bertscore_batch_size,
        "bertscore_num_layers": args.bertscore_num_layers,
        "bertscore_rescale_with_baseline": args.bertscore_rescale_with_baseline,
        "bertscore_lang": args.bertscore_lang,
    }


def _emit(payload: dict, out: str = "") -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="finetune-lab", description="Small-model LoRA/QLoRA lab")
    parser.add_argument("--version", action="version", version=f"finetune-lab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    info = sub.add_parser("info", help="show dataset/config summary")
    info.add_argument("--config", default="configs/qlora_qwen05b.json")
    plan = sub.add_parser("plan", help="dry-run plan (no GPU needed)")
    plan.add_argument("--config", default="configs/qlora_qwen05b.json")

    score = sub.add_parser("score", help="score prediction/reference JSONL files")
    score.add_argument("predictions")
    score.add_argument("references")
    _add_bertscore_options(score)
    score.add_argument("--human-samples", default="", help="可选：人工样例 JSONL（不计入自动指标）")
    score.add_argument("--out", default="")

    convert = sub.add_parser("convert", help="offline convert of a local Alpaca/Dolly file to project JSONL")
    convert.add_argument("--format", choices=(*SUPPORTED_FORMATS, "auto"), default="auto")
    convert.add_argument("--input", required=True)
    convert.add_argument("--output", required=True)
    convert.add_argument("--limit", type=int, default=None, help="只保留前 N 条")
    convert.add_argument("--sample", type=int, default=None, help="用 --seed 做确定性抽样，取 N 条")
    convert.add_argument("--seed", type=int, default=42)
    convert.add_argument("--dedupe", action="store_true", help="丢弃归一化后完全重复的样本")

    dedupe = sub.add_parser("dedupe", help="drop normalized-exact duplicates from a project JSONL")
    dedupe.add_argument("input")
    dedupe.add_argument("output")

    contamination = sub.add_parser("check-contamination", help="detect train/eval overlap and duplicates")
    contamination.add_argument("--train", required=True)
    contamination.add_argument("--eval", required=True)
    contamination.add_argument("--ngram", type=int, default=DEFAULT_NGRAM)
    contamination.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    contamination.add_argument("--max-pairs", type=int, default=DEFAULT_MAX_PAIRS, help="报告中最多保留的碰撞对数，负数表示不截断")
    contamination.add_argument("--out", default="")
    contamination.add_argument("--fail-on-collision", action="store_true", help="发现重叠时返回退出码 1")

    bertscore = sub.add_parser("bertscore", help="standalone BERTScore (CPU-capable, requires .[eval])")
    bertscore.add_argument("predictions")
    bertscore.add_argument("references")
    bertscore.add_argument("--model-type", default=DEFAULT_BERTSCORE_MODEL)
    bertscore.add_argument("--device", default=DEFAULT_BERTSCORE_DEVICE)
    bertscore.add_argument("--batch-size", type=int, default=DEFAULT_BERTSCORE_BATCH_SIZE)
    bertscore.add_argument("--num-layers", type=int, default=None)
    bertscore.add_argument("--rescale-with-baseline", action="store_true")
    bertscore.add_argument("--lang", default="en")
    bertscore.add_argument("--out", default="")

    judge = sub.add_parser("judge", help="optional LLM-as-judge (OpenAI-compatible API, user-provided key)")
    judge.add_argument("predictions")
    judge.add_argument("references")
    judge.add_argument("--model", default=DEFAULT_JUDGE_MODEL)
    judge.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV)
    judge.add_argument("--base-url", default=None, help=f"默认取 OPENAI_BASE_URL 或 {DEFAULT_BASE_URL}")
    judge.add_argument("--temperature", type=float, default=0.0)
    judge.add_argument("--timeout", type=float, default=DEFAULT_JUDGE_TIMEOUT)
    judge.add_argument("--limit", type=int, default=None)
    judge.add_argument("--price-input-per-1m", type=float, default=None)
    judge.add_argument("--price-output-per-1m", type=float, default=None)
    judge.add_argument("--out", default="")

    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            config = QLoRAConfig.from_json(args.config)
            records = load_jsonl(config.dataset_path)
            train_records, eval_records = split_records(records, config.eval_ratio, config.seed)
            print(json.dumps({"config": config.to_dict(), "train": len(train_records), "eval": len(eval_records)}, ensure_ascii=False, indent=2))
        elif args.command == "plan":
            config = QLoRAConfig.from_json(args.config)
            print(json.dumps(build_plan(config), ensure_ascii=False, indent=2))
        elif args.command == "score":
            result = score_files(
                args.predictions,
                args.references,
                **_bertscore_kwargs(args),
                human_samples_path=args.human_samples or None,
            )
            _emit(result, args.out)
        elif args.command == "convert":
            summary = convert_file(
                args.input,
                args.output,
                fmt=args.format,
                limit=args.limit,
                sample=args.sample,
                seed=args.seed,
                dedupe=args.dedupe,
            )
            _emit(summary)
        elif args.command == "dedupe":
            _emit(dedupe_file(args.input, args.output))
        elif args.command == "check-contamination":
            report = check_contamination(
                load_jsonl(args.train),
                load_jsonl(args.eval),
                ngram=args.ngram,
                threshold=args.threshold,
                max_pairs=None if args.max_pairs < 0 else args.max_pairs,
            )
            _emit(report, args.out)
            if args.fail_on_collision and report["has_contamination"]:
                return 1
        elif args.command == "bertscore":
            result = bertscore_score_files(
                args.predictions,
                args.references,
                model_type=args.model_type,
                device=args.device,
                batch_size=args.batch_size,
                num_layers=args.num_layers,
                rescale_with_baseline=args.rescale_with_baseline,
                lang=args.lang,
            )
            _emit(result, args.out)
        elif args.command == "judge":
            result = judge_files(
                args.predictions,
                args.references,
                api_key_env=args.api_key_env,
                base_url=args.base_url,
                model=args.model,
                temperature=args.temperature,
                timeout=args.timeout,
                limit=args.limit,
                price_input_per_1m=args.price_input_per_1m,
                price_output_per_1m=args.price_output_per_1m,
            )
            _emit(result, args.out)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
