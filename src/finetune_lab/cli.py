"""Command line entry point: ``finetune-lab``."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .config import QLoRAConfig
from .data import load_jsonl, split_records
from .evaluate import score_files
from .train_qlora import build_plan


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
    args = parser.parse_args(argv)
    if args.command == "info":
        config = QLoRAConfig.from_json(args.config)
        records = load_jsonl(config.dataset_path)
        train_records, eval_records = split_records(records, config.eval_ratio, config.seed)
        print(json.dumps({"config": config.to_dict(), "train": len(train_records), "eval": len(eval_records)}, ensure_ascii=False, indent=2))
    elif args.command == "plan":
        config = QLoRAConfig.from_json(args.config)
        print(json.dumps(build_plan(config), ensure_ascii=False, indent=2))
    elif args.command == "score":
        print(json.dumps(score_files(args.predictions, args.references), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
