"""Evaluate saved answers (CPU) or run generation with a trained adapter (GPU)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import format_prompt, load_jsonl
from .metrics import evaluate_predictions


def score_files(predictions_path: str | Path, references_path: str | Path) -> dict:
    preds = load_jsonl(predictions_path)
    refs = load_jsonl(references_path)
    if len(preds) != len(refs):
        raise ValueError("predictions 与 references 条数不一致")
    result = evaluate_predictions(
        [str(r.get("output", "")) for r in preds],
        [str(r.get("output", "")) for r in refs],
    )
    result["mode"] = "score"
    return result


def generate(config_path: str | Path, eval_path: str | Path, limit: int = 20) -> dict:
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
    predictions = []
    for row in rows:
        prompt = format_prompt(row).rsplit("### 回答", 1)[0] + "### 回答\n"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        text = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        predictions.append({"instruction": row.get("instruction", ""), "output": text.strip()})
    references = [{"output": row.get("output", "")} for row in rows]
    result = evaluate_predictions([p["output"] for p in predictions], [r["output"] for r in references])
    result.update({"mode": "generate", "count": len(predictions), "predictions": predictions})
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate predictions or generate with an adapter")
    parser.add_argument("--predictions", default="")
    parser.add_argument("--references", default="")
    parser.add_argument("--config", default="configs/qlora_qwen05b.json")
    parser.add_argument("--eval-file", default="data/sample_instructions.jsonl")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    if args.predictions and args.references:
        result = score_files(args.predictions, args.references)
    else:
        result = generate(args.config, args.eval_file, args.limit)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
