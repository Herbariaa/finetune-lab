"""Optional BERTScore evaluation (CPU-capable, lazy heavy imports).

Install the optional extra first::

    pip install -e ".[eval]"

The first real run downloads the chosen Hugging Face model (default
``bert-base-multilingual-cased``, roughly 700 MB) unless it is already cached.
Tests inject a fake scorer; no model download happens in unit tests.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .data import load_jsonl

DEFAULT_BERTSCORE_MODEL = "bert-base-multilingual-cased"
DEFAULT_BERTSCORE_DEVICE = "cpu"
DEFAULT_BERTSCORE_BATCH_SIZE = 8


def _to_float(value: Any) -> float:
    return float(value.item()) if hasattr(value, "item") else float(value)


def compute_bertscore(
    predictions: Sequence[str],
    references: Sequence[str],
    *,
    model_type: str = DEFAULT_BERTSCORE_MODEL,
    device: str = DEFAULT_BERTSCORE_DEVICE,
    batch_size: int = DEFAULT_BERTSCORE_BATCH_SIZE,
    num_layers: int | None = None,
    rescale_with_baseline: bool = False,
    lang: str = "en",
    scorer: Any = None,
) -> dict[str, Any]:
    """Return corpus-level mean BERTScore precision/recall/F1.

    ``scorer`` may be injected for tests: it only needs a ``score(preds, refs)``
    method returning ``(precision, recall, f1)`` sequences of scalars or
    single-element tensors.  Without it, ``bert_score.BERTScorer`` is imported
    lazily and run on ``device`` (CPU by default).
    """
    preds = list(predictions)
    refs = list(references)
    if len(preds) != len(refs):
        raise ValueError("predictions 与 references 数量不一致")
    if not preds:
        raise ValueError("BERTScore 需要至少一条样本")

    injected = scorer is not None
    if not injected:
        try:
            from bert_score import BERTScorer
        except ImportError as exc:
            raise RuntimeError(
                "BERTScore 需要可选依赖，请执行 `pip install -e '.[eval]'`（bert-score）"
            ) from exc
        scorer = BERTScorer(
            lang=lang,
            model_type=model_type,
            num_layers=num_layers,
            device=device,
            batch_size=batch_size,
            rescale_with_baseline=rescale_with_baseline,
        )

    precision, recall, f1 = scorer.score(preds, refs)
    count = len(preds)
    return {
        "metric": "bertscore",
        "metric_type": "automatic_model_based",
        "count": count,
        "precision": sum(_to_float(v) for v in precision) / count,
        "recall": sum(_to_float(v) for v in recall) / count,
        "f1": sum(_to_float(v) for v in f1) / count,
        "model_type": model_type,
        "device": str(device),
        "batch_size": batch_size,
        "num_layers": num_layers,
        "rescale_with_baseline": bool(rescale_with_baseline),
        "implementation": "injected" if injected else "bert_score.BERTScorer",
    }


def score_files(
    predictions_path: str | Path,
    references_path: str | Path,
    *,
    model_type: str = DEFAULT_BERTSCORE_MODEL,
    device: str = DEFAULT_BERTSCORE_DEVICE,
    batch_size: int = DEFAULT_BERTSCORE_BATCH_SIZE,
    num_layers: int | None = None,
    rescale_with_baseline: bool = False,
    lang: str = "en",
    scorer: Any = None,
) -> dict[str, Any]:
    preds = load_jsonl(predictions_path)
    refs = load_jsonl(references_path)
    if len(preds) != len(refs):
        raise ValueError("predictions 与 references 条数不一致")
    return compute_bertscore(
        [str(r.get("output", "")) for r in preds],
        [str(r.get("output", "")) for r in refs],
        model_type=model_type,
        device=device,
        batch_size=batch_size,
        num_layers=num_layers,
        rescale_with_baseline=rescale_with_baseline,
        lang=lang,
        scorer=scorer,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m finetune_lab.bertscore_metric",
        description="BERTScore (CPU-capable) for prediction/reference JSONL files",
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--model-type", default=DEFAULT_BERTSCORE_MODEL)
    parser.add_argument("--device", default=DEFAULT_BERTSCORE_DEVICE, help="cpu 或 cuda（默认 cpu）")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BERTSCORE_BATCH_SIZE)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--rescale-with-baseline", action="store_true")
    parser.add_argument("--lang", default="en", help="传给 bert_score.BERTScorer 的 lang（默认 en）")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    try:
        result = score_files(
            args.predictions,
            args.references,
            model_type=args.model_type,
            device=args.device,
            batch_size=args.batch_size,
            num_layers=args.num_layers,
            rescale_with_baseline=args.rescale_with_baseline,
            lang=args.lang,
        )
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
