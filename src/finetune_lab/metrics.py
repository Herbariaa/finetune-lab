"""Lightweight text metrics for evaluating small fine-tuned models."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[\s\u3000]+", " ", text)
    text = re.sub(r"[，。！？、；：,.!?;:()（）\[\]【】\"'“”‘’]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize_text(prediction) == normalize_text(reference) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate_predictions(predictions: Iterable[str], references: Iterable[str]) -> dict[str, float]:
    preds = list(predictions)
    refs = list(references)
    if len(preds) != len(refs):
        raise ValueError("predictions 与 references 数量不一致")
    if not preds:
        return {"count": 0, "exact_match": 0.0, "token_f1": 0.0}
    em = sum(exact_match(p, r) for p, r in zip(preds, refs)) / len(preds)
    f1 = sum(token_f1(p, r) for p, r in zip(preds, refs)) / len(preds)
    return {"count": len(preds), "exact_match": em, "token_f1": f1}
