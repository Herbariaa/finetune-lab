"""Optional LLM-as-judge evaluation via any OpenAI-compatible chat completions API.

The user supplies the API key through an environment variable (default
``OPENAI_API_KEY``); the key is never written to the report.  The base URL can
be overridden with ``OPENAI_BASE_URL`` or ``--base-url``.  Only the Python
standard library is used, so no extra dependency is needed and nothing runs
unless the command is invoked explicitly (each example costs one API call).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

from .data import load_jsonl

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_TIMEOUT = 60.0
SCORE_MIN = 1.0
SCORE_MAX = 5.0

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial evaluator of instruction-following assistants. "
    "Given an instruction (with optional input), a reference answer, and a candidate answer, "
    "score the candidate answer's correctness, relevance, and completeness against the instruction and reference. "
    "Use this integer scale: 1 = wrong or irrelevant; 2 = mostly incorrect; 3 = partially correct; "
    "4 = correct with minor issues; 5 = fully correct and complete. "
    'Return ONLY a JSON object with keys "score" (integer 1-5) and "rationale" (one short sentence).'
)


def build_judge_messages(prediction_row: dict[str, Any], reference_row: dict[str, Any]) -> list[dict[str, str]]:
    """Build the system + user messages for one example."""
    instruction = str(reference_row.get("instruction", prediction_row.get("instruction", "")))
    input_text = str(reference_row.get("input", prediction_row.get("input", "")))
    reference = str(reference_row.get("output", ""))
    candidate = str(prediction_row.get("output", ""))
    lines = [f"Instruction: {instruction}"]
    if input_text.strip():
        lines.append(f"Input: {input_text}")
    lines.append(f"Reference answer: {reference}")
    lines.append(f"Candidate answer: {candidate}")
    lines.append('Respond with JSON only: {"score": <1-5>, "rationale": "<short reason>"}')
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


def parse_judge_response(text: str) -> tuple[float, str]:
    """Extract ``(score, rationale)`` from a judge reply containing a JSON object."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("judge 响应为空")
    decoder = json.JSONDecoder()
    parsed: dict[str, Any] | None = None
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "score" in candidate:
            parsed = candidate
            break
    if parsed is None:
        raise ValueError(f"judge 响应中没有包含 score 的 JSON 对象：{text[:200]!r}")
    score = parsed.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(f"judge score 不是数字：{score!r}")
    if not SCORE_MIN <= float(score) <= SCORE_MAX:
        raise ValueError(f"judge score 超出 {SCORE_MIN:g}-{SCORE_MAX:g} 范围：{score!r}")
    rationale = parsed.get("rationale", "")
    if not isinstance(rationale, str):
        rationale = str(rationale)
    return float(score), rationale.strip()


def request_chat_completion(
    messages: list[dict[str, str]],
    *,
    model: str,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    temperature: float = 0.0,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """POST one chat-completions request to an OpenAI-compatible endpoint."""
    if not api_key:
        raise RuntimeError("缺少 API Key：请设置环境变量或通过调用方传入（用户自带的 OpenAI 兼容 API Key）")
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {"model": model, "messages": messages, "temperature": temperature}
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"LLM judge API 请求失败：HTTP {exc.code} {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM judge API 网络错误：{exc.reason}") from exc
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"LLM judge API 返回非 JSON：{body[:200]!r}") from exc
    if not isinstance(parsed, dict) or not parsed.get("choices"):
        raise RuntimeError(f"LLM judge API 响应缺少 choices：{body[:200]!r}")
    return parsed


def judge_pairs(
    prediction_rows: Sequence[dict[str, Any]],
    reference_rows: Sequence[dict[str, Any]],
    *,
    chat_fn: Callable[..., dict[str, Any]] | None = None,
    model: str = DEFAULT_MODEL,
    api_key: str = "",
    base_url: str = DEFAULT_BASE_URL,
    temperature: float = 0.0,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Judge aligned prediction/reference rows one by one (one API call per row)."""
    if len(prediction_rows) != len(reference_rows):
        raise ValueError("predictions 与 references 条数不一致")
    if len(prediction_rows) == 0:
        raise ValueError("LLM-as-judge 需要至少一条样本")
    if chat_fn is None:
        chat_fn = request_chat_completion

    items: list[dict[str, Any]] = []
    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    usage_items = 0
    for index, (prediction_row, reference_row) in enumerate(zip(prediction_rows, reference_rows)):
        messages = build_judge_messages(prediction_row, reference_row)
        response = chat_fn(
            messages=messages,
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            timeout=timeout,
        )
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"第 {index} 条 judge 响应结构异常") from exc
        try:
            score, rationale = parse_judge_response(content)
        except ValueError as exc:
            raise ValueError(f"第 {index} 条 judge 响应无法解析：{exc}") from exc
        usage = response.get("usage")
        if isinstance(usage, dict):
            usage_items += 1
            for key in usage_totals:
                value = usage.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    usage_totals[key] += int(value)
        items.append(
            {
                "index": index,
                "instruction": str(reference_row.get("instruction", prediction_row.get("instruction", ""))),
                "prediction": str(prediction_row.get("output", "")),
                "reference": str(reference_row.get("output", "")),
                "score": score,
                "rationale": rationale,
                "judge_model": model,
            }
        )
    return {
        "items": items,
        "usage": usage_totals if usage_items else None,
        "usage_reported_items": usage_items,
    }


def judge_files(
    predictions_path: str | Path,
    references_path: str | Path,
    *,
    api_key: str | None = None,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    base_url: str | None = None,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    timeout: float = DEFAULT_TIMEOUT,
    limit: int | None = None,
    price_input_per_1m: float | None = None,
    price_output_per_1m: float | None = None,
    chat_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Judge prediction/reference JSONL files and build a cost/limitations report."""
    resolved_key = api_key if api_key is not None else os.environ.get(api_key_env, "")
    if not resolved_key:
        raise RuntimeError(
            f"缺少 API Key：请设置环境变量 {api_key_env}（用户自带的 OpenAI 兼容 API Key）"
        )
    resolved_base_url = base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
    if (price_input_per_1m is None) != (price_output_per_1m is None):
        raise ValueError("price_input_per_1m 与 price_output_per_1m 必须同时提供")
    if price_input_per_1m is not None and (price_input_per_1m < 0 or price_output_per_1m < 0):
        raise ValueError("价格不能为负数")
    if limit is not None and limit < 1:
        raise ValueError("limit 必须 >= 1")

    predictions = load_jsonl(predictions_path)
    references = load_jsonl(references_path)
    if len(predictions) != len(references):
        raise ValueError("predictions 与 references 条数不一致")
    if limit is not None:
        predictions = predictions[:limit]
        references = references[:limit]

    judged = judge_pairs(
        predictions,
        references,
        chat_fn=chat_fn,
        model=model,
        api_key=resolved_key,
        base_url=resolved_base_url,
        temperature=temperature,
        timeout=timeout,
    )
    items = judged["items"]
    scores = [item["score"] for item in items]
    usage = judged["usage"]
    estimated_cost = None
    if usage is not None and price_input_per_1m is not None and price_output_per_1m is not None:
        estimated_cost = (
            usage["prompt_tokens"] / 1_000_000 * price_input_per_1m
            + usage["completion_tokens"] / 1_000_000 * price_output_per_1m
        )
    return {
        "schema_version": 1,
        "metric": "llm_as_judge",
        "metric_type": "llm_as_judge",
        "automatic_metrics": False,
        "model": model,
        "base_url": resolved_base_url,
        "temperature": temperature,
        "count": len(items),
        "score_scale": [SCORE_MIN, SCORE_MAX],
        "mean_score": sum(scores) / len(scores),
        "min_score": min(scores),
        "max_score": max(scores),
        "items": items,
        "usage": usage,
        "usage_reported_items": judged["usage_reported_items"],
        "pricing": {
            "input_per_1m_tokens_usd": price_input_per_1m,
            "output_per_1m_tokens_usd": price_output_per_1m,
        },
        "estimated_cost_usd": estimated_cost,
        "note": (
            "LLM-as-judge 分数由 judge 模型生成，不是人工评测，也不计入 automatic_metrics；"
            "不同 judge 模型/提示词/温度下不可直接比较。"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m finetune_lab.llm_judge",
        description="Optional LLM-as-judge evaluation (OpenAI-compatible API, user-provided key)",
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"judge 模型（默认 {DEFAULT_MODEL}）")
    parser.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV, help="保存 API Key 的环境变量名")
    parser.add_argument("--base-url", default=None, help=f"OpenAI 兼容 base URL（默认取 OPENAI_BASE_URL 或 {DEFAULT_BASE_URL}）")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--price-input-per-1m", type=float, default=None, help="可选：每 100 万输入 token 的美元价格")
    parser.add_argument("--price-output-per-1m", type=float, default=None, help="可选：每 100 万输出 token 的美元价格")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    try:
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
