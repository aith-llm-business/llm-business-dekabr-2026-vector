"""Disputa client and single-question pipeline shared by CLI and benchmark."""

import json
import os
import re
import time
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.analyst import analyze

root = Path(__file__).resolve().parents[1]
OSS = "openai/gpt-oss-20b"
HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
MODELS = (OSS, HAIKU, SONNET)
# USD per million regular input, cache read, output (28 December 2026).
RATES = {
    "CoreWeave": (0.03, 0.03, 0.13),
    "Groq": (0.17, 0.09, 0.36),
    "PrimeIntellect": (0.20, 0.18, 0.30),
    "Amazon Bedrock": (0.08, None, 0.35),
    SONNET: (2.00, 0.10, 10.00),
    HAIKU: (0.10, 0.01, 0.50),
}


def request(body, key):
    req = Request(
        BASE + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with urlopen(req, timeout=60) as response:
            data = json.load(response)
            cost = response.headers.get("X-Litellm-Response-Cost")
            if cost is not None:
                data["gateway_usd"] = float(cost)
            return response.status, data
    except HTTPError as exc:
        try:
            data = json.load(exc)
            return exc.code, data
        except (ValueError, OSError, HTTPException):
            return exc.code, {}


def tariff(call):
    route = call["model"] if call["model"] in (HAIKU, SONNET) else call["provider"]
    if route not in RATES or call.get("cache_write"):
        return None
    regular, hit, output = RATES[route]
    cached = call["cached"]
    if cached is None and route in (HAIKU, SONNET):
        cached = 0  # No explicit caching requested for this short prompt.
    if None in (call["input"], call["output"], cached) or (cached and hit is None):
        return None
    return (
        (call["input"] - cached) * regular
        + cached * (hit or 0)
        + call["output"] * output
    ) / 1e6


def call_price(call):
    for source in ("gateway_usd", "usage_usd"):
        if call.get(source) is not None:
            call["cost_source"] = source
            return call[source]
    estimated = tariff(call)
    call["cost_source"] = "tariff" if estimated is not None else "unknown"
    return estimated


def attempt(body, key, send):
    start = time.perf_counter()
    try:
        code, result = send(body, key)
    except (OSError, HTTPException, ValueError):
        code, result = 0, {}
    if not isinstance(result, dict):
        result = {}
    usage = result.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    details = usage.get("prompt_tokens_details") or {}
    call = dict(
        http=code,
        seconds=time.perf_counter() - start,
        provider=result.get("provider"),
        model=result.get("model"),
        input=usage.get("prompt_tokens"),
        output=usage.get("completion_tokens"),
        cached=details.get("cached_tokens"),
        cache_write=details.get("cache_write_tokens"),
        gateway_usd=result.get("gateway_usd"),
        usage_usd=usage.get("cost"),
        reasoning=(usage.get("completion_tokens_details") or {}).get(
            "reasoning_tokens"
        ),
    )
    call["usd"] = call_price(call)
    if code != 200 or "error" in result:
        error = result.get("error")
        call["error"] = error.get("code", code) if isinstance(error, dict) else code
        return call, {}
    try:
        choice = result["choices"][0]
        call["finish"] = choice["finish_reason"]
        content = choice["message"]["content"].strip()
        if content.startswith("```") and content.endswith("```"):
            content = content[3:-3].removeprefix("json").strip()
        answer = json.loads(content)
        if call["finish"] == "stop" and isinstance(answer, dict):
            return call, answer
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        pass
    return call, {}


def totals(calls):
    values = {
        k: sum(c[k] for c in calls) if all(c[k] is not None for c in calls) else None
        for k in ("input", "output", "usd")
    }
    values["total"] = (
        values["input"] + values["output"]
        if None not in (values["input"], values["output"])
        else None
    )
    return values


def route(question):
    """Choose once from the question alone, before any SQL or model call."""
    text = " ".join(question.casefold().replace("ё", "е").split())
    periods = set(re.findall(r"\b(?:19|20)\d{2}(?:-\d{2})?\b", text))
    if re.search(
        r"\b(удал\w*|телефон\w*|прибыл\w*|комисси\w*|email|drop|delete)\b", text
    ):
        return HAIKU, "Запрос вне аналитики продаж"
    if re.search(r"\b(почему|причин\w*|фактор\w*|объясни\w*|повлия\w*)\b", text):
        return SONNET, "Диагностика изменений"
    if re.search(
        r"\b(по (?:агентам|типам|месяцам|годам|сегментам|каждому|каждой)|лучши[йех]|наибольш\w*|наименьш\w*|разбив\w*|разрез\w*|группиров\w*|топ|рейтинг\w*|лидер\w*|дол[яию])\b",
        text,
    ):
        return SONNET, "Разбивка или ранжирование"
    if len(periods) > 1:
        if len({len(p) for p in periods}) > 1:
            return HAIKU, "Нужно уточнить гранулярность периодов"
        return SONNET, "Несколько периодов"
    if re.search(
        r"\b(динамик\w*|изменил\w*|вырос\w*|снизил\w*|сравн\w*|разниц\w*|тренд\w*)\b",
        text,
    ):
        return SONNET, "Сравнение или динамика"
    return HAIKU, "Один показатель или уточнение"


def execute(question, key, model=None, send=request):
    start = time.perf_counter()
    if model is None:
        model, reason = route(question)
    else:
        reason = "Модель задана явно"
    stamp = datetime.now(timezone.utc).isoformat()
    calls = []

    def ask(messages):
        body = dict(
            model=model, max_tokens=2048, stream=False, messages=messages.copy()
        )
        for i in range(2):
            call, answer = attempt(body, key, send)
            call["step"] = len(messages) // 2
            call["retry"] = i
            calls.append(call)
            if i or call.get("error") not in (0, 429, 500, 502, 503, 504):
                break
            time.sleep(1)
        return answer

    action, answer, trace = analyze(question, ask)
    seconds = time.perf_counter() - start
    if "error" in calls[-1]:
        action = "api_error"
    return dict(
        model=model,
        route=reason,
        started=stamp,
        seconds=seconds,
        action=action,
        answer=answer,
        queries=trace,
        calls=calls,
        **totals(calls),
    )


BASE = "https://disputa.ru/api/llm/v1"


def api_key():
    config = dict(os.environ)
    if (root / ".env").exists():
        for line in (root / ".env").read_text().splitlines():
            name, _, value = line.partition("=")
            config.setdefault(name.strip(), value.strip().strip("'\""))
    if config.get("OPENAI_BASE_URL", "").rstrip("/") != BASE:
        raise SystemExit("Проверьте OPENAI_BASE_URL для Disputa")
    if config.get("OPENAI_MODEL", HAIKU) not in MODELS:
        raise SystemExit("Проверьте OPENAI_MODEL и тарифы")
    if not config.get("OPENAI_API_KEY"):
        raise SystemExit("Заполните OPENAI_API_KEY в .env")
    return config["OPENAI_API_KEY"]


def escalation_reason(result):
    """Runtime signals only. Never inspect a benchmark label or reference result."""
    if result["model"] != HAIKU:
        return None
    status = result["action"]
    if status == "api_error":
        # Don't retry authentication, account limits or an ambiguous network failure.
        return None
    if status not in {"ok", "no_data", "clarify", "unsupported"}:
        return status
    tables = [q["rows"] for q in result["queries"] if "rows" in q]
    if status in {"clarify", "unsupported"}:
        return "unexpected_sql" if result["queries"] else None
    if not tables:
        return "missing_sql"
    rows = tables[-1]
    if status == "no_data":
        return "unexpected_data" if any(r["deals"] for r in rows) else None
    if not rows or not any(r["deals"] for r in rows):
        return "empty_result"
    if len(rows) > 10:
        return "many_rows"
    if any("period" in r and "segment" in r for r in rows):
        return "multiple_dimensions"
    text = result["answer"].casefold()
    if re.search(r"[₽$€]|\b(?:рубл\w*|доллар\w*|евро|руб)\b", text):
        return "currency"
    if not re.search(r"\d", text):
        return "no_numbers"
    # Check explicit counts and monetary amounts with cents. Rounded figures,
    # changes and ratios still require independent review.
    if len(rows) == 1:
        row = rows[0]
        counts = re.findall(r"(?<![\d.,-])(\d+)\s+сдел(?:ка|ки|ок|ку)\b", text)
        if any(int(n) != row["deals"] for n in counts):
            return "count_mismatch"
        amounts = re.findall(
            r"(?<![\d.,])(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)[.,]\d{2}(?![\d%])",
            text,
        )
        for amount in amounts:
            value = float("".join(amount.split()).replace(",", "."))
            if all(abs(value - row[k]) > 0.010001 for k in ("total", "average")):
                return "amount_mismatch"
    return None


STRATEGIES = ("sonnet", "router", "escalation")


def solve(question, key, strategy="escalation", send=request):
    """One user request, at most one complete restart with Sonnet."""
    if strategy not in STRATEGIES:
        raise ValueError("Неизвестная стратегия")
    start = time.perf_counter()
    first = execute(question, key, SONNET if strategy == "sonnet" else None, send)
    stages = [first]
    trigger = escalation_reason(first) if strategy == "escalation" else None
    if trigger:
        stages.append(execute(question, key, SONNET, send))
    calls = [c for stage in stages for c in stage["calls"]]
    return dict(
        strategy=strategy,
        trigger=trigger,
        stages=stages,
        seconds=time.perf_counter() - start,
        call_count=len(calls),
        sql_calls=sum(len(s["queries"]) for s in stages),
        **totals(calls),
    )
