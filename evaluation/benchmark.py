"""One fixed SQLite + Disputa pipeline for the checkpoint 2 questions."""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from evaluation.check import CASES, check
from evaluation.evaluate import root
from src.analyst import analyze

DIR = root / "evaluation"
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


def run(case, model, key, send=request):
    start = time.perf_counter()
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

    action, answer, trace = analyze(case["question"], ask)
    seconds = time.perf_counter() - start
    if "error" in calls[-1]:
        action = "api_error"
    status = check(case, action, trace)
    record = dict(
        id=case["id"],
        model=model,
        started=stamp,
        status=status,
        seconds=seconds,
        sql_calls=len(trace),
        calls=calls,
        call_count=len(calls),
        **totals(calls),
    )
    return record, dict(
        question=case["question"],
        action=action,
        review=None,
        reason="",
        answer=answer,
        queries=trace,
        status=status,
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=root / "data/repeat.jsonl")
    parser.add_argument("--case", type=int, choices=[c["id"] for c in CASES])
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    key = api_key()
    private = root / "data" / (args.log.stem + ".answers.jsonl")
    if args.log.exists() or private.exists():
        raise SystemExit("Журнал уже существует. Выберите новое имя через --log.")
    with (
        args.log.open("x") as log,
        private.open("x") as answers,
        ThreadPoolExecutor(2) as pool,
    ):

        def execute(pair):
            return run(*pair, key)

        pairs = [
            (case, model)
            for case in CASES
            if args.case in (None, case["id"])
            for model in MODELS
            if args.model in (None, model)
        ]

        def results():
            yield from map(execute, pairs[:2])
            yield from pool.map(execute, pairs[2:])

        for row, answer in results():
            print(json.dumps(row), file=log, flush=True)
            print(
                json.dumps(
                    dict(
                        id=row["id"],
                        model=row["model"],
                        started=row["started"],
                        **answer,
                    ),
                    ensure_ascii=False,
                ),
                file=answers,
                flush=True,
            )
            print(row["id"], row["model"], row["status"], row["usd"], flush=True)
            if row["calls"] and row["calls"][-1]["http"] in (401, 402, 403):
                pool.shutdown(cancel_futures=True)
                raise SystemExit(
                    "Проверьте доступ и баланс Disputa. Частичный журнал сохранён."
                )


if __name__ == "__main__":
    main()
