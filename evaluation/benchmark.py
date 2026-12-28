"""One fixed SQLite + Disputa pipeline for the checkpoint 2 questions."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluation.check import CASES, check
from evaluation.evaluate import root
from src.service import MODELS, api_key, execute, request

DIR = root / "evaluation"


def run(case, model, key, send=request):
    result = execute(case["question"], key, model, send)
    action = result.pop("action")
    trace = result.pop("queries")
    answer = result.pop("answer")
    result.pop("route")
    status = check(case, action, trace)
    record = dict(
        id=case["id"],
        status=status,
        sql_calls=len(trace),
        call_count=len(result["calls"]),
        **result,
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
