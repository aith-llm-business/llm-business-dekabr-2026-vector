"""Balanced live comparison with independent calls and a resumable local journal."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.service import STRATEGIES, api_key, solve

DIR = Path(__file__).resolve().parent
CASES = json.loads((DIR / "routing_set.json").read_text())
QUESTIONS = {c["id"]: c for c in CASES}


def schedule():
    for i, case in enumerate(CASES):
        offset = i % len(STRATEGIES)
        for strategy in STRATEGIES[offset:] + STRATEGIES[:offset]:
            yield case["id"], strategy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    key = api_key()
    done = set()
    if args.resume:
        for line in args.log.read_text().splitlines():
            r = json.loads(line)
            if r["question"] != QUESTIONS[r["id"]]["question"]:
                raise ValueError("Другой набор вопросов")
            done.add((r["id"], r["strategy"]))

    def run(pair):
        i, strategy = pair
        question = QUESTIONS[i]["question"]
        return dict(id=i, question=question, **solve(question, key, strategy))

    pairs = [p for p in schedule() if p not in done]
    with (
        args.log.open("a" if args.resume else "x") as log,
        ThreadPoolExecutor(3) as pool,
    ):
        for start in range(0, len(pairs), 3):
            stop = False
            for r in pool.map(run, pairs[start : start + 3]):
                print(json.dumps(r, ensure_ascii=False), file=log, flush=True)
                final = r["stages"][-1]
                print(
                    r["id"],
                    r["strategy"],
                    r["trigger"],
                    final["action"],
                    r["usd"],
                    flush=True,
                )
                stop |= final["calls"][-1]["http"] in (401, 402, 403)
            if stop:
                raise SystemExit("Проверьте доступ и баланс Disputa")


if __name__ == "__main__":
    main()
