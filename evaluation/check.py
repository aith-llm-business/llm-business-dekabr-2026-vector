"""Reconcile the model's actual tables with the independent reference."""

import json
import re
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal

from evaluation.evaluate import equal, root

CASES = json.loads((root / "evaluation/golden_set.json").read_text(encoding="utf-8"))
BY_ID = {case["id"]: case for case in CASES}


def ordered(rows):
    return sorted(rows, key=lambda r: (r.get("period", ""), str(r.get("segment", ""))))


def matches(rows, expected):
    return equal(ordered(rows), ordered(expected))


def normalize(rows, question):
    # A redundant single-period label is valid only for the requested period.
    periods = re.findall(r"\b\d{4}(?:-\d\d)?\b", question)
    if len(periods) == 1 and all(r.get("period") == periods[0] for r in rows):
        return [{k: v for k, v in r.items() if k != "period"} for r in rows]
    return rows


def rollup(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r.get("period")].append(r)
    result = []
    for period, group in groups.items():
        n = sum(r["deals"] for r in group)
        if not n:
            return []
        total = sum(Decimal(str(r["total"])) for r in group)
        row = dict(
            deals=n,
            total=float(total),
            average=float((total / n).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)),
        )
        if period is not None:
            row["period"] = period
        result.append(row)
    return result


def check(case, response, trace):
    expected = case["expected"]
    if response not in ("ok", "no_data", "clarify", "unsupported"):
        return response
    if response != expected["status"]:
        return "wrong_action"
    # For natural month names the new reference carries canonical periods.
    scope = " ".join(case["periods"]) if "periods" in case else case["question"]
    results = [normalize(t["rows"], scope) for t in trace if "rows" in t]
    if response in ("clarify", "unsupported"):
        return "sql_unneeded" if trace else "pending"
    if not results:
        return "missing_sql"
    if response == "no_data":
        # №19 has one available period. Check it against the independent 2025 total.
        available = [r for r in results[-1] if r["deals"]]
        known = (
            [dict(period="2025", **BY_ID[5]["expected"]["rows"][0])]
            if case["id"] == 19
            else []
        )
        return "pending" if matches(available, known) else "wrong_data"
    rows = expected["rows"]
    if not any(
        matches(table, rows) and matches(rollup(table), expected["totals"])
        for table in results
    ):
        return "wrong_data"
    if "почему" in case["question"].lower():
        if len(results) < 2 or not matches(results[0], expected["totals"]):
            return "missing_diagnosis"
    return "pending"


def verdict(case, answer):
    automatic = check(case, answer["action"], answer["queries"])
    if automatic != "pending":
        return automatic
    if not isinstance(answer["answer"], str) or not answer["answer"].strip():
        return "invalid_answer"
    if not answer.get("reason", "").strip() or answer.get("review") not in (
        "pass",
        "fail",
    ):
        return "pending"
    return "ok" if answer["review"] == "pass" else "wrong_answer"


def reviewed(log, answers):
    """Bind the reviewer decision to this exact execution and preserve raw outcomes."""
    for raw, detail in zip(log, answers, strict=True):
        row = json.loads(raw)
        answer = json.loads(detail)
        case = BY_ID[row["id"]]
        if (
            any(row[k] != answer[k] for k in ("id", "model", "started"))
            or answer["question"] != case["question"]
            or row["sql_calls"] != len(answer["queries"])
        ):
            raise ValueError("Ответ и журнал относятся к разным запускам")
        row["initial_status"] = row["status"]
        row["status"] = verdict(case, answer)
        if (
            row["status"] == "pending"
            or not answer.get("reason", "").strip()
            or answer.get("review") not in ("pass", "fail")
        ):
            raise ValueError(f"Нет оценки ответа №{row['id']} {row['model']}")
        row["evidence"] = {
            k: answer[k] for k in ("action", "answer", "queries", "review", "reason")
        }
        yield row


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("answers", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.log.open() as log, args.answers.open() as answers:
        rows = list(reviewed(log, answers))
    with args.output.open("x") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)
