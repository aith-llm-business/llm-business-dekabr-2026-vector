"""Audit all stages, including discarded answers, before comparing the strategies."""

import argparse
import json
from collections import Counter
from pathlib import Path

from evaluation.check import verdict
from evaluation.report import LOAD, quantile, summarize
from evaluation.routing_run import DIR, QUESTIONS, schedule
from src.service import (
    HAIKU,
    SONNET,
    STRATEGIES,
    call_price,
    escalation_reason,
    route,
    totals,
)

NAMES = {"sonnet": "Только Sonnet", "router": "Роутер", "escalation": "С эскалацией"}
LABEL = {HAIKU: "Haiku", SONNET: "Sonnet"}


def validate(r):
    case = QUESTIONS[r["id"]]
    stages = r["stages"]
    strategy = r["strategy"]
    first = SONNET if strategy == "sonnet" else route(case["question"])[0]
    reason = escalation_reason(stages[0]) if strategy == "escalation" else None
    if (
        r["question"] != case["question"]
        or r["trigger"] != reason
        or [s["model"] for s in stages] != ([first, SONNET] if reason else [first])
    ):
        raise ValueError("Маршрут не соответствует правилам")
    calls = []
    for s in stages:
        if (
            not s["calls"]
            or not s.get("reason", "").strip()
            or s.get("review") not in {"pass", "fail"}
        ):
            raise ValueError(f"Нет разметки {r['id']} {strategy} {s['model']}")
        for c in s["calls"]:
            if c["usd"] != call_price(c.copy()) or (
                c["model"] and c["model"] != s["model"]
            ):
                raise ValueError("Ошибка модели или цены вызова")
        if any(s[k] != v for k, v in totals(s["calls"]).items()):
            raise ValueError("Ошибка суммы этапа")
        calls.extend(s["calls"])
        status = verdict(case, s)
        if s.get("status", status) != status:
            raise ValueError("Разметка этапа не совпала с проверкой")
        s["status"] = status
    if (
        r["call_count"] != len(calls)
        or r["sql_calls"] != sum(len(s["queries"]) for s in stages)
        or r["seconds"] < sum(s["seconds"] for s in stages)
        or any(r[k] != v for k, v in totals(calls).items())
    ):
        raise ValueError("Ошибка итогов запуска")
    if r.get("status", stages[-1]["status"]) != stages[-1]["status"]:
        raise ValueError("Итог не совпал с последним этапом")
    r["status"] = stages[-1]["status"]


def load(log):
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    if Counter((r["id"], r["strategy"]) for r in rows) != Counter(schedule()):
        raise ValueError(
            "Ожидается по одному запуску каждой стратегии для каждого вопроса"
        )
    for row in rows:
        validate(row)
    return rows


def fmt(value, precision=6):
    return "н/д" if value is None else f"{value:.{precision}f}"


def budget_chart(groups, path):
    budgets = {k: summarize(group)[2] for k, group in groups.items()}
    if not all(budgets.values()):
        return False
    maximum = max(budgets.values()) * LOAD
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 226">',
        '<rect width="820" height="226" fill="#fafbfc"/>',
        '<g font-family="Arial,sans-serif" fill="#16293a" font-size="16">',
        f'<text x="20" y="32" font-weight="bold">Бюджет на {LOAD} решений за месяц, USD</text>',
    ]
    for i, (strategy, color) in enumerate(
        zip(STRATEGIES, ("#346ba2", "#00785e", "#8754b1"), strict=True)
    ):
        cost = budgets[strategy] * LOAD
        y = 55 + 55 * i
        svg.extend(
            [
                f'<text x="20" y="{y + 20}">{NAMES[strategy]}</text>',
                f'<rect x="190" y="{y}" width="{500 * cost / maximum:.2f}" height="28" fill="{color}" rx="3"/>',
                f'<text x="710" y="{y + 20}">{cost:.4f}</text>',
            ]
        )
    path.write_text("\n".join(svg + ["</g></svg>"]) + "\n")
    return True


def generate(log, out):
    rows = load(log)
    groups = {k: [r for r in rows if r["strategy"] == k] for k in STRATEGIES}
    lines = [
        "# Маршрутизация Claude на 30 новых вопросах",
        "",
        "[Условия](ROUTING_RULES.md) · [Эталон](routing_set.json) · [Журнал](routing_runs.jsonl) · [Тексты и SQL](routing_answers.md)",
        "",
        f"Все суммы в USD. План — {LOAD} решений за месяц. Затраты всех попыток делятся на число зачтённых финальных ответов. Фиксированные платежи приняты нулевыми.",
        "",
        "| Стратегия | Решено | p50, с | p95, с | Вызовы LLM | Попытки SQL | Набор | На решение | В месяц |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    detail = []
    for key, group in groups.items():
        solved, cost, unit = summarize(group)
        times = [r["seconds"] for r in group]
        calls = [c for r in group for s in r["stages"] for c in s["calls"]]
        sql = sum(r["sql_calls"] for r in group)
        lines.append(
            f"| {NAMES[key]} | {solved}/{len(group)} | {quantile(times, 0.5):.3f} | {quantile(times, 0.95):.3f} | {len(calls)} | {sql} | {fmt(cost, 7)} | {fmt(unit, 8)} | {fmt(unit * LOAD if unit is not None else None, 4)} |"
        )
        counts = Counter(c["model"] for c in calls)
        failures = [f"№{r['id']} {r['status']}" for r in group if r["status"] != "ok"]
        detail.extend(
            [
                "",
                "## " + NAMES[key],
                "",
                f"Вызовов Haiku — {counts[HAIKU]}, Sonnet — {counts[SONNET]}. Без цены — {sum(c['usd'] is None for c in calls)}. Без детализации кэша — {sum(c['cached'] is None for c in calls)}.",
                "Незачёты — " + (", ".join(failures) or "нет") + ".",
                "",
                "| Метрика | n | p50 | p90 | p95 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for k, title in [
            ("seconds", "Секунды"),
            ("input", "Вход"),
            ("output", "Выход"),
            ("total", "Всего токенов"),
        ]:
            vals = [r[k] for r in group if r[k] is not None]
            detail.append(
                f"| {title} | {len(vals)} | "
                + " | ".join(
                    fmt(quantile(vals, p), 3) if vals else "н/д"
                    for p in (0.5, 0.9, 0.95)
                )
                + " |"
            )
    lines.extend(
        ["", "| Стратегия | Типовые | Сложные | Граничные |", "|---|---:|---:|---:|"]
    )
    for key, group in groups.items():
        counts = []
        for kind in ("typical", "complex", "edge"):
            part = [r for r in group if QUESTIONS[r["id"]]["kind"] == kind]
            counts.append(f"{sum(r['status'] == 'ok' for r in part)}/{len(part)}")
        lines.append("| " + NAMES[key] + " | " + " | ".join(counts) + " |")
    attempts = [r for r in groups["escalation"] if r["trigger"]]
    lines.extend(
        [
            "",
            "## Что изменил повтор",
            "",
            "Сравниваем два ответа внутри одного запуска. Время и цена второго этапа уже входят в итог.",
            "",
            "| № | Сигнал | Haiku | Sonnet | Доп. USD | Доп. с |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for r in attempts:
        a, b = r["stages"]
        lines.append(
            f"| {r['id']} | {r['trigger']} | {a['status']} | {b['status']} | {fmt(b['usd'])} | {b['seconds']:.3f} |"
        )
    before = [r["stages"][0] for r in groups["escalation"]]
    n_before, total_before, _ = summarize(before)
    n_after, total_after, _ = summarize(groups["escalation"])
    delta = (
        total_after - total_before if None not in (total_after, total_before) else None
    )
    lines.extend(
        [
            "",
            f"До повторов в этой же серии — {n_before} зачётов и {fmt(total_before, 7)} USD. После — {n_after} зачётов и {fmt(total_after, 7)} USD. Доплата за повторы — {fmt(delta, 7)} USD.",
        ]
    )
    out.mkdir(exist_ok=True, parents=True)
    if budget_chart(groups, out / "routing_cost.svg"):
        lines.extend(["", "![Бюджет на месяц](routing_cost.svg)"])
    lines += detail
    audit = [
        "# Ответы на новые вопросы",
        "",
        "Все этапы перечислены в порядке выполнения. Строки SQLite сохранены в [журнале](routing_runs.jsonl).",
    ]
    audit.extend(
        [
            "",
            "| Вопрос | Sonnet | Роутер | Эскалация | Сигнал |",
            "|---|---|---|---|---|",
        ]
    )
    indexed = {(r["id"], r["strategy"]): r for r in rows}
    for i, case in QUESTIONS.items():
        triplet = [indexed[i, k] for k in STRATEGIES]
        outcomes = [
            " → ".join(LABEL[s["model"]] for s in r["stages"]) + " · " + r["status"]
            for r in triplet
        ]
        audit.append(
            f"| {i}. {case['question']} | "
            + " | ".join(outcomes)
            + f" | {triplet[-1]['trigger'] or '—'} |"
        )
    for row in sorted(rows, key=lambda r: (r["id"], STRATEGIES.index(r["strategy"]))):
        audit.extend(
            [
                "",
                f"## {row['id']} · {NAMES[row['strategy']]} · {row['status']}",
                "",
                row["question"],
            ]
        )
        for stage in row["stages"]:
            audit.extend(
                [
                    "",
                    f"### {LABEL[stage['model']]} · {stage['status']} · {fmt(stage['usd'])} USD",
                    "",
                ]
            )
            for q in stage["queries"]:
                audit.extend(["```sql", q["sql"].strip(), "```", ""])
                if "error" in q:
                    audit.extend([q["error"], ""])
            audit.extend(
                [
                    "> "
                    + (stage["answer"] or "Нет ответа").strip().replace("\n", "\n> "),
                    "",
                    stage["reason"],
                ]
            )
    for name, content in [("routing_metrics", lines), ("routing_answers", audit)]:
        (out / (name + ".md")).write_text(
            "\n".join(line.rstrip() for line in content) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=DIR / "routing_runs.jsonl")
    parser.add_argument("--out", type=Path, default=DIR)
    args = parser.parse_args()
    generate(args.log, args.out)
