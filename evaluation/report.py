"""Recalculate the checkpoint from anonymous call records, without API or SQLite."""

import argparse
import json
from collections import Counter
from math import floor
from pathlib import Path

from evaluation.benchmark import DIR
from evaluation.check import BY_ID, CASES, verdict
from src.service import HAIKU, MODELS, OSS, SONNET, call_price, route, totals

LOAD = 220
HOURS = 22 * 8
PEAK = 3
FIXED = 1019 / 36 + 10 + 20 + 0.005 * 720 * 0.20
LABEL = {OSS: "GPT-OSS 20B", HAIKU: "Claude Haiku 5.5", SONNET: "Claude Sonnet 5.5"}


def quantile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    i = floor(position)
    return ordered[i] + (ordered[min(i + 1, len(ordered) - 1)] - ordered[i]) * (
        position - i
    )


def summarize(rows):
    solved = sum(r["status"] == "ok" for r in rows)
    costs = [r["usd"] for r in rows if r["usd"] is not None]
    total = sum(costs) if len(costs) == len(rows) else None
    unit = total / solved if solved and total is not None else None
    return solved, total, unit


def hybrid_summary(records):
    """Retrospective selection only. Never count these as additional paid runs."""
    index = {(r["model"], r["id"]): r for r in records}
    decisions = [(case, *route(case["question"])) for case in CASES]
    if any((m, case["id"]) not in index for case, m, _ in decisions):
        return []
    chosen = [index[m, case["id"]] for case, m, _ in decisions]
    lines = [
        "",
        "## Гибридный выбор Claude по вопросу",
        "",
        "Расчёт по сохранённым ответам без новых вызовов. Правила разработаны на знакомых вопросах. Время подбора модели не измерялось. В расчёт входят все вызовы выбранного запуска, включая ошибки.",
        "",
        "| Стратегия | Решено | p50, с | p95, с | Набор, USD | На решение, USD | В месяц, USD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in (HAIKU, SONNET, None):
        rows = [r for r in records if r["model"] == m] if m else chosen
        if len(rows) != len(CASES):
            continue
        solved, total, unit = summarize(rows)
        if unit is None:
            continue
        times = [r["seconds"] for r in rows]
        label = LABEL[m] if m else "Гибрид"
        lines.append(
            f"| {label} | {solved}/{len(rows)} | {quantile(times, 0.5):.3f} | {quantile(times, 0.95):.3f} | {total:.8f} | {unit:.8f} | {unit * LOAD:.4f} |"
        )
    counts = Counter(r["model"] for r in chosen)
    lines.extend(
        [
            "",
            f"Haiku выбрана для {counts[HAIKU]} вопросов, Sonnet для {counts[SONNET]}.",
            "",
            "<details><summary>Выбор по каждому вопросу</summary>",
            "",
            "| Вопрос | Модель | Правило | Исход |",
            "|---|---|---|---|",
        ]
    )
    for (case, m, reason), r in zip(decisions, chosen, strict=True):
        lines.append(
            f"| {case['id']}. {case['question']} | {LABEL[m]} | {reason} | {r['status']} |"
        )
    return lines + ["", "</details>"]


def server(rows, solved):
    calls = [c for r in rows for c in r["calls"]]
    if not solved or any(c["input"] is None or c["output"] is None for c in calls):
        return None
    if any(c["input"] + c["output"] > 8192 for c in calls):
        return None
    seconds = (
        sum(c["input"] / 250 + c["output"] / 25 + 0.2 for c in calls) + 0.05 * len(rows)
    ) / solved
    capacity = floor(HOURS * 3600 / PEAK / seconds)
    variable = 0.045 * 0.20 * seconds / 3600
    return seconds, capacity, variable


def crossing(price, variable):
    return FIXED / (price - variable) if price > variable else None


def chart(prices, capacity, variable, path):
    xmax = max(LOAD, capacity) * 1.08
    ymax = max(max(prices.values()) * xmax, FIXED + capacity * variable) * 1.12

    def x(n):
        return 82 + 820 * n / xmax

    def y(n):
        return 424 - 332 * n / ymax

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 575">',
        '<rect width="960" height="516" fill="white"/>',
        '<g font-family="Arial,sans-serif" font-size="15" fill="#172947">',
    ]

    def label(a, b, text, anchor="start"):
        svg.append(f'<text x="{a}" y="{b}" text-anchor="{anchor}">{text}</text>')

    def line(a, b, c, d, color, width=1, dash="none"):
        svg.append(
            f'<path d="M{a},{b} L{c},{d}" stroke="{color}" '
            f'stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    label(26, 30, "USD в месяц")
    for i in range(6):
        amount = ymax * i / 5
        line(82, y(amount), 902, y(amount), "#d8dfe8")
        label(70, y(amount) + 5, f"{amount:.2f}", "end")
        label(x(xmax * i / 5), 450, f"{xmax * i / 5:.0f}", "middle")
    label(490, 493, "Решённые задачи за месяц", "middle")
    for n, title, anchor in [
        (LOAD, f"Пилот · {LOAD}", "start"),
        (capacity, f"Предел · {capacity}", "end"),
    ]:
        line(x(n), 85, x(n), 424, "#65758c", 1.5, "6 5")
        label(x(n), 76, title, anchor)
    for i, (model, color) in enumerate(
        [(OSS, "#007665"), (HAIKU, "#5d48cd"), (SONNET, "#0075b8"), (None, "#b54a16")]
    ):
        pos = 159 + i * 204
        line(pos, 25, pos + 24, 25, color, 4)
        label(pos + 32, 30, LABEL[model] + " API" if model else "Mac mini · OSS")
        at_limit = prices[model] * capacity if model else FIXED + capacity * variable
        line(pos, 545, pos + 24, 545, color, 4)
        label(pos + 32, 550, f"{LABEL[model] if model else 'Сервер'} · {at_limit:.2f}")
        if model:
            line(
                x(0),
                y(0),
                x(xmax),
                y(prices[model] * xmax),
                color,
                3,
                "7 5" if model == HAIKU else "none",
            )
            point = crossing(prices[model], variable)
            if point and point <= capacity:
                svg.append(
                    f'<circle cx="{x(point)}" cy="{y(prices[model] * point)}" r="6" fill="{color}"/>'
                )
                label(x(point), y(prices[model] * point) - 10, f"{point:.1f}", "middle")
        else:
            line(x(0), y(FIXED), x(capacity), y(FIXED + capacity * variable), color, 3)
    label(26, 550, f"При {capacity} задачах")
    if all(prices[m] * capacity < FIXED + capacity * variable for m in prices):
        label(162, 197, "Все три API дешевле сервера")
        label(162, 219, "в пределах его мощности.")
    path.write_text("\n".join(svg + ["</g></svg>"]), encoding="utf-8")


def generate(log, out):
    records = [json.loads(line) for line in log.read_text().splitlines()]
    expected = {(m, c["id"]) for m in MODELS for c in CASES}
    for r in records:
        pair = r["model"], r["id"]
        if pair not in expected:
            raise ValueError(f"Повтор или неизвестный запуск {pair}")
        expected.remove(pair)
        evidence = r.get("evidence")
        if (
            not evidence
            or r["status"] == "pending"
            or r["status"] != verdict(BY_ID[r["id"]], evidence)
            or len(evidence["queries"]) != r["sql_calls"]
        ):
            raise ValueError(f"Проверьте оценку и SQL для {pair}")
        for call in r["calls"]:
            if call_price(call.copy()) != call["usd"]:
                raise ValueError(f"Стоимость вызова не совпадает с источником {pair}")
        if r["call_count"] != len(r["calls"]) or any(
            r[k] != v for k, v in totals(r["calls"]).items()
        ):
            raise ValueError(f"Итоги не совпадают с вызовами {pair}")
    lines = [
        "# Измерения по журналу",
        "",
        f"План — {LOAD} решённых задач в месяц. Все суммы в USD.",
        "",
        "| API | Запуски | Решено | Набор | На решение | В месяц | Полная цена решения |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    prices = {}
    detail = []
    machine = None
    for model in MODELS:
        rows = [r for r in records if r["model"] == model]
        solved, total, unit = summarize(rows)
        name = LABEL[model]
        if unit is not None:
            prices[model] = unit
        if model == OSS:
            machine = server(rows, solved)
        costs = [total, unit, unit * LOAD if unit is not None else None, unit]
        lines.append(
            f"| {name} | {len(rows)} | {solved} | "
            + " | ".join("н/д" if n is None else f"{n:.8f}" for n in costs)
            + " |"
        )
        detail += [
            "",
            f"## {name}",
            "",
            "| Метрика | n | p50 | p90 | p95 |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, title in [
            ("seconds", "Секунды"),
            ("input", "Вход"),
            ("output", "Выход"),
            ("total", "Всего токенов"),
        ]:
            vals = [r[k] for r in rows if r[k] is not None]
            qs = [
                f"{quantile(vals, p):.3f}" if vals else "н/д" for p in (0.5, 0.9, 0.95)
            ]
            detail.append(f"| {title} | {len(vals)} | " + " | ".join(qs) + " |")
        failures = [f"№{r['id']} {r['status']}" for r in rows if r["status"] != "ok"]
        missing = [i for m, i in sorted(expected) if m == model]
        calls = [c for r in rows for c in r["calls"]]
        providers = Counter(c["provider"] or "не указан" for c in calls)
        sql_count = sum(r["sql_calls"] for r in rows)
        repairs = sum("error" in q for r in rows for q in r["evidence"]["queries"])
        detail += [
            "",
            f"Попыток SQL — {sql_count}, из них с ошибками — {repairs}.",
            "Нерешённые задачи — " + (", ".join(failures) or "нет") + ".",
            f"Пропущенные ID — {missing or 'нет'}. Вызовов — {len(calls)}. "
            f"Без стоимости — {sum(c['usd'] is None for c in calls)}. "
            f"Без данных о чтении кэша — {sum(c['cached'] is None for c in calls)}.",
            "Маршруты — " + ", ".join(f"{p} ({n})" for p, n in providers.items()) + ".",
        ]
    lines += [
        "",
        "## Решения по типам вопросов",
        "",
        "| API | Типовые | Сложные | Граничные |",
        "|---|---:|---:|---:|",
    ]
    for model in MODELS:
        counts = []
        for kind in ("typical", "complex", "edge"):
            group = [
                r
                for r in records
                if r["model"] == model and BY_ID[r["id"]]["kind"] == kind
            ]
            counts.append(f"{sum(r['status'] == 'ok' for r in group)}/{len(group)}")
        lines.append("| " + LABEL[model] + " | " + " | ".join(counts) + " |")
    lines += hybrid_summary(records)
    lines += detail
    audit = [
        "# Проверка ответов",
        "",
        "Решения по [критериям](RUBRIC.md). Полные таблицы и затраты доступны в [журнале](runs.jsonl).",
    ]
    by_pair = {(r["model"], r["id"]): r["status"] for r in records}
    audit.extend(
        [
            "",
            "| Вопрос | " + " | ".join(LABEL[m] for m in MODELS) + " |",
            "|---|" + "---|" * len(MODELS),
        ]
    )
    for case in CASES:
        results = [by_pair.get((m, case["id"]), "—") for m in MODELS]
        audit.append(
            f"| {case['id']}. {case['question']} | " + " | ".join(results) + " |"
        )
    for row in sorted(records, key=lambda r: (r["id"], r["model"])):
        ev = row["evidence"]
        audit.extend(
            [
                "",
                f"## №{row['id']} · {LABEL[row['model']]} · {row['status']}",
                "",
                BY_ID[row["id"]]["question"],
                "",
            ]
        )
        for q in ev["queries"]:
            audit.extend(
                [q.get("hypothesis") or "SQL", "", "```sql", q["sql"], "```", ""]
            )
            if "rows" in q:
                audit.extend(["<details><summary>Результат SQLite</summary>", ""])
                if q["rows"]:
                    columns = list(q["rows"][0])
                    audit.extend(
                        ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
                    )
                    for record in q["rows"]:
                        audit.append(
                            "| "
                            + " | ".join(
                                str(record[col]) if record[col] is not None else "NULL"
                                for col in columns
                            )
                            + " |"
                        )
                else:
                    audit.append("Нет строк.")
                audit.extend(["", "</details>", ""])
            if "error" in q:
                audit.extend(["Ошибка инструмента — " + q["error"], ""])
        audit.extend(
            [
                "> " + (ev["answer"] or "Ответ отсутствует").replace("\n", "\n> "),
                "",
                "**Оценка** — " + ev["reason"],
            ]
        )
    out.mkdir(exist_ok=True, parents=True)
    (out / "answers.md").write_text("\n".join(audit) + "\n", encoding="utf-8")
    if machine and not expected and len(prices) == len(MODELS):
        seconds, capacity, var = machine
        chart(prices, capacity, var, out / "cost.svg")
        lines += [
            "",
            "## Один сервер",
            "",
            f"На решение нужно {seconds:.3f} с. Мощность — {capacity} решений в месяц. "
            f"Постоянные расходы — {FIXED:.4f} USD, переменные — {var:.8f} USD на решение.",
            f"При {LOAD} задачах — {FIXED + var * LOAD:.4f} USD в месяц, "
            f"{FIXED / LOAD + var:.6f} USD на решение."
            if LOAD <= capacity
            else "Пилот превышает мощность.",
            "",
            "| API | USD при пределе сервера | Сервер дешевле, задач/мес. |",
            "|---|---:|---|",
        ]
        for m, price in prices.items():
            n = crossing(price, var)
            span = f"{floor(n) + 1}–{capacity}" if n and n < capacity else "нет"
            if n and n > capacity:
                span += f" (расчётное равенство при {n:.1f} за пределом)"
            lines.append(f"| {LABEL[m]} | {price * capacity:.4f} | {span} |")
        lines += [
            "",
            f"При пределе сервер обходится в {FIXED + var * capacity:.4f} USD. "
            f"Самый дешёвый API — {LABEL[min(prices, key=prices.get)]}.",
            "",
            "![Расходы по нагрузке](cost.svg)",
        ]
    else:
        lines += [
            "",
            "Сравнение ограничено. Проверьте полноту журнала, число решений и окно 8192.",
        ]
    (out / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=DIR / "runs.jsonl")
    parser.add_argument("--out", type=Path, default=DIR)
    args = parser.parse_args()
    generate(args.log, args.out)
