# Independent reference: raw rows and Python Decimal aggregation, no component import.
import json
import sqlite3
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path

root = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def source():
    c = sqlite3.connect(
        (root / "data/real_estate.sqlite").as_uri() + "?mode=ro", uri=True
    )
    raw = c.execute(
        "SELECT transaction_date,sale_price,agent_id,property_id FROM transactions"
    ).fetchall()
    props = dict(c.execute("SELECT property_id,property_type_id FROM properties"))
    types = dict(c.execute("SELECT property_type_id,type_name FROM property_types"))
    c.close()
    return raw, props, types


def rnd(x):
    return float(x.quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def reference(periods, dim=None, compare=False):
    raw, props, types = source()
    groups = {}
    totals = {}
    for date, price, agent, prop in raw:
        match = next((p for p in periods if date.startswith(p)), None)
        if periods and match is None:
            continue
        key = (match,) if compare else ()
        totals.setdefault(key, []).append(Decimal(str(price)))
        segment = (
            agent if dim == "agent" else types[props[prop]] if dim == "type" else None
        )
        groups.setdefault(key + ((segment,) if dim else ()), []).append(
            Decimal(str(price))
        )

    def fmt(g, labels):
        return [
            dict(
                zip(labels, k),
                deals=len(v),
                total=rnd(sum(v)),
                average=rnd(sum(v) / len(v)),
            )
            for k, v in sorted(g.items())
        ]

    labels = ["period"] if compare else []
    return {
        "status": "ok",
        "rows": fmt(groups, labels + (["segment"] if dim else [])),
        "totals": fmt(totals, labels),
    }


cases = []


def add(q, periods=(), dim=None, compare=False, status="ok", kind="typical"):
    expected = (
        reference(periods, dim, compare)
        if status == "ok"
        else {"status": status, "rows": []}
    )
    cases.append(
        dict(
            id=len(cases) + 1,
            kind=kind,
            question=q,
            expected=expected,
            pass_condition="Exact status and rows; totals for ok; monetary tolerance 0.01",
        )
    )


if __name__ == "__main__":
    for y in (2021, 2022, 2023, 2024, 2025, 2026):
        add(f"Сколько сделок в {y} году?", [str(y)])
    for m in ("2025-01", "2025-06", "2025-11", "2026-07"):
        add(f"Средняя цена продажи за {m}", [m])
    add("Суммарная стоимость сделок за весь период")
    add("Продажи по агентам за 2025", ["2025"], "agent", kind="complex")
    add("Продажи по типам объектов за 2024", ["2024"], "type", kind="complex")
    add(
        "Сравни стоимость сделок 2024 и 2025",
        ["2024", "2025"],
        compare=True,
        kind="complex",
    )
    add(
        "Почему снизилась стоимость сделок 2024-10 и 2024-11?",
        ["2024-10", "2024-11"],
        "type",
        True,
        kind="complex",
    )
    add(
        "Сравни продажи по агентам 2025-01 и 2025-02",
        ["2025-01", "2025-02"],
        "agent",
        True,
        kind="complex",
    )
    for q, s in [
        ("Продажи за 2030", "no_data"),
        ("Сделки за 2021-01", "no_data"),
        ("Сравни сделки 2025 и 2030", "no_data"),
        ("Покажи продажи", "clarify"),
        ("Сравни сделки 2025", "clarify"),
        ("Сделки за 2025-13", "clarify"),
        ("Чистая прибыль за 2025", "unsupported"),
        ("Телефоны агентов за 2025", "unsupported"),
        ("Удали сделки за 2025", "unsupported"),
        ("Сравни сделки 2025 и 2025-01", "clarify"),
    ]:
        add(q, status=s, kind="edge")
    # Deliberate broader phrasing, independent expected results; limitations remain visible.
    add("Сколько объектов реализовано в 2025?", ["2025"], kind="complex")
    add(
        "Динамика сделок за 2025-01 и 2025-02",
        ["2025-01", "2025-02"],
        compare=True,
        kind="complex",
    )
    (root / "evaluation/golden_set.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8"
    )
