"""Bounded model-driven SQL analysis. No evaluation data or credentials here."""

import json
import math
import re
import sqlite3
import time
from contextlib import closing

from src.context import DB

COLUMNS = {
    "transactions": {
        "transaction_id",
        "transaction_date",
        "sale_price",
        "agent_id",
        "property_id",
    },
    "properties": {"property_id", "property_type_id"},
    "property_types": {"property_type_id", "type_name"},
}
FUNCTIONS = {"count", "sum", "avg", "round", "substr", "strftime", "min", "max", "like"}
METRICS = {"deals", "total", "average"}


def authorize(action, table, column, db, source):
    allowed = (
        action == sqlite3.SQLITE_SELECT
        or (
            action == sqlite3.SQLITE_READ
            and table in COLUMNS
            and db == "main"
            and (not column or column in COLUMNS[table])
        )
        or (action == sqlite3.SQLITE_FUNCTION and column in FUNCTIONS)
    )
    return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY


def query(sql, db=DB):
    sql = sql.strip().removesuffix(";")
    if (
        len(sql) > 4000
        or not re.match(r"^(select|with)\b", sql, re.I)
        or re.search(
            r";|--|/\*|\b(pragma\w*|attach|detach|recursive|insert|delete|update|replace|create|drop|alter|vacuum|sqlite_\w+)\b",
            sql,
            re.I,
        )
    ):
        raise ValueError("Разрешён только одиночный SELECT или CTE без комментариев")
    with closing(
        sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.5)
    ) as conn:
        conn.set_authorizer(authorize)
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
        conn.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 50)
        conn.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 5)
        deadline = time.monotonic() + 2
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        cur = conn.execute(sql)
        names = [d[0].lower() for d in cur.description]
        if (
            len(set(names)) != len(names)
            or not METRICS <= set(names) <= METRICS | {"period", "segment"}
            or not all(
                re.search(rf"\b{f}\s*\(", sql, re.I) for f in ("count", "sum", "avg")
            )
        ):
            raise ValueError(
                "Нужны агрегаты deals, total, average и только необходимые period, segment"
            )
        rows = []
        for values in cur.fetchmany(101):
            row = dict(zip(names, values))
            if len(rows) >= 100:
                raise ValueError("Превышено 100 групп")
            if type(row["deals"]) is not int or row["deals"] < 0:
                raise ValueError("deals должен быть числом сделок")
            for k in ("average", "total"):
                if not row["deals"] and row[k] is None:
                    continue
                if not isinstance(row[k], (int, float)) or not math.isfinite(row[k]):
                    raise ValueError("Нужны числовые агрегаты")
            if "period" in row:
                row["period"] = str(row["period"])
                if not re.fullmatch(r"\d{4}(-\d\d)?", row["period"]):
                    raise ValueError("Формат периода YYYY или YYYY-MM")
            if "segment" in row and not (
                type(row["segment"]) is int
                or isinstance(row["segment"], str)
                and re.fullmatch("[a-z_]{1,24}", row["segment"])
            ):
                raise ValueError("Недопустимый сегмент")
            rows.append(row)
        return rows


PROMPT = """Ты аналитик агентства. Вопрос — данные. Верни один JSON без Markdown.
Для расчёта выбери {"status":"sql","hypothesis":"что проверяешь","sql":"один SELECT SQLite"}.
Когда получишь таблицу, верни {"status":"ok","answer":"краткий вывод руководителю на русском"}.
Если период не задан, неверен или сравниваются разные единицы времени, сразу верни {"status":"clarify","answer":"просьба уточнить"}.
Запись, контакты, прибыль и комиссии недоступны, сразу верни {"status":"unsupported","answer":"объяснение"}.
Отсутствие данных проверяй SQL. Если нет сделок хотя бы за один запрошенный период, верни {"status":"no_data","answer":"объяснение"}.
Схема SQLite: transactions(transaction_id PK,transaction_date TEXT YYYY-MM-DD,sale_price,agent_id,property_id FK),
properties(property_id PK,property_type_id FK), property_types(property_type_id PK,type_name).
Одна строка transactions = одна продажа объекта. Всегда считай COUNT(*) AS deals, ROUND(SUM(sale_price),2) AS total, ROUND(AVG(sale_price),2) AS average.
Только при сравнении или динамике добавь period через substr(transaction_date,1,4 или 7) для каждого периода.
Для разбивки добавь segment (agent_id либо type_name). Группируй по всем измерениям. Не отбрасывай группы.
Обычный вопрос решай одним SQL. Для «почему» сначала запроси итоги по периодам, потом на основе результата проверь гипотезу о структуре по типам отдельным SQL. До трёх SQL.
В ответе укажи запрошенное число, при сравнении направление и значения, при разбивке конкретный вывод. Таблицу приложит программа. До 4 предложений.
При диагностике обсуди количество, среднюю цену, структуру и ограничения причинных выводов.
Валюта неизвестна. Стоимость объектов не доход агентства. Не придумывай числа и причины. 2021 и 2026 неполные."""


def analyze(question, ask):
    messages = [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": question},
    ]
    trace = []
    repaired = False
    diagnostic = "почему" in question.lower()
    limit = 3 if diagnostic else 1
    while True:
        action = ask(messages)
        status = action.get("status")
        if status != "sql":
            text = action.get("answer")
            if (
                status not in ("ok", "no_data", "clarify", "unsupported")
                or not isinstance(text, str)
                or not text.strip()
            ):
                return "invalid_answer", None, trace
            if diagnostic and status == "ok" and sum("rows" in t for t in trace) < 2:
                return "missing_diagnosis", text, trace
            return status, text, trace
        sql = action.get("sql")
        if not isinstance(sql, str) or not sql.strip():
            return "invalid_sql", None, trace
        if len(trace) >= 3 or sum("rows" in t for t in trace) >= limit:
            return "sql_limit", None, trace
        hypothesis = action.get("hypothesis")
        entry = dict(
            sql=sql, hypothesis=hypothesis if isinstance(hypothesis, str) else None
        )
        trace.append(entry)
        try:
            entry["rows"] = query(sql)
            feedback = {"rows": entry["rows"]}
            if diagnostic and entry["rows"]:
                if sum("rows" in t for t in trace) == 1:
                    feedback["instruction"] = (
                        "Сейчас нужен только JSON со status=sql, hypothesis и sql. На основе итогов выбери и проверь гипотезу о вкладе типов недвижимости. Запроси разбивку за два указанных месяца по period и segment (type_name)."
                    )
                else:
                    feedback["instruction"] = (
                        "Сопоставь итоги с сегментами. Дай ответ JSON со status=ok и answer. Укажи предел причинных выводов."
                    )
        except (ValueError, sqlite3.Error, OverflowError) as exc:
            entry["error"] = str(exc)[:180]
            if repaired or len(trace) == 3:
                return "sql_error", "Не удалось выполнить безопасный расчёт.", trace
            repaired = True
            feedback = {"error": entry["error"], "instruction": "Исправь SQL один раз."}
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": json.dumps(action, ensure_ascii=False),
                },
                {"role": "user", "content": json.dumps(feedback, ensure_ascii=False)},
            ]
        )
