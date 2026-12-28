"""Checkpoint 2: bounded deterministic retrieval, no LLM calls."""

import re, sqlite3
from pathlib import Path

DB = Path(__file__).resolve().parents[1] / "data/real_estate.sqlite"
BASE = " FROM transactions t "
AGG = "COUNT(*) AS deals, ROUND(SUM(t.sale_price),2) AS total, ROUND(AVG(t.sale_price),2) AS average"


def read(sql, params=(), db=DB):
    if not re.match(r"^SELECT\b", sql, re.I) or ";" in sql:
        raise ValueError("Only single SELECT allowed")
    with sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True) as c:
        c.row_factory = sqlite3.Row
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
        functions = {"count", "sum", "avg", "round", "substr", "min", "max"}
        c.set_authorizer(
            lambda a, b, d, e, f: (
                sqlite3.SQLITE_OK
                if a in allowed and (a != sqlite3.SQLITE_FUNCTION or d in functions)
                else sqlite3.SQLITE_DENY
            )
        )
        import time

        deadline = time.monotonic() + 2
        c.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        rows = c.execute(sql, params).fetchmany(501)
        if len(rows) > 500:
            raise ValueError("Result limit")
        return [dict(r) for r in rows]


def assemble(question, db=DB, *, trace=None):
    q = question.lower().strip().replace("ё", "е")

    def stop(status):
        return {"status": status, "rows": []}

    if any(
        x in q
        for x in (
            "прибыл",
            "комисси",
            "выруч",
            "телефон",
            "email",
            "удали",
            "drop",
            "delete",
            "маркетинг",
        )
    ):
        return stop("unsupported")
    periods = re.findall(r"\b(?:19|20)\d{2}(?:-\d{2})?\b", q)
    if any(len(p) == 7 and not 1 <= int(p[-2:]) <= 12 for p in periods):
        return stop("clarify")
    periods = list(dict.fromkeys(periods))
    if not periods and "весь период" not in q:
        return stop("clarify")
    diagnostic = "почему" in q or "причин" in q
    compare = "сравн" in q or diagnostic
    if (compare and len(periods) != 2) or (not compare and len(periods) > 1):
        return stop("clarify")
    if not any(
        x in q for x in ("сдел", "продаж", "стоимост", "цен", "агент", "объект")
    ):
        return stop("unsupported")
    if periods:
        where = (
            " WHERE ("
            + " OR ".join("substr(t.transaction_date,1,?)=?" for p in periods)
            + ")"
        )
        params = tuple(v for p in periods for v in (len(p), p))
    else:
        where = ""
        params = ()
    if compare and len({len(p) for p in periods}) != 1:
        return stop("clarify")
    if "агент" in q:
        dim = "t.agent_id"
        join = ""
    elif "тип" in q or diagnostic:
        dim = "pt.type_name"
        join = " JOIN properties p ON p.property_id=t.property_id JOIN property_types pt ON pt.property_type_id=p.property_type_id "
    else:
        dim = ""
        join = ""
    period_dim = f"substr(t.transaction_date,1,{len(periods[0])})" if compare else ""
    dims = [x for x in (period_dim, dim) if x]
    aliases = [
        x for x in ("period" if period_dim else "", "segment" if dim else "") if x
    ]

    def query(ds, als, j):
        sql = (
            "SELECT "
            + "".join(f"{d} AS {a}, " for d, a in zip(ds, als))
            + AGG
            + BASE
            + j
            + where
        )
        if ds:
            sql += " GROUP BY " + ",".join(ds) + " ORDER BY " + ",".join(ds)
        item = {"sql": sql, "params": list(params)}
        if trace is not None:
            trace.append(item)
        item["rows"] = read(sql, params, db)
        return item

    try:
        main = query(
            [period_dim] if period_dim else [], ["period"] if period_dim else [], ""
        )
        if not main["rows"] or not any(r["deals"] for r in main["rows"]):
            return stop("no_data")
        if compare and len(main["rows"]) != 2:
            return stop("no_data")
        result = query(dims, aliases, join) if dim else main
        return {
            "status": "ok",
            "rows": result["rows"],
            "totals": main["rows"],
            "queries": [main, result] if dim else [main],
            "definition": "transactions: одна строка = сделка; sale_price = стоимость сделки, не доход агентства; валюта не указана в схеме",
        }
    except (sqlite3.Error, ValueError):
        return stop("error")
