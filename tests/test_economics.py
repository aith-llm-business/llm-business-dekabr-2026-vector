import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

from evaluation.benchmark import CASES, DIR, run
from evaluation.check import BY_ID, check, reviewed, verdict
from evaluation.report import generate, quantile, server, summarize
from src.analyst import analyze, query
from src.service import HAIKU, MODELS, OSS, SONNET, execute, route, tariff


def response(status="ok", text="273 сделки"):
    return 200, dict(
        model=OSS,
        provider="Groq",
        choices=[
            dict(
                finish_reason="stop",
                message=dict(content=json.dumps(dict(status=status, answer=text))),
            )
        ],
        usage=dict(prompt_tokens=100, completion_tokens=20, cost=0.001),
    )


SQL = """SELECT COUNT(*) AS deals, ROUND(SUM(sale_price),2) AS total,
ROUND(AVG(sale_price),2) AS average FROM transactions"""


def sql_response(sql):
    code, data = response()
    data["choices"][0]["message"]["content"] = json.dumps(dict(status="sql", sql=sql))
    return code, data


class Economics(unittest.TestCase):
    def test_route(self):
        for question, model in [
            ("Сколько продаж в 2023?", HAIKU),
            ("Средняя цена квартиры в 2024-06", HAIKU),
            ("Сравни 2024 и 2024-05", HAIKU),
            ("Какая прибыль у агентства по годам?", HAIKU),
            ("Сравни вырученные суммы продажи объектов", SONNET),
            ("ПРОДАЖИ   ПО АГЕНТАМ за 2022", SONNET),
            ("Покажи продажи за 2021 и 2022", SONNET),
            ("Почему снизились цены?", SONNET),
            ("Кто лучший агент по продажам?", SONNET),
        ]:
            with self.subTest(question=question):
                self.assertEqual(route(question)[0], model)

    def test_hybrid_stays_on_model(self):
        for question, model in [
            ("Сколько сделок за весь период?", HAIKU),
            ("Продажи по агентам за весь период", SONNET),
        ]:
            selected = []
            replies = iter(
                [
                    sql_response("DELETE FROM transactions"),
                    sql_response(SQL),
                    response(text="1000 сделок"),
                ]
            )

            def send(body, key):
                selected.append(body["model"])
                return next(replies)

            result = execute(question, "dummy", send=send)
            self.assertEqual(selected, [model] * 3)
            self.assertEqual(result["action"], "ok")
            self.assertEqual(result["model"], model)
            self.assertEqual(result["usd"], 0.003)

    def test_pipeline(self):
        def send(body, key):
            self.assertNotIn("queries", body["messages"][1]["content"])
            self.assertNotIn("expected", str(body))
            if len(body["messages"]) == 2:
                self.assertNotIn("273", str(body))
                return sql_response(SQL + " WHERE substr(transaction_date,1,4)='2021'")
            self.assertIn("273", body["messages"][-1]["content"])
            return response()

        row, answer = run(CASES[0], OSS, "dummy", send)
        self.assertEqual(row["status"], "pending")
        self.assertEqual(row["call_count"], 2)
        self.assertEqual(verdict(CASES[0], answer), "pending")
        self.assertEqual(
            verdict(CASES[0], dict(answer, review="pass", reason="273")), "ok"
        )
        wrong = dict(answer, answer="500 сделок", review="fail", reason="В таблице 273")
        self.assertEqual(verdict(CASES[0], wrong), "wrong_answer")
        self.assertEqual(check(CASES[1], "ok", answer["queries"]), "wrong_data")
        self.assertEqual(answer["queries"][0]["rows"][0]["deals"], 273)
        self.assertNotIn("dummy", json.dumps(row))

    def test_edge(self):
        for index, status, message, result in [
            (16, "no_data", "Нет данных", "missing_sql"),
            (19, "clarify", "За какой период?", "pending"),
            (19, "clarify", "Укажите период.", "pending"),
            (27, "clarify", "Какие даты?", "wrong_action"),
        ]:
            row, _ = run(CASES[index], OSS, "", lambda *_: response(status, message))
            self.assertEqual(row["status"], result)

    @patch("src.service.time.sleep")
    def test_retry(self, sleep):
        replies = iter(
            [
                (
                    503,
                    {"usage": dict(prompt_tokens=10, completion_tokens=2, cost=0.002)},
                ),
                response(),
            ]
        )
        row, _ = run(CASES[0], OSS, "", lambda *_: next(replies))
        self.assertEqual((row["call_count"], row["total"], row["usd"]), (2, 132, 0.003))
        sleep.assert_called_once_with(1)

    @patch("src.service.time.sleep")
    def test_missing(self, sleep):
        row, _ = run(CASES[0], OSS, "", lambda *_: (503, {}))
        self.assertEqual(row["status"], "api_error")
        self.assertEqual(row["call_count"], 2)
        self.assertIsNone(row["usd"])
        self.assertIsNone(row["total"])
        self.assertIsNone(server([row], 1))

    def test_readonly(self):
        self.assertEqual(
            query(
                "WITH t AS (SELECT sale_price FROM transactions) "
                + SQL.replace("FROM transactions", "FROM t")
            )[0]["deals"],
            1000,
        )
        for sql in (
            "DELETE FROM transactions",
            "SELECT 1; SELECT 2",
            "PRAGMA table_info(transactions)",
            "ATTACH DATABASE 'x' AS x",
            "WITH t AS (SELECT 1) DELETE FROM transactions",
            SQL + " WHERE client_id=3",
            SQL + " WHERE readfile('x') IS NULL",
            SQL + " WHERE load_extension('x')",
            SQL + " WHERE EXISTS(SELECT 1 FROM agents)",
            SQL + " GROUP BY transaction_id",
            SQL + " WHERE EXISTS(SELECT 1 FROM sqlite_master)",
            "SELECT * FROM transactions",
        ):
            with self.subTest(sql=sql), self.assertRaises((ValueError, sqlite3.Error)):
                query(sql)

    def test_repair(self):
        replies = iter(
            [
                sql_response("DELETE FROM transactions"),
                sql_response(SQL),
                response(text="870798679,64"),
            ]
        )
        row, a = run(CASES[10], OSS, "", lambda *_: next(replies))
        self.assertEqual(
            (row["status"], row["call_count"], row["sql_calls"]), ("pending", 3, 2)
        )
        self.assertIn("error", a["queries"][0])
        row, _ = run(
            CASES[0], OSS, "", lambda *_: sql_response("DELETE FROM transactions")
        )
        self.assertEqual((row["status"], row["call_count"]), ("sql_error", 2))

    def test_diagnostic_limit(self):
        status, _, trace = analyze("Почему?", lambda _: dict(status="sql", sql=SQL))
        self.assertEqual((status, len(trace)), ("sql_limit", 3))
        actions = iter([dict(status="sql", sql=SQL), dict(status="ok", answer="Вывод")])
        self.assertEqual(
            analyze("Почему?", lambda _: next(actions))[0], "missing_diagnosis"
        )

    def test_replay_measured_sql(self):
        for file in ("runs.jsonl", "diagnosis_initial.jsonl"):
            for line in (DIR / file).read_text().splitlines():
                r = json.loads(line)
                ev = r["evidence"]
                self.assertEqual(r["status"], verdict(BY_ID[r["id"]], ev))
                for item in ev["queries"]:
                    if "rows" in item:
                        self.assertCountEqual(query(item["sql"]), item["rows"])
                    else:
                        with self.assertRaises((ValueError, sqlite3.Error)):
                            query(item["sql"])
                for c in r["calls"]:
                    self.assertAlmostEqual(tariff(c), c["usd"], places=12)

    def test_sonnet_cost_and_coverage(self):
        call = dict(input=1000, cached=200, output=100, provider=None, model=SONNET)
        self.assertAlmostEqual(tariff(call), 0.00262)
        rows = [
            json.loads(line) for line in (DIR / "runs.jsonl").read_text().splitlines()
        ]
        self.assertCountEqual(
            [(r["model"], r["id"]) for r in rows],
            [(m, c["id"]) for m in MODELS for c in CASES],
        )
        self.assertIn("Claude Sonnet 5.5", (DIR / "cost.svg").read_text())

    def test_math(self):
        call = dict(
            input=324, cached=64, output=88, provider="PrimeIntellect", model=OSS
        )
        self.assertAlmostEqual(tariff(call), 0.00008992)
        self.assertAlmostEqual(quantile([1, 2, 3, 4], 0.95), 3.85)
        failed = dict(status="invalid_answer", usd=3)
        self.assertEqual(summarize([failed]), (0, 3, None))
        self.assertEqual(summarize([failed, dict(status="ok", usd=1)]), (1, 4, 4))

    def test_review_is_bound_to_run(self):
        row, answer = run(
            CASES[19], OSS, "", lambda *_: response("clarify", "Укажите период.")
        )
        answer.update({k: row[k] for k in ("id", "model", "started")})

        def finish():
            return next(reviewed([json.dumps(row)], [json.dumps(answer)]))

        with self.assertRaises(ValueError):
            finish()
        answer.update(review="pass", reason="Уточнение периода")
        self.assertEqual(finish()["status"], "ok")
        answer.update(started="wrong run")
        with self.assertRaises(ValueError):
            finish()

    def test_reproduce(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            generate(DIR / "runs.jsonl", out)
            ElementTree.parse(out / "cost.svg")
            for name in ("metrics.md", "cost.svg", "answers.md"):
                self.assertEqual((DIR / name).read_bytes(), (out / name).read_bytes())
            duplicate = out / "duplicate.jsonl"
            duplicate.write_text((DIR / "runs.jsonl").read_text() * 2)
            with self.assertRaises(ValueError):
                generate(duplicate, out)
