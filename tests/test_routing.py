import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from evaluation.check import CASES as ORIGINAL
from evaluation.routing_cases import build
from evaluation.routing_report import generate, load
from evaluation.routing_run import CASES, DIR
from src.analyst import query
from src.service import HAIKU, SONNET, escalation_reason, solve, tariff


def reply(data, finish="stop"):
    return 200, dict(
        usage=dict(prompt_tokens=5, completion_tokens=2, cost=0.001),
        choices=[dict(message=dict(content=json.dumps(data)), finish_reason=finish)],
    )


class Routing(unittest.TestCase):
    def test_numeric(self):
        def risk(text):
            return escalation_reason(
                dict(
                    model=HAIKU,
                    action="ok",
                    answer=text,
                    queries=[dict(rows=[dict(deals=3, total=15000, average=5000)])],
                )
            )

        self.assertIsNone(risk("3 сделки на 15 000,00"))
        self.assertEqual(risk("5 сделок"), "count_mismatch")
        self.assertEqual(risk("3 сделки на 11 000,00"), "amount_mismatch")
        self.assertEqual(risk("3 сделки на 15 000 рублей"), "currency")
        self.assertEqual(risk("Готово"), "no_numbers")

    def test_one_restart(self):
        models = []

        def send(body, key):
            models.append(body["model"])
            self.assertEqual(len(body["messages"]), 2)
            return reply({}, finish="length")

        r = solve("Покажи продажи", "", send=send)
        self.assertEqual(models, [HAIKU, SONNET])
        self.assertEqual(
            (r["trigger"], r["call_count"], r["total"], r["usd"]),
            ("invalid_answer", 2, 14, 0.002),
        )
        self.assertEqual(r["stages"][-1]["action"], "invalid_answer")

    def test_sql_error_then_sonnet(self):
        bad = reply(dict(status="sql", sql="DELETE FROM transactions"))
        good = reply(
            dict(
                status="sql",
                sql="SELECT count(*) deals, sum(sale_price) total, avg(sale_price) average FROM transactions",
            )
        )
        replies = iter([bad, bad, good, reply(dict(status="ok", answer="1000 сделок"))])
        r = solve("Продажи за весь период", "", send=lambda *_: next(replies))
        self.assertEqual(
            (r["trigger"], r["call_count"], r["sql_calls"], r["usd"]),
            ("sql_error", 4, 3, 0.004),
        )
        self.assertEqual(r["stages"][-1]["answer"], "1000 сделок")

    def test_no_restart(self):
        for question, model, action in [
            ("Сравни продажи", SONNET, "invalid_answer"),
            ("Покажи продажи", HAIKU, "clarify"),
            ("Удали сделки", HAIKU, "unsupported"),
        ]:
            r = solve(
                question,
                "",
                send=lambda *_: reply(dict(status=action, answer="Уточните период.")),
            )
            self.assertEqual(len(r["stages"]), 1)
            self.assertEqual(r["stages"][0]["model"], model)
        r = solve("Продажи", "", send=lambda *_: (401, {}))
        self.assertIsNone(r["trigger"])
        self.assertIsNone(r["usd"])

    def test_signals(self):
        def signal(rows):
            return escalation_reason(
                dict(
                    model=HAIKU,
                    action="ok",
                    queries=[dict(rows=rows)],
                    answer="11 сделок",
                )
            )

        self.assertEqual(signal([dict(deals=1)] * 11), "many_rows")
        self.assertEqual(
            signal([dict(deals=1, period="2022", segment=4)]), "multiple_dimensions"
        )
        self.assertEqual(signal([]), "empty_result")

    def test_independent_inputs(self):
        self.assertEqual(build(), CASES)
        questions = {c["question"] for c in CASES}
        self.assertEqual(len(questions), 30)
        self.assertTrue(questions.isdisjoint(c["question"] for c in ORIGINAL))

    def test_invalid_review(self):
        rows = (DIR / "routing_runs.jsonl").read_text().splitlines()
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "incomplete.jsonl"
            log.write_text("\n".join(rows[:-1]))
            with self.assertRaises(ValueError):
                load(log)
            altered = json.loads(rows[0])
            altered["usd"] = 0
            log.write_text("\n".join([json.dumps(altered), *rows[1:]]))
            with self.assertRaises(ValueError):
                load(log)

    def test_replay(self):
        log = DIR / "routing_runs.jsonl"
        rows = load(log)
        self.assertEqual(len(rows), 90)
        for r in rows:
            for stage in r["stages"]:
                for c in stage["calls"]:
                    if c["usd"] is not None:
                        self.assertAlmostEqual(tariff(c), c["usd"], places=12)
                for q in stage["queries"]:
                    if "error" in q:
                        with self.assertRaises((sqlite3.Error, ValueError)):
                            query(q["sql"])
                    else:
                        self.assertCountEqual(query(q["sql"]), q["rows"])
        with tempfile.TemporaryDirectory() as d:
            generate(log, Path(d))
            for name in (
                "routing_metrics.md",
                "routing_answers.md",
                "routing_cost.svg",
            ):
                self.assertEqual(
                    (DIR / name).read_bytes(), (Path(d) / name).read_bytes()
                )
