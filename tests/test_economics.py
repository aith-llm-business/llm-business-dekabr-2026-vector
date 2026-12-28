import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

from evaluation.benchmark import CASES, DIR, OSS, run, tariff
from evaluation.report import generate, quantile, server, summarize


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


class Economics(unittest.TestCase):
    def test_pipeline(self):
        def send(body, key):
            self.assertNotIn("queries", body["messages"][1]["content"])
            self.assertNotIn("expected", str(body))
            return response()

        row, answer = run(CASES[0], OSS, "dummy", send)
        self.assertEqual(row["status"], "ok")
        self.assertEqual(answer["context"]["queries"][0]["rows"][0]["deals"], 273)
        self.assertNotIn("dummy", json.dumps(row))

    def test_edge(self):
        for index, status, message, result in [
            (16, "no_data", "Нет данных", "ok"),
            (19, "clarify", "За какой период?", "ok"),
            (19, "clarify", "За год", "invalid_answer"),
            (27, "clarify", "Какие даты?", "context_mismatch"),
        ]:
            row, _ = run(CASES[index], OSS, "", lambda *_: response(status, message))
            self.assertEqual(row["status"], result)

    @patch("evaluation.benchmark.time.sleep")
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

    @patch("evaluation.benchmark.time.sleep")
    def test_missing(self, sleep):
        row, _ = run(CASES[0], OSS, "", lambda *_: (503, {}))
        self.assertEqual(row["status"], "api_error")
        self.assertEqual(row["call_count"], 2)
        self.assertIsNone(row["usd"])
        self.assertIsNone(row["total"])
        self.assertIsNone(server([row], 1))

    def test_math(self):
        call = dict(
            input=324, cached=64, output=88, provider="PrimeIntellect", model=OSS
        )
        self.assertAlmostEqual(tariff(call), 0.00008992)
        self.assertAlmostEqual(quantile([1, 2, 3, 4], 0.95), 3.85)
        failed = dict(status="invalid_answer", usd=3)
        self.assertEqual(summarize([failed]), (0, 3, None))
        self.assertEqual(summarize([failed, dict(status="ok", usd=1)]), (1, 4, 4))

    def test_reproduce(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            generate(DIR / "runs.jsonl", out)
            ElementTree.parse(out / "cost.svg")
            for name in ("metrics.md", "cost.svg"):
                self.assertEqual((DIR / name).read_bytes(), (out / name).read_bytes())
            duplicate = out / "duplicate.jsonl"
            duplicate.write_text((DIR / "runs.jsonl").read_text() * 2)
            with self.assertRaises(ValueError):
                generate(duplicate, out)
