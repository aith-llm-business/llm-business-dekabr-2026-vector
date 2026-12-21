import unittest
from src.context import assemble, read


class Tests(unittest.TestCase):
    def test_total(self):
        self.assertEqual(assemble("Сделки за весь период")["rows"][0]["deals"], 1000)

    def test_write(self):
        for sql in (
            "DELETE FROM transactions",
            "SELECT 1; DELETE FROM transactions",
            "PRAGMA table_info(transactions)",
            "ATTACH DATABASE 'x' AS x",
            "SELECT load_extension('x')",
        ):
            with (
                self.subTest(sql=sql),
                self.assertRaises((ValueError, __import__("sqlite3").Error)),
            ):
                read(sql)

    def test_empty(self):
        self.assertEqual(assemble("Сделки за 2030")["status"], "no_data")

    def test_ambiguous(self):
        self.assertEqual(assemble("Продажи")["status"], "clarify")

    def test_error(self):
        self.assertEqual(
            assemble("Сделки за 2025", db="/nonexistent/db.sqlite")["status"], "error"
        )

    def test_diagnostic(self):
        r = assemble("Почему снизилась стоимость сделок 2024-10 и 2024-11?")
        self.assertEqual(len(r["queries"]), 2)
        self.assertEqual(
            sum(x["deals"] for x in r["rows"]), sum(x["deals"] for x in r["totals"])
        )
