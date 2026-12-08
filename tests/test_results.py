import csv
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


class EvaluationTests(unittest.TestCase):
    def test_holdout_metrics(self):
        rows = read("results/evaluation.csv")
        self.assertEqual(len(rows), 2)
        forest = next(row for row in rows if row["model"] == "Random forest")
        logistic = next(row for row in rows if row["model"] == "Logistic regression")

        self.assertEqual(int(forest["test_accounts"]), 1409)
        self.assertEqual(int(forest["queue"]), 141)
        self.assertEqual(int(forest["observed_churners_in_queue"]), 110)
        self.assertEqual(int(logistic["observed_churners_in_queue"]), 105)
        self.assertAlmostEqual(float(forest["precision_at_capacity"]), 0.780142, places=6)
        self.assertAlmostEqual(float(logistic["precision_at_capacity"]), 0.744681, places=6)
        self.assertAlmostEqual(float(forest["recall_at_capacity"]), 0.294118, places=6)
        self.assertAlmostEqual(float(forest["average_precision"]), 0.652433, places=6)
        self.assertAlmostEqual(float(forest["roc_auc"]), 0.843610, places=6)


class BudgetTests(unittest.TestCase):
    def test_budgets_are_ordered_and_monotonic(self):
        rows = read("results/contact_budgets.csv")
        self.assertEqual(len(rows), 6)
        for model in ("Logistic regression", "Random forest"):
            model_rows = [row for row in rows if row["model"] == model]
            self.assertEqual([int(row["contacts"]) for row in model_rows], [71, 141, 282])
            hits = [int(row["observed_churners"]) for row in model_rows]
            self.assertEqual(hits, sorted(hits))
            self.assertTrue(all(0 <= float(row["recall"]) <= 1 for row in model_rows))

        forest = [row for row in rows if row["model"] == "Random forest"]
        self.assertEqual(int(forest[1]["observed_churners"]), 110)
        self.assertEqual(int(forest[2]["observed_churners"]), 189)
        self.assertAlmostEqual(float(forest[2]["recall"]), 0.505348, places=6)


class SegmentTests(unittest.TestCase):
    def test_contract_segments(self):
        rows = read("results/contract_churn.csv")
        self.assertEqual(len(rows), 3)
        month = next(row for row in rows if row["contract"] == "Month-to-month")
        self.assertEqual(int(month["accounts"]), 3875)
        self.assertEqual(int(month["churned"]), 1655)
        self.assertAlmostEqual(float(month["churn_rate"]), 0.4270967741935484, places=9)
        self.assertEqual(sum(int(row["accounts"]) for row in rows), 7043)
        self.assertEqual(sum(int(row["churned"]) for row in rows), 1869)

    def test_chart_exists(self):
        self.assertGreater((ROOT / "results/outreach.png").stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
