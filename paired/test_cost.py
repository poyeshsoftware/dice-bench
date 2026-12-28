"""Regression checks for the validation policy and group downloads."""

import csv
import io
import unittest
from collections import Counter

import cost_app as lab


class Checks(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(lab.choose(4)[0], 0.94)
        visible = list(lab.results(4, "visible"))
        self.assertEqual(
            Counter(x["decision"] for x in visible),
            {"right": 285, "wrong": 41, "review": 106},
        )
        self.assertEqual(sum(r["units"] for r in visible), 270)

    def test_reject_duplicate_missing_changed(self):
        rows = [r for pair in lab.PAIRS for r in pair]
        for bad in (
            rows + rows[:1],
            rows[1:],
            [dict(rows[0], left="changed"), *rows[1:]],
            [dict(rows[0], view="C"), *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                lab.cohort(bad)

    def test_every_setting(self):
        for price in range(1, 13):
            minimum, negative = min(
                (int(r["wrong"]) * price + int(r["reject"]), -float(r["threshold"]))
                for r in lab.CURVE
            )
            self.assertEqual(lab.choose(price)[0], -negative)
            for subset, n in [("covered", 144), ("visible", 432)]:
                _summary, figure, _examples = lab.update(price, subset)
                self.assertEqual(figure.data[1].y[0], minimum)
                lines = list(
                    csv.DictReader(
                        io.StringIO(lab.download(1, price, subset)["content"])
                    )
                )
                self.assertEqual(len(lines), n)
                self.assertEqual(set(Counter(r["group"] for r in lines).values()), {2})
                for r in lines:
                    self.assertEqual(float(r["threshold"]), -negative)
                    self.assertEqual(
                        int(r["units"]),
                        {"review": 1, "right": 0, "wrong": price}[r["decision"]],
                    )
                    if subset == "covered":
                        self.assertNotEqual(r["decision"], "right")

    def test_edges(self):
        r = {
            "pred_left": "3",
            "pred_right": "2",
            "left": "2",
            "right": "3",
            "score": ".94",
        }
        self.assertEqual(lab.label(r, 0.94), "right")
        self.assertEqual(lab.label(r, 0.95), "review")
        self.assertEqual(lab.label(dict(r, left="obscured"), 0.94), "wrong")
        self.assertEqual(lab.label(dict(r, pred_left="obscured"), 0.94), "review")


if __name__ == "__main__":
    unittest.main()
