import csv
import json
import unittest
from pathlib import Path
from PIL import Image
from reader import features, session, read


class TestReader(unittest.TestCase):
    def test_bad_geometry(self):
        with self.assertRaises(ValueError):
            features(Image.new("RGB", (130, 128)))
        with self.assertRaises(ValueError):
            read(Image.new("RGB", (512, 256)), None, 0.5)

    def test_known_answers(self):
        m = session()
        threshold = json.loads(Path("metrics.json").read_text())["threshold"]
        for name, expected in [
            ("right", [1, 1]),
            ("reject", None),
            ("reject-masked", None),
            ("wrong", [3, 4]),
        ]:
            with Image.open("examples/" + name + ".png") as im:
                self.assertEqual(read(im, m, threshold)["pair"], expected)

    def test_recount(self):
        r = json.loads(Path("metrics.json").read_text())
        with open("audit.csv") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(set(x["scene"] for x in rows)), 216)
        for tag in ("wrong", "right"):
            self.assertEqual(
                sum(x["decision"] == tag for x in rows),
                r["test"]["model"]["accepted_" + tag],
            )
        for x in rows:
            if x["decision"] == "reject":
                continue
            self.assertEqual(
                x["decision"] == "right",
                sorted([x["label_left"], x["label_right"]])
                == sorted([x["raw_left"], x["raw_right"]]),
            )


if __name__ == "__main__":
    unittest.main()
