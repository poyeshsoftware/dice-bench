"""Verify extracted files and recompute published decision totals independently."""

import csv, json, hashlib, sys, itertools
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(root):
    data = rows(root / "views.csv")
    assert len(data) == 2232
    groups = defaultdict(list)
    seen = set()
    bysplit = Counter()
    for r in data:
        sid = r["group"]
        assert sid.startswith(r["split"] + "-") and r["view"] in "AB"
        groups[sid].append(r)
        assert r["sha256"] not in seen
        seen.add(r["sha256"])
        for key in ["image", "support"]:
            file = (root / r[key]).resolve()
            assert file.is_relative_to(root.resolve())
            assert sha(file) == r["sha256" if key == "image" else "support_sha256"]
            with Image.open(file) as im:
                assert im.size == (256, 128)
                im.verify()
        if r["covered"] == "-1":
            bysplit[r["split"], r["left"], r["right"], r["view"]] += 1
    assert len(groups) == 1116
    seeds = set()
    for g, (a, b) in groups.items():
        assert {a["view"], b["view"]} == {"A", "B"} and a["background"] != b[
            "background"
        ]
        for k in ["seed_left", "seed_right", "support", "covered", "left", "right"]:
            assert a[k] == b[k]
        seeds.update([a["seed_left"], a["seed_right"]])
    assert len(seeds) == 2232
    for part, n in [("train", 15), ("valid", 4), ("test", 6)]:
        for i, j, v in itertools.product("123456", "123456", "AB"):
            assert bysplit[part, i, j, v] == n
    results = rows(root / "predictions.csv")
    metric = json.loads((root / "metrics.json").read_text())
    assert (
        len(results) == 1728 and sha(root / "balanced.onnx") == metric["model_sha256"]
    )
    summary = defaultdict(Counter)
    refs = {
        (r["group"], r["view"]): (r["left"], r["right"])
        for r in data
        if r["split"] == "test"
    }
    unique = set()
    for r in results:
        key = r["group"], r["view"]
        truth = refs[key]
        assert truth == (r["left"], r["right"])
        pred = r["pred_left"], r["pred_right"]
        d = (
            "reject"
            if "obscured" in pred or float(r["score"]) < float(r["cutoff"])
            else "right"
            if sorted(truth) == sorted(pred)
            else "wrong"
        )
        assert d == r["decision"]
        unique.add((r["model"], *key))
        summary[r["model"], "covered" if "obscured" in truth else "visible"][d] += 1
    assert len(unique) == 1728 and len(summary) == 6
    for (model, part), c in summary.items():
        for d in ["right", "wrong", "reject"]:
            assert c[d] == metric[model][part][d]
    choices = rows(root / "validation.csv")
    assert len(choices) == 51
    assert (
        float(
            min(
                choices,
                key=lambda r: (
                    4 * int(r["wrong"]) + int(r["reject"]),
                    -float(r["threshold"]),
                ),
            )["threshold"]
        )
        == metric["threshold"]
    )
    print("Verified 2232 views, 1116 groups, 51 cutoffs and 1728 decisions.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so assertions are active.")
    verify(Path(sys.argv[1]))
