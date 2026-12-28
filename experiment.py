"""Reproduce the two baselines, ONNX graph, frozen protocol, examples and audit."""

import argparse, csv, json, shutil, time
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, TensorProto as T, numpy_helper as nh
from PIL import Image
from sklearn.neural_network import MLPClassifier
from reader import features, read, session
from scene import FACES, COUNTS


def load(d):
    rows = list(csv.DictReader((d / "scenes.csv").open()))
    assert len(rows) == 2 * sum(COUNTS.values())
    data = {}
    for split, n in COUNTS.items():
        fields = [r for r in rows if r["split"] == split]
        assert len(fields) == 2 * n
        inputs, counts, labels, glare = [], [], [], []
        for i, row in enumerate(fields):
            name = f"{split}_{i // 2:04d}"
            assert row["scene"] == name and int(row["side"]) == i % 2
            box = (
                (d / split / "labels" / (name + ".txt"))
                .read_text()
                .splitlines()[i % 2]
                .split()
            )
            val = FACES.index(row["class"])
            assert val == int(box[0])
            cx, cy, w, b = map(float, box[1:])
            assert [
                round((cx - w / 2) * 256),
                round((cy - b / 2) * 128),
                round((cx + w / 2) * 256),
                round((cy + b / 2) * 128),
            ] == [int(row[k]) for k in ("left", "top", "right", "bottom")]
            j = i % 2 * 128
            with Image.open(d / split / "images" / (name + ".png")) as im:
                x, c = features(im.crop((j, 0, j + 128, 128)))
            inputs.append(x)
            labels.append(val)
            counts.append(c - 1 if c in range(1, 7) else 6)
            glare.append(int(row["glare"]))
        data[split] = (
            np.stack(inputs),
            np.array(labels),
            np.array(counts),
            np.array(glare),
        )
    return data


def export(model, path="reader.onnx"):
    nodes, arrays = [], []
    inp = "features"
    for i, (w, b) in enumerate(zip(model.coefs_, model.intercepts_)):
        a = f"w{i}"
        c = f"b{i}"
        arrays.extend(
            [
                nh.from_array(w.astype("float32"), a),
                nh.from_array(b.astype("float32"), c),
            ]
        )
        out = f"h{i}"
        nodes.append(h.make_node("Gemm", [inp, a, c], [out]))
        if i < len(model.coefs_) - 1:
            inp = f"r{i}"
            nodes.append(h.make_node("Relu", [out], [inp]))
    nodes.append(h.make_node("Softmax", [out], ["probabilities"], axis=1))
    graph = h.make_graph(
        nodes,
        "Paired dice",
        [h.make_tensor_value_info("features", T.FLOAT, [None, 151])],
        [h.make_tensor_value_info("probabilities", T.FLOAT, [None, 7])],
        arrays,
    )
    m = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(m)
    onnx.save(m, str(path))


def evaluate(y, p, score, t):
    y = y.reshape(-1, 2)
    p = p.reshape(-1, 2)
    ok = (y < 6).all(1)
    accept = (p < 6).all(1) & (score >= t)
    exact = (np.sort(y, axis=1) == np.sort(p, axis=1)).all(1) & ok
    count = lambda x: int(x.sum())
    return dict(
        scenes=len(y),
        readable=count(ok),
        obscured=count(~ok),
        right_before_threshold=count(exact),
        accepted=count(accept),
        accepted_right=count(accept & exact),
        accepted_wrong=count(accept & ~exact),
        accepted_obscured=count(accept & ~ok),
        rejected_readable=count(~accept & ok),
    )


def run(root):
    data = load(root)
    x, y, _, _ = data["train"]
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=900,
        random_state=27,
        learning_rate_init=0.004,
        alpha=0.005,
        tol=0.00002,
        n_iter_no_change=30,
    )
    model.fit(x, y)
    assert list(model.classes_) == list(range(7))
    export(model)
    ort = session()
    results = {"epochs": model.n_iter_}
    samples = Path("examples")
    samples.mkdir(exist_ok=True)
    for split in ["valid", "test"]:
        x, y, c, g = data[split]
        probs = ort.run(None, {"features": x})[0]
        np.testing.assert_allclose(probs, model.predict_proba(x), atol=0.00005)
        p = probs.argmax(axis=1)
        scores = probs.max(1).reshape(-1, 2).min(1)
        if split == "valid":
            # Reward a correct pair +1, penalize a wrong one -4 and abstention 0.
            def utility(t):
                r = evaluate(y, p, scores, t)
                return r["accepted_right"] - 4 * r["accepted_wrong"]

            t = max([0.5, 0.65, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99], key=utility)
            results["threshold"] = t
        results[split] = {
            "pip_count": evaluate(y, c, np.ones(len(y) // 2), 0),
            "model": evaluate(y, p, scores, t),
        }
        gt = g.reshape(-1, 2).max(1)
        for tag, k in [("glare", 1), ("no_glare", 0)]:
            use = gt == k
            results[split][tag] = evaluate(
                y.reshape(-1, 2)[use], p.reshape(-1, 2)[use], scores[use], t
            )
        if split != "test":
            continue
        samples_used = set()
        with open("audit.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "scene",
                    "label_left",
                    "label_right",
                    "raw_left",
                    "raw_right",
                    "min_score",
                    "decision",
                    "glare",
                ]
            )
            for i, (label, pred, s) in enumerate(
                zip(y.reshape(-1, 2), p.reshape(-1, 2), scores)
            ):
                name = f"test_{i:04d}"
                decision = (
                    "reject"
                    if s < t or 6 in pred
                    else "right"
                    if sorted(label) == sorted(pred)
                    else "wrong"
                )
                writer.writerow(
                    [
                        name,
                        *[FACES[a] for a in label],
                        *[FACES[a] for a in pred],
                        round(float(s), 6),
                        decision,
                        int(gt[i]),
                    ]
                )
                tag = decision + ("-masked" if 6 in label else "")
                if tag not in samples_used:
                    samples_used.add(tag)
                    shutil.copy(
                        root / "test" / "images" / (name + ".png"),
                        samples / (tag + ".png"),
                    )
    im = Image.open(samples / "right.png").convert("RGB")
    for _ in range(8):
        read(im, ort, t)
    times = []
    for _ in range(101):
        start = time.perf_counter_ns()
        read(im, ort, t)
        times.append((time.perf_counter_ns() - start) / 1e6)
    results["median_ms_in_memory"] = round(float(np.median(times)), 3)
    Path("metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results["threshold"], results["test"], results["median_ms_in_memory"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    run(p.parse_args().dataset)
