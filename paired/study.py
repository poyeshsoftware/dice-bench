"""Generate controlled views, train on the balanced partition and audit decisions."""

from pathlib import Path
from collections import Counter
import csv, json, hashlib, sys, itertools
import numpy as np
from PIL import Image
from sklearn.neural_network import MLPClassifier
import onnxruntime as rt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reader import features, session
from scene import render, STYLES, FACES
from experiment import export

PALETTES = dict(
    train=(STYLES["train"][0], STYLES["train"][2]),
    valid=((111, 52, 59), (58, 110, 102)),
    test=((51, 41, 98), (122, 110, 51)),
)
N = dict(train=540, valid=144, test=216)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def savecsv(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def gen(root):
    rows = []
    splits = {}
    seen = set()
    for j, (part, n) in enumerate(N.items()):
        images = root / part
        images.mkdir(parents=True, exist_ok=True)
        x = []
        y = []
        for i in range(n + 72):
            scene = f"{part}-{i:04d}"
            seed = 4000000 + 1000000 * j + 2 * i
            assert not seen.intersection([seed, seed + 1])
            seen.update([seed, seed + 1])
            cover = (i - n) // 36 if i >= n else -1
            values = (i % 6 + 1, (i // 6) % 6 + 1)
            noise = []
            for view, rgb in zip("AB", PALETTES[part]):
                mask = np.empty((128, 256), bool)
                panels = []
                labels = []
                for side, face in enumerate(values):
                    panel, box, label, glare, angle = render(
                        part,
                        seed + side,
                        face,
                        background=rgb,
                        conceal=cover == side,
                        support=mask[:, 128 * side : 128 * (side + 1)],
                    )
                    panels.append(np.asarray(panel))
                    labels.append(label)
                    noise.append((box, label, glare, angle))
                    x.append(features(panel)[0])
                    y.append(FACES.index(label))
                im = np.concatenate(panels, axis=1)
                file = images / (scene + view + ".png")
                Image.fromarray(im).save(file)
                outline = images / (scene + "-support.png")
                if view == "A":
                    first = im
                    support = mask.copy()
                    Image.fromarray(mask).save(outline)
                else:
                    assert noise[:2] == noise[2:] and (support == mask).all()
                    assert not np.array_equal(first, im)
                    # Interior pixels are invariant. Filter boundaries can reflect table light.
                    inner = np.lib.stride_tricks.sliding_window_view(
                        mask, (19, 19)
                    ).all((-1, -2))
                    assert inner.any() and np.array_equal(
                        first[9:-9, 9:-9][inner], im[9:-9, 9:-9][inner]
                    )
                rows.append(
                    dict(
                        split=part,
                        group=scene,
                        seed_left=seed,
                        seed_right=seed + 1,
                        view=view,
                        background=" ".join(map(str, rgb)),
                        covered=cover,
                        left=labels[0],
                        right=labels[1],
                        image=file.relative_to(root).as_posix(),
                        support=outline.relative_to(root).as_posix(),
                        sha256=digest(file),
                        support_sha256=digest(outline),
                    )
                )
        splits[part] = (np.stack(x), np.array(y).reshape(-1, 2))
        print("Generated", part, len(y) // 2, "views", flush=True)
    assert len(set(r["sha256"] for r in rows)) == len(rows)
    savecsv(root / "views.csv", rows)
    return splits


def raw(probs):
    return probs.argmax(1).reshape(-1, 2), probs.max(1).reshape(-1, 2).min(1)


def same(y, p):
    return (np.sort(y, axis=1) == np.sort(p, axis=1)).all(1) & (y < 6).all(1)


def decisions(y, p, s, t):
    accept = (s >= t) & (p < 6).all(1)
    return np.where(accept, np.where(same(y, p), "right", "wrong"), "reject")


def fit(root, data):
    x, y = data["train"]
    clf = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=900,
        random_state=27,
        learning_rate_init=0.004,
        alpha=0.005,
        tol=0.00002,
        n_iter_no_change=30,
    ).fit(x, y.flatten())
    assert clf.classes_.tolist() == list(range(7))
    export(clf, root / "balanced.onnx")
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 1
    mod = rt.InferenceSession(
        str(root / "balanced.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    x, y = data["valid"]
    prob = mod.run(None, {"features": x})[0]
    np.testing.assert_allclose(prob, clf.predict_proba(x), atol=0.00005)
    p, s = raw(prob)
    curve = []
    for t in range(50, 101):
        c = Counter(decisions(y, p, s, t / 100))
        curve.append(
            dict(
                threshold=t / 100,
                cost=4 * c["wrong"] + c["reject"],
                wrong=c["wrong"],
                reject=c["reject"],
                right=c["right"],
            )
        )
    savecsv(root / "validation.csv", curve)
    return mod, min(curve, key=lambda r: (r["cost"], -r["threshold"]))["threshold"]


def summarize(y, p, dec):
    exact = same(y, p).reshape(-1, 2).astype(int)
    delta = exact[:, 1] - exact[:, 0]
    o = np.sort(p, axis=1).reshape(-1, 2, 2)
    right = int((dec == "right").sum())
    wrong = int((dec == "wrong").sum())
    trans = Counter(a + " to " + b for a, b in dec.reshape(-1, 2))
    out = dict(
        groups=len(delta),
        raw_pair_flips=int(np.any(o[:, 0] != o[:, 1], axis=1).sum()),
        right=right,
        wrong=wrong,
        reject=len(dec) - right - wrong,
        coverage=(right + wrong) / len(dec),
        conditional_error=wrong / (right + wrong) if right + wrong else None,
        transitions=dict(trans),
    )
    if (y < 6).all():
        rng = np.random.default_rng(1098)
        means = rng.choice(delta, (2000, len(delta)), replace=True).mean(1)
        out.update(
            raw_exact_counts=exact.sum(0).tolist(),
            difference=float(delta.mean()),
            interval=np.quantile(means, [0.025, 0.975]).tolist(),
        )
    return out


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    data = gen(root)
    balanced, t = fit(root, data)
    train_y = data["train"][1]
    freq = Counter(tuple(map(int, sorted(a))) for a in train_y if max(a) < 6)
    fallback = min(freq, key=lambda x: (-freq[x], x))
    metrics = {
        "frozen_model_sha256": digest(ROOT / "reader.onnx"),
        "model_sha256": digest(root / "balanced.onnx"),
        "threshold": t,
    }
    x, y = data["test"]
    results = []
    for name, m, cut in [
        ("background", None, 0),
        ("original", session(), 0.75),
        ("balanced", balanced, t),
    ]:
        if m is None:
            p = np.tile(fallback, (len(y), 1))
            s = np.ones(len(y))
        else:
            p, s = raw(m.run(None, {"features": x})[0])
        dec = decisions(y, p, s, cut)
        visible = (y < 6).all(1)
        metrics[name] = {
            key: summarize(y[idx], p[idx], dec[idx])
            for key, idx in [("visible", visible), ("covered", ~visible)]
        }
        for i, (truth, pred, score, d) in enumerate(zip(y, p, s, dec)):
            results.append(
                dict(
                    model=name,
                    group=f"test-{i // 2:04d}",
                    view="AB"[i % 2],
                    left=FACES[truth[0]],
                    right=FACES[truth[1]],
                    pred_left=FACES[pred[0]],
                    pred_right=FACES[pred[1]],
                    score=float(score),
                    cutoff=cut,
                    decision=d,
                )
            )
    savecsv(root / "predictions.csv", results)
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("Validation threshold", t)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
