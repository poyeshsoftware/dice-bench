"""CPU inference. Requires Python 3.10+, NumPy, Pillow and onnxruntime."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps


def features(image):
    """Fixed 128 px panel -> contrast cells and connected pip candidates."""
    if image.size != (128, 128):
        raise ValueError("Each panel must be exactly 128 by 128")
    gray = np.array(image.convert("L"), dtype=np.float32)
    # Work in the central square. 32x32 local means are less sensitive to noise.
    q = gray.reshape(64, 2, 64, 2).mean((1, 3))[14:50, 14:50]
    high = q > 160
    low = q < 120

    def components(mask):
        seen = set()
        areas = []
        for i, j in zip(*np.where(mask)):
            if (i, j) in seen:
                continue
            todo = [(int(i), int(j))]
            size = 0
            border = False
            while todo:
                y, x = todo.pop()
                if (
                    (y, x) in seen
                    or y < 0
                    or x < 0
                    or y >= 36
                    or x >= 36
                    or not mask[y, x]
                ):
                    continue
                border |= x == 0 or x == 35 or y == 0 or y == 35
                seen.add((y, x))
                size += 1
                todo.extend([(y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)])
            if 5 <= size <= 43 and not border:
                areas.append(size)
        return areas

    bright, dark = components(high), components(low)
    pips = bright if len(bright) > len(dark) else dark
    a = q.reshape(12, 3, 12, 3).mean((1, 3)) / 255
    # Contrast polarity is inferred from the central region, not from metadata.
    if np.median(q) < 130:
        a = 1 - a
    stats = [
        len(pips),
        len(bright),
        len(dark),
        np.mean(pips) if pips else 0,
        np.std(pips) if pips else 0,
        np.mean(abs(q - 130) < 36),
        np.std(q) / 100,
    ]
    return np.concatenate(
        [a.ravel(), np.asarray(stats) / [2, 3, 3, 30, 10, 0.1, 1]]
    ).astype("float32"), len(pips)


def session():
    import onnxruntime as rt

    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 1
    return rt.InferenceSession(
        str(Path(__file__).with_name("reader.onnx")),
        opts,
        providers=["CPUExecutionProvider"],
    )


def read(pair, model, threshold):
    if pair.size != (256, 128):
        raise ValueError("Provide two square panels side by side, 256 x 128 px")
    x = np.stack([features(pair.crop((x, 0, x + 128, 128)))[0] for x in (0, 128)])
    proba = model.run(None, {"features": x})[0]
    faces = proba.argmax(1) + 1
    score = float(proba.max(1).min())
    return {
        "pair": sorted(map(int, faces))
        if score >= threshold and max(faces) < 7
        else None,
        "minimum_softmax": round(score, 5),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("png", type=Path)
    args = p.parse_args()
    threshold = json.loads(Path(__file__).with_name("metrics.json").read_text())[
        "threshold"
    ]
    with Image.open(args.png) as im:
        print(json.dumps(read(ImageOps.exif_transpose(im), session(), threshold)))
