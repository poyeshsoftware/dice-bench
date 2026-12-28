"""Deterministic paired scenes with normalized YOLO annotations and a blind test split."""

import argparse
import csv
import hashlib
from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageFilter

N = 128
Y, X = np.mgrid[:N, :N] + 0.5
# Colors are per split. All items are invented, with no fonts or external textures.
STYLES = {
    "train": [(45, 75, 68), (107, 63, 38), (39, 46, 75), (81, 66, 79)],
    "valid": [(82, 55, 47), (32, 77, 98)],
    "test": [(116, 94, 58), (61, 87, 56), (92, 55, 99)],
}
COUNTS = {"train": 540, "valid": 144, "test": 216}
FACES = ("1", "2", "3", "4", "5", "6", "obscured")
PAIRS = [
    [(0, 0)],
    [(-1, -1), (1, 1)],
    [(-1, -1), (0, 0), (1, 1)],
    [(-1, -1), (1, 1), (-1, 1), (1, -1)],
    [(-1, -1), (1, 1), (-1, 1), (1, -1), (0, 0)],
    [(a, b) for a in (-1, 1) for b in (-1, 0, 1)],
]


def render(split, seed, value, *, background=None, conceal=None, support=None):
    """Render one die. Optional controls leave the v1 random stream untouched."""
    rng = np.random.default_rng(seed)
    tough = split == "test"
    angle = rng.uniform(-44 if tough else -29, 44 if tough else 29)
    theta = math.radians(angle + 90 * int(rng.integers(4)))
    c, s = math.cos(theta), math.sin(theta)
    cx, cy = rng.uniform(59, 69, 2)
    h = rng.uniform(28 if tough else 31, 39)
    u, v = (X - cx) * c + (Y - cy) * s, (Y - cy) * c - (X - cx) * s
    dist = np.hypot(np.maximum(abs(u) - h + 6, 0), np.maximum(abs(v) - h + 6, 0))
    die = dist <= 6
    base = np.asarray(
        STYLES[split][seed % len(STYLES[split])] if background is None else background
    )
    if support is not None:
        support[:] = die
    noise = rng.normal(0, 7 if tough else 4, (N, N))
    surface = noise + np.sin(0.36 * X + 0.09 * Y) * 3 + 0.04 * Y
    rgb = base[None, None, :] + surface[:, :, None]
    rgb[np.roll(die, (4, 3), axis=(0, 1))] *= 0.55
    dark = bool(rng.integers(2))
    face = np.array([43, 55, 79] if dark else [243, 231, 211]) + rng.uniform(-13, 10, 3)
    pip = np.array([241, 238, 216] if dark else [54, 32, 31])
    rgb[die] = face + ((0.12 * Y - 0.21 * X + noise * 0.42)[die])[:, None]
    rgb[(dist > 4) & die] *= 0.82
    radius = h * rng.uniform(0.122, 0.176)
    for a, b in PAIRS[value - 1]:
        mask = (u - a * h * 0.545) ** 2 + (v - b * h * 0.545) ** 2 <= radius**2
        rgb[mask] = pip + noise[mask, None] * 0.7
    glare = bool(rng.random() < (0.48 if tough else 0.21))
    if glare:
        amount = rng.uniform(0.26, 0.64 if tough else 0.46)
        strip = np.exp(
            -(((X + Y * 0.42 - rng.uniform(62, 118)) / rng.uniform(4, 11)) ** 2)
        )
        rgb += (255 - rgb) * (amount * strip[:, :, None])
    # Mask one entire side and center. Underlying value never appears in label files.
    hidden = seed % 11 == 0 if conceal is None else bool(conceal)
    if hidden:
        mask = (u < 0.32 * h) & (u > -1.26 * h) & (abs(v) < 1.17 * h)
        rgb[mask] = np.array([151, 103, 63]) + noise[mask, None]
    img = Image.fromarray(np.uint8(rgb.clip(0, 255))).filter(
        ImageFilter.GaussianBlur(
            radius=float(rng.uniform(0.25, 1.8 if tough else 1.15))
        )
    )
    yy, xx = np.where(die)
    return (
        img,
        (int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)),
        ("obscured" if hidden else str(value)),
        int(glare),
        round(angle, 2),
    )


def build(dest):
    dest.mkdir(exist_ok=True, parents=True)
    hashes = set()
    with (dest / "scenes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "split",
                "scene",
                "side",
                "class",
                "left",
                "top",
                "right",
                "bottom",
                "glare",
                "angle_mod90",
            ]
        )
        for k, (split, n) in enumerate(COUNTS.items()):
            for folder in ("images", "labels"):
                (dest / split / folder).mkdir(exist_ok=True, parents=True)
            for i in range(n):
                name = f"{split}_{i:04d}"
                canvas = Image.new("RGB", (N * 2, N))
                labels = []
                for j, number in enumerate([i % 6 + 1, (i // 6) % 6 + 1]):
                    image, (x, y, r, b), face, g, a = render(
                        split, (k + 1) * 100000 + 2 * i + j, number
                    )
                    h = hashlib.sha256(image.tobytes()).digest()
                    assert h not in hashes
                    hashes.add(h)
                    canvas.paste(image, (N * j, 0))
                    x += N * j
                    r += N * j
                    writer.writerow([split, name, j, face, x, y, r, b, g, a])
                    labels.append(
                        f"{FACES.index(face)} {(x + r) / (4 * N):.8f} {(y + b) / (2 * N):.8f} {(r - x) / (2 * N):.8f} {(b - y) / N:.8f}"
                    )
                canvas.save(dest / split / "images" / (name + ".png"))
                (dest / split / "labels" / (name + ".txt")).write_text(
                    "\n".join(labels) + "\n"
                )
    (dest / "data.yaml").write_text(
        "train: train/images\nval: valid/images\ntest: test/images\nnc: 7\nnames: "
        + str(list(FACES))
        + "\n"
    )
    print(len(hashes), "distinct crops")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    build(p.parse_args().out)
