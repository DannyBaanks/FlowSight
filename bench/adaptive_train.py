"""Fit a label-free center map for objects covering at most 2% of the image."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

import flowsight_memory as visual
from flowsight_coverage import CELLS, CHANNELS, cells


def examples(folders):
    seen = set()
    for folder in folders:
        raw = (folder / "raw.jsonl").read_bytes()
        if (
            hashlib.sha256(raw).hexdigest()
            != json.loads((folder / "report.json").read_bytes())["raw"]
        ):
            raise ValueError("changed panel")
        for row in map(json.loads, raw.splitlines()):
            photo = row["photo"]
            ids = {photo["id"], row["sha256"], row["decoded"]}
            if seen.intersection(ids):
                raise ValueError("duplicate training image")
            seen.update(ids)
            yield photo, folder / f"{photo['id']}.webp"


def targets(photo):
    w, h = photo["size"]
    y, x = np.mgrid[:CELLS, :CELLS] + 0.5
    scores = np.zeros_like(x)
    for left, top, width, height in photo["boxes"]:
        if min(width, height) < 8 or width * height > 0.02 * w * h:
            continue
        dx = (x - (left + width / 2) * CELLS / w) / max(0.65, 0.35 * width * CELLS / w)
        dy = (y - (top + height / 2) * CELLS / h) / max(0.65, 0.35 * height * CELLS / h)
        scores = np.maximum(scores, np.exp(-0.5 * (dx**2 + dy**2)))
    return scores.ravel()


def fit(records):
    # Fixed-size normal equations. Each photo contributes a dense 14 x 14 target.
    normal = np.zeros((CHANNELS + 1, CHANNELS + 1))
    rhs = np.zeros(CHANNELS + 1)
    positive = 0
    for photo, grid in records:
        y = targets(photo)
        if not y.any():
            continue
        positive += 1
        x = np.column_stack((cells(grid), np.ones(len(y))))
        normal += x.T @ x
        rhs += x.T @ y
    if not positive:
        raise ValueError("no small objects")
    print("training images with small boxes", positive)
    return np.linalg.solve(normal + np.eye(CHANNELS + 1) * 0.75, rhs)


def records(folders):
    pairs = list(examples(folders))
    for i in range(0, len(pairs), 10):
        batch = pairs[i : i + 10]
        images = [Image.open(path).convert("RGBA") for _, path in batch]
        for (photo, _), im, grid in zip(
            batch, images, visual.features(images, 448), strict=True
        ):
            if list(im.size) != photo["size"]:
                raise ValueError("wrong preview size")
            yield photo, grid.astype("f2").astype("f4")


def save(weights, path):
    with path.open("x") as stream:
        json.dump(weights.round(9).tolist(), stream, allow_nan=False)
        stream.write("\n")
    print(hashlib.sha256(path.read_bytes()).hexdigest())


def zoom_records(pairs):
    from flowsight_recurrent import window

    rng = np.random.default_rng(1220)
    for photo, path in pairs:
        w, h = photo["size"]
        side = (w * h) ** 0.5 * 0.32
        frames = []
        boxes = [
            b for b in photo["boxes"] if min(b[2:]) >= 8 and b[2] * b[3] <= 0.02 * w * h
        ]
        if not boxes:
            continue
        for b in sorted(boxes, key=lambda b: -b[2] * b[3])[:2]:
            x, y, width, height = b
            for delta in rng.uniform(-0.39, 0.39, (5, 2)):
                center = np.array([x + width / 2, y + height / 2]) + delta * side
                frames.append(window([w, h], center, [side] * 2))
        frames.append(window([w, h], rng.random(2) * [w, h], [side] * 2))
        im = Image.open(path).convert("RGBA")
        patches = [im.crop((x, y, x + j, y + k)) for x, y, j, k in frames]
        for frame, grid in zip(frames, visual.features(patches, 224), strict=True):
            yield frame, grid, boxes


def fit_zoom(pairs):
    normal = np.zeros((CHANNELS + 1, CHANNELS + 1))
    rhs = np.zeros(CHANNELS + 1)
    n = 0
    for (x, y, w, h), grid, boxes in zoom_records(pairs):
        iy, ix = np.mgrid[:7, :7] + 0.5
        targets = np.zeros_like(ix)
        for u, v, a, b in boxes:
            dx = (x + ix * w / 7 - u - a / 2) / max(w * 0.07, a * 0.37)
            dy = (y + iy * h / 7 - v - b / 2) / max(h * 0.07, b * 0.37)
            targets = np.maximum(targets, np.exp(-0.5 * (dx**2 + dy**2)))
        g = grid.reshape(CHANNELS, -1).T
        matrix = np.column_stack(
            (
                g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6),
                np.ones(len(g)),
            )
        )
        normal += matrix.T @ matrix
        rhs += matrix.T @ targets.ravel()
        n += 1
    if not n:
        raise ValueError("no zoom training data")
    print("zoom crops", n, flush=True)
    return np.linalg.solve(normal + np.eye(CHANNELS + 1) * 0.75, rhs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(
        np.stack([fit(records(args.folders)), fit_zoom(examples(args.folders))]),
        args.out,
    )
