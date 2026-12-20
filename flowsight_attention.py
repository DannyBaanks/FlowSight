"""Learn a class-independent window ranking from confirmed object boxes.

Each lesson contributes one small regularized least-squares system. The sum
can be rebuilt exactly when a lesson is withdrawn, without saving pixels.
"""

from __future__ import annotations

import json
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from flowsight_relations import iou

VERSION = "spatial-ridge-1"
SIDE = 56
MIN_IMAGES = 8
REGULARIZATION = 0.035


@lru_cache(maxsize=1)
def lattice():
    boxes = []
    for w in (8, 12, 18, 26, 36, 48, 56):
        for h in (8, 12, 18, 26, 36, 48, 56):
            if max(w / h, h / w) > 3.5:
                continue

            def starts(extent):
                return (
                    np.linspace(
                        0,
                        SIDE - extent,
                        1 + int(np.ceil((SIDE - extent) / max(2, extent // 4))),
                    )
                    .round()
                    .astype(int)
                )

            xs, ys = starts(w), starts(h)
            boxes.extend((x, y, x + w, y + h) for y in ys for x in xs)
    return np.array(boxes, dtype=np.int32)


def region_mean(signal):
    table = cv2.integral(signal.astype(np.float32), sdepth=cv2.CV_64F)

    def mean(x, y, r, b):
        area = np.maximum((r - x) * (b - y), 1)
        if signal.ndim == 3:
            area = area[:, None]
        return (table[b, r] - table[y, r] - table[b, x] + table[y, x]) / area

    return mean


def describe(im, energy):
    """Measurements exclude identities, labels, filenames and lesson coordinates."""
    rgba = im.resize((SIDE, SIDE), Image.Resampling.BOX)
    rgb = (
        np.asarray(
            Image.alpha_composite(
                Image.new("RGBA", rgba.size, "#808080"), rgba
            ).convert("RGB"),
            np.float32,
        )
        / 255
    )
    color = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab) / 100
    dx = cv2.Sobel(color, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(color, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(np.sum(dx**2 + dy**2, axis=-1))
    edge = np.clip(grad / (grad.mean() + 0.05), 0, 4)
    heat = cv2.resize(energy, (SIDE, SIDE))
    heat = np.clip((heat - heat.mean()) / (heat.std() + 1e-5), -2, 3)
    contrast = np.linalg.norm(color - color.mean(axis=(0, 1)), axis=2)
    x, y, r, b = lattice().T
    w, h = r - x, b - y
    area = w * h / SIDE**2
    mx, my = np.abs(x + r - SIDE) / SIDE, np.abs(y + b - SIDE) / SIDE
    sx, sy = np.maximum(1, w // 5), np.maximum(1, h // 5)
    left, top = np.maximum(x - sx, 0), np.maximum(y - sy, 0)
    right, bottom = np.minimum(r + sx, SIDE), np.minimum(b + sy, SIDE)
    a = (right - left) * (bottom - top)

    def ring(mean, inner):
        return (mean(left, top, right, bottom) * a - inner * w * h) / np.maximum(
            a - w * h, 1
        )

    cols = [
        np.ones_like(area),
        mx,
        my,
        mx**2 + my**2,
        w / SIDE,
        h / SIDE,
        area,
        area**2,
        np.abs(np.log(w / h)),
        np.log(area),
        ((x == 0) * 1 + (r == SIDE) + (y == 0) + (b == SIDE)) / 4,
    ]
    for signal in (heat, np.maximum(heat, 0), edge, contrast):
        mean = region_mean(signal)
        inside = mean(x, y, r, b)
        outside = ring(mean, inside)
        core = mean(x + sx, y + sy, r - sx, b - sy)
        cols.extend(
            [
                inside,
                core,
                inside - outside,
                inside * area,
                inside * np.sqrt(area),
                (inside - outside) * np.sqrt(area),
            ]
        )
    avg = region_mean(color)
    inner = avg(x, y, r, b)
    outer = (
        avg(left, top, right, bottom) * a[:, None] - inner * (w * h)[:, None]
    ) / np.maximum(a - w * h, 1)[:, None]
    cols.append(np.linalg.norm(inner - outer, axis=1))
    # Boundary evidence against a parallel strip just beyond the box.
    for grad_dir, vertical in ((dx, True), (dy, False)):
        avg = region_mean(np.linalg.norm(grad_dir, axis=2))
        values = []
        for p in (x, r) if vertical else (y, b):
            lo, hi = np.maximum(0, p - 1), np.minimum(SIDE, p + 1)
            values.append(avg(lo, y, hi, b) if vertical else avg(x, lo, r, hi))
        cols.extend([np.minimum(*values), np.maximum(*values)])
    return np.column_stack(cols)


def targets(size, box):
    x, y, w, h = box
    u, v, r, b = lattice().T / SIDE
    l, t = x / size[0], y / size[1]
    a, c = (x + w) / size[0], (y + h) / size[1]
    inter = np.maximum(0, np.minimum(r, a) - np.maximum(u, l)) * np.maximum(
        0, np.minimum(b, c) - np.maximum(v, t)
    )
    return inter / ((r - u) * (b - v) + (a - l) * (c - t) - inter)


def contribution(matrix, overlaps):
    # Balance the numerous empty windows against tight and partly clipped ones.
    target = overlaps**2
    weight = np.ones(len(target)) / len(target)
    for threshold in (0.25, 0.5):
        group = overlaps >= threshold
        if group.any():
            weight += group / group.sum()
    weight /= weight.sum()
    augmented = np.column_stack((matrix, target))
    return (augmented.T * weight) @ augmented


def solve(total):
    # Standardize using weighted second moments. Leave the intercept unpenalized.
    gram, xy = total[:-1, :-1], total[:-1, -1]
    variance = gram.diagonal() - gram[0] ** 2 / gram[0, 0]
    penalty = REGULARIZATION * np.maximum(variance, 1e-6)
    penalty[0] = 0
    return np.linalg.solve(gram + np.diag(penalty), xy)


def rank(size, matrix, weights, limit=10):
    if weights.shape != (matrix.shape[1],) or not np.isfinite(weights).all():
        raise ValueError("invalid attention model")
    scores = np.einsum("ij,j->i", matrix, weights)
    grid = lattice()
    boxes = []
    for j in np.argsort(-scores, kind="stable"):
        x, y, r, b = np.rint(grid[j] * np.tile(size, 2) / SIDE).astype(int).tolist()
        candidate = [x, y, r - x, b - y]
        if (
            min(candidate[2:]) < 8
            or candidate[2] * candidate[3] > 0.95 * size[0] * size[1]
        ):
            continue
        if all(iou(candidate, prev) < 0.45 for prev in boxes):
            boxes.append(candidate)
        if len(boxes) == limit:
            break
    return boxes


def init(db):
    db.execute("""CREATE TABLE IF NOT EXISTS attention_examples(
        lesson INTEGER PRIMARY KEY,version TEXT NOT NULL,system BLOB NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS attention_fit(
        version TEXT PRIMARY KEY,images INTEGER NOT NULL,weights TEXT NOT NULL)""")


def refit(db):
    rows = db.execute(
        """SELECT l.sha,a.system FROM attention_examples a JOIN lessons l ON a.lesson=l.id
        WHERE a.version=? AND l.withdrawn IS NULL AND l.positive=1 AND l.scene=0 ORDER BY l.sha,l.id""",
        (VERSION,),
    )
    total = None
    images = set()
    for sha, raw in rows:
        images.add(sha)
        flat = np.frombuffer(raw, "<f8")
        n = int(np.sqrt(len(flat)))
        item = flat.reshape(n, n)
        total = item.copy() if total is None else total + item
    weights = solve(total).tolist() if len(images) >= MIN_IMAGES else []
    db.execute(
        "INSERT OR REPLACE INTO attention_fit VALUES(?,?,?)",
        (VERSION, len(images), json.dumps(weights, allow_nan=False)),
    )


def store(db, lesson, system):
    db.execute(
        "INSERT OR REPLACE INTO attention_examples VALUES(?,?,?)",
        (lesson, VERSION, system.astype("<f8").tobytes()),
    )
    refit(db)


def withdraw(db, lesson):
    # Erase the per-lesson sufficient statistics, keeping the audit record.
    if db.execute(
        "UPDATE attention_examples SET system=X'' WHERE lesson=?", (lesson,)
    ).rowcount:
        refit(db)


def fitted(db):
    if (
        db is None
        or not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='attention_fit'"
        ).fetchone()
    ):
        return None
    row = db.execute(
        "SELECT images,weights FROM attention_fit WHERE version=?", (VERSION,)
    ).fetchone()
    if row is None or row[0] < MIN_IMAGES:
        return None
    return row[0], np.asarray(json.loads(row[1]), np.float64)
