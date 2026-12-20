"""Experimental second pass over blind proposals, with a fixed ten-box budget."""

from __future__ import annotations

import numpy as np
import cv2

from flowsight_attention import SIDE, lattice, region_mean
from flowsight_relations import iou

VERSION = "coverage-1"
CHANNELS = 1280
CELLS = 14


def cells(spatial):
    if spatial.shape != (CHANNELS, CELLS, CELLS) or not np.isfinite(spatial).all():
        raise ValueError("invalid feature grid")
    x = spatial.reshape(CHANNELS, -1).T
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def windows(size, spatial, direction):
    """All original windows plus fine windows near peaks of the objectness map."""
    raw = (cells(spatial) @ direction[:-1] + direction[-1]).reshape(CELLS, CELLS)
    heat = cv2.resize(raw, (SIDE, SIDE))
    peaks = (heat >= cv2.dilate(heat, np.ones((5, 5), np.uint8))) & (heat > 0)
    y, x = np.nonzero(peaks)
    order = np.argsort(-heat[y, x], kind="stable")[:12]
    grids = [lattice()]
    for w, h in ((4, 4), (4, 8), (8, 4), (6, 6), (4, 12), (12, 4), (6, 10), (10, 6)):
        left = np.clip(x[order] - w // 2, 0, SIDE - w)
        top = np.clip(y[order] - h // 2, 0, SIDE - h)
        grids.append(np.column_stack((left, top, left + w, top + h)))
    grid = np.vstack(grids)
    boxes = np.rint(grid * np.tile(size, 2) / SIDE).astype(int)
    boxes[:, 2:] -= boxes[:, :2]
    x, y, r, b = grid.T
    w, h = r - x, b - y
    area = w * h
    features = [
        w / SIDE,
        h / SIDE,
        np.log(area),
        np.abs(np.log(w / h)),
        np.abs(x + r - SIDE) / SIDE,
        np.abs(y + b - SIDE) / SIDE,
    ]
    for power in (1, 2, 4):
        prob = np.clip(heat, 0, 1) ** power
        mean = region_mean(prob)
        inside = mean(x, y, r, b)
        mass = inside * area
        total = max(1e-6, prob.sum())
        sx, sy = np.maximum(w // 4, 1), np.maximum(h // 4, 1)
        core = mean(x + sx, y + sy, r - sx, b - sy)
        u, v = np.maximum(0, x - sx), np.maximum(0, y - sy)
        a, c = np.minimum(SIDE, r + sx), np.minimum(SIDE, b + sy)
        outer = (a - u) * (c - v)
        around = (mean(u, v, a, c) * outer - mass) / np.maximum(1, outer - area)
        features.extend(
            [inside, core, inside - around, mass / total, mass / (area + total - mass)]
        )
    return boxes, np.column_stack(features)


def choose(regions, boxes, scores, size, margin):
    """Keep positions 1–8. Only displace a weak tail box for a distinct alternative."""
    if len(regions) != 10:
        return regions.copy()
    if scores.shape != (len(boxes),) or not np.isfinite(scores).all():
        raise ValueError("invalid window scores")

    def strength(box):
        return float(scores[np.all(boxes == box, axis=1)].max())

    slot = min((9, 8), key=lambda i: strength(regions[i]))
    # Fine windows are scarce on this lattice. Abstain instead of sacrificing
    # a small object or moving on to displace a stronger incumbent.
    _, _, w, h = regions[slot]
    if w * h < 0.08 * size[0] * size[1]:
        return regions.copy()
    threshold = strength(regions[slot]) + margin
    for j in np.argsort(-scores, kind="stable"):
        if scores[j] <= threshold:
            break
        candidate = boxes[j].tolist()
        if (
            min(candidate[2:]) < 8
            or candidate[2] * candidate[3] > 0.95 * size[0] * size[1]
        ):
            continue
        if all(iou(candidate, prev) < 0.60 for prev in regions):
            result = regions.copy()
            result[slot] = candidate
            return result
    return regions.copy()


def fitted(db):
    """Read aggregate coefficients only. A changed lesson invalidates the fit."""
    if (
        db is None
        or not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='coverage_fit'"
        ).fetchone()
    ):
        raise ValueError("coverage requires a trained snapshot")
    row = db.execute(
        "SELECT direction,ranker FROM coverage_fit WHERE version=?", (VERSION,)
    ).fetchone()
    if row is None:
        raise ValueError("missing or stale coverage fit")
    models = []
    for blob, length in zip(row, (CHANNELS + 1, 22)):
        if not isinstance(blob, bytes) or len(blob) != 8 * length:
            raise ValueError("invalid coverage fit")
        vector = np.frombuffer(blob, dtype="<f8")
        if not np.isfinite(vector).all():
            raise ValueError("invalid coverage coefficients")
        models.append(vector)
    return tuple(models)


def invalidate(db):
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='coverage_fit'"
    ).fetchone():
        db.execute("DELETE FROM coverage_fit")


def refine(regions, size, spatial, model):
    direction, ranker = model
    boxes, features = windows(size, spatial, direction)
    scores = features @ ranker[:-1] + ranker[-1]
    return choose(regions, boxes, scores, size, margin=0.1)
