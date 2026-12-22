"""Refine the sides of one object box with memory similarity and image edges.

The search moves one side at a time by a fixed fraction of the box. Each moved
box is encoded with the same MobileNet path as every other region and compared
only with lessons of the label FlowSight already predicted. A learned linear
rule decides, side by side, whether a move is likely to raise IoU. Reference
boxes are never used at inference.
"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

VERSION = "edges-1"
WEIGHTS = Path(__file__).with_suffix(".json")
SHA256 = "86c832b057595b783d2e1b8c6721fbaed0da765deb1cf338319f5a397ff6a7fc"
STEPS = (-0.30, -0.15, 0.15, 0.30, 0.60)
SIDES = ("left", "top", "right", "bottom")
MIN_SIDE = 8
CONTEXT = 0.6
HEAT_SIZE = 448
FIELDS = (
    "similarity_gain",
    "against_gain",
    "margin_gain",
    "edge_new",
    "edge_gain",
    "strip_contrast",
    "strip_heat",
    "heat_contrast",
    "grow",
    "step",
    "log_area",
    "touches_border",
    "similarity",
    "bias",
)


def move(box, size, side, step):
    """Move one side by step * (width or height). Return None if degenerate."""
    x, y, w, h = box
    width, height = size
    left, top, right, bottom = x, y, x + w, y + h
    if side == "left":
        left = left - step * w
    elif side == "right":
        right = right + step * w
    elif side == "top":
        top = top - step * h
    else:
        bottom = bottom + step * h
    left, top = max(0, round(left)), max(0, round(top))
    right, bottom = min(width, round(right)), min(height, round(bottom))
    if right - left < MIN_SIDE or bottom - top < MIN_SIDE:
        return None
    new = [left, top, right - left, bottom - top]
    return None if new == list(box) else new


def variants(box, size):
    """Every single-side move in a fixed order. Duplicates and no-ops are dropped."""
    rows, seen = [], {tuple(box)}
    for side in SIDES:
        for step in STEPS:
            new = move(box, size, side, step)
            if new is not None and tuple(new) not in seen:
                seen.add(tuple(new))
                rows.append((side, step, new))
    return rows


def gradients(im, side=320):
    """Grayscale gradient magnitudes on a preview with the longer side <= side."""
    scale = min(1.0, side / max(im.size))
    small = im.convert("L").resize(
        (max(1, round(im.width * scale)), max(1, round(im.height * scale))),
        Image.BILINEAR,
    )
    g = np.asarray(small, dtype=np.float32) / 255
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = (g[:, 2:] - g[:, :-2]) / 2
    gy[1:-1, :] = (g[2:, :] - g[:-2, :]) / 2
    return scale, np.abs(gx), np.abs(gy), g


def border(grad, box, side):
    """Mean perpendicular gradient along one side of a box, in preview pixels."""
    scale, gx, gy, _ = grad
    x, y, w, h = (v * scale for v in box)
    H, W = gx.shape
    x0, y0 = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
    x1, y1 = int(np.clip(x + w, 0, W - 1)), int(np.clip(y + h, 0, H - 1))
    if side in ("left", "right"):
        col = x0 if side == "left" else x1
        band = gx[y0 : y1 + 1, max(0, col - 1) : col + 2]
    else:
        row = y0 if side == "top" else y1
        band = gy[max(0, row - 1) : row + 2, x0 : x1 + 1]
    return float(band.max(axis=1 if side in ("left", "right") else 0).mean()) if band.size else 0.0


def contrast(grad, box, side, width=4):
    """Mean intensity difference between the strip just inside and outside a side."""
    scale, _, _, g = grad
    H, W = g.shape
    x, y, w, h = (v * scale for v in box)
    x0, y0 = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
    x1, y1 = int(np.clip(x + w, 1, W)), int(np.clip(y + h, 1, H))

    def mean(a):
        return float(a.mean()) if a.size else 0.0

    if side == "left":
        inner, outer = g[y0:y1, x0 : x0 + width], g[y0:y1, max(0, x0 - width) : x0]
    elif side == "right":
        inner, outer = g[y0:y1, max(0, x1 - width) : x1], g[y0:y1, x1 : x1 + width]
    elif side == "top":
        inner, outer = g[y0 : y0 + width, x0:x1], g[max(0, y0 - width) : y0, x0:x1]
    else:
        inner, outer = g[max(0, y1 - width) : y1, x0:x1], g[y1 : y1 + width, x0:x1]
    if not outer.size:
        return 0.0
    return abs(mean(inner) - mean(outer))


def context_box(box, size):
    x, y, w, h = box
    width, height = size
    left, top = max(0, round(x - CONTEXT * w)), max(0, round(y - CONTEXT * h))
    right = min(width, round(x + w + CONTEXT * w))
    bottom = min(height, round(y + h + CONTEXT * h))
    return [left, top, right - left, bottom - top]


def heat(im, box, extract, prototypes):
    """Class similarity per feature cell over a context crop around the box."""
    cb = context_box(box, im.size)
    x, y, w, h = cb
    maps = extract([im.crop((x, y, x + w, y + h))], HEAT_SIZE)[0]
    v = maps.reshape(maps.shape[0], -1).T
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
    side = maps.shape[1]
    values = np.clip(v @ np.asarray(prototypes, dtype=np.float32).T, -1, 1)
    return cb, values.max(axis=1).reshape(side, maps.shape[2])


def region_heat(field, region):
    """Area-weighted mean cell value over region [x0, y0, x1, y1] in image pixels."""
    (cx, cy, cw, ch), grid = field
    rows, cols = grid.shape
    xs = cx + cw * np.arange(cols + 1) / cols
    ys = cy + ch * np.arange(rows + 1) / rows
    x0, y0, x1, y1 = region
    ox = np.clip(np.minimum(x1, xs[1:]) - np.maximum(x0, xs[:-1]), 0, None)
    oy = np.clip(np.minimum(y1, ys[1:]) - np.maximum(y0, ys[:-1]), 0, None)
    weight = np.outer(oy, ox)
    total = weight.sum()
    return float((weight * grid).sum() / total) if total > 0 else 0.0


def strip(box, new, side):
    """Region gained or lost by moving one side."""
    x, y, w, h = box
    a, b, c, d = new
    if side == "left":
        return [min(x, a), y, max(x, a), y + h]
    if side == "right":
        return [min(x + w, a + c), y, max(x + w, a + c), y + h]
    if side == "top":
        return [x, min(y, b), x + w, max(y, b)]
    return [x, min(y + h, b + d), x + w, max(y + h, b + d)]


def describe(im, box, moves, similarity, against, field):
    """One row per move. similarity/against: arrays with the original box first."""
    grad = gradients(im)
    x, y, w, h = box
    inside = region_heat(field, [x, y, x + w, y + h])
    width, height = im.size
    base_margin = similarity[0] - against[0]
    rows = []
    for k, (side, step, new) in enumerate(moves, start=1):
        old_edge = border(grad, box, side)
        new_edge = border(grad, new, side)
        x, y, w, h = new
        touches = (
            (side == "left" and x == 0)
            or (side == "top" and y == 0)
            or (side == "right" and x + w == width)
            or (side == "bottom" and y + h == height)
        )
        rows.append(
            [
                similarity[k] - similarity[0],
                against[k] - against[0],
                (similarity[k] - against[k]) - base_margin,
                new_edge,
                new_edge - old_edge,
                contrast(grad, new, side),
                region_heat(field, strip(box, new, side)),
                region_heat(field, strip(box, new, side)) - inside,
                float(step > 0),
                abs(step),
                float(np.log(w * h / (width * height))),
                float(touches),
                similarity[0],
                1.0,
            ]
        )
    x = np.asarray(rows, dtype=float).reshape(len(rows), len(FIELDS))
    if not np.isfinite(x).all():
        raise ValueError("invalid edge descriptors")
    return x


@lru_cache(maxsize=1)
def model():
    raw = WEIGHTS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("edges checksum mismatch")
    data = json.loads(raw)
    if tuple(data["features"]) != FIELDS:
        raise ValueError("edges features mismatch")
    w = np.asarray(data["weight"], dtype=float)
    mean = np.asarray(data["mean"], dtype=float)
    scale = np.asarray(data["scale"], dtype=float)
    for a in (w, mean, scale):
        a.flags.writeable = False
    return mean, scale, w, float(data["threshold"])


def refine(im, box, label, rows, memory, encode, extract):
    """Return (new_box, trace). rows/memory: lessons and their unit vectors."""
    pos = [j for j, r in enumerate(rows) if r["label"] == label and not r["scene"] and r["positive"]]
    neg = [j for j, r in enumerate(rows) if r["label"] == label and not r["scene"] and not r["positive"]]
    trace = {"version": VERSION, "changed": False, "verification": "PENDING"}
    if not pos:
        return list(box), trace | {"reason": "unsupported_label"}
    moves = variants(box, im.size)
    if not moves:
        return list(box), trace | {"reason": "no_move"}
    sims = np.clip(encode(im, [box] + [m[2] for m in moves]) @ memory.T, -1, 1)
    similarity = sims[:, pos].max(axis=1)
    against = sims[:, neg].max(axis=1) if neg else np.zeros(len(sims))
    field = heat(im, box, extract, memory[pos])
    x = describe(im, box, moves, similarity, against, field)
    params = model()
    logits = scores(x, params)
    new, applied = combine(box, im.size, moves, logits, params[3])
    return new, trace | {
        "changed": new != list(box),
        "reason": "moved" if new != list(box) else "keep",
        "previous": list(box),
        "box": new,
        "moves": applied,
        "best_logit": {
            side: round(float(max(s for (sd, _, _), s in zip(moves, logits) if sd == side)), 4)
            for side in SIDES
            if any(sd == side for sd, _, _ in moves)
        },
    }


def expand(x):
    """Separate weights for growing and shrinking: the same cue flips its meaning."""
    grow = x[:, FIELDS.index("grow")][:, None]
    return np.column_stack((x * grow, x * (1 - grow)))


def scores(x, params=None):
    mean, scale, w, _ = params or model()
    return ((expand(x) - mean) / scale) @ w


def combine(box, size, moves, logits, threshold, single=False):
    """Apply at most one accepted move per side: the highest logit above threshold.

    With single=True only the best accepted move in the whole box is applied.
    """
    best = {}
    for (side, step, _), s in zip(moves, logits, strict=True):
        if s > threshold and (side not in best or s > best[side][1]):
            best[side] = (step, s)
    if single and best:
        top = max(best, key=lambda k: best[k][1])
        best = {top: best[top]}
    x, y, w, h = box
    left, top, right, bottom = x, y, x + w, y + h
    width, height = size
    for side, (step, _) in best.items():
        if side == "left":
            left = max(0, round(x - step * w))
        elif side == "right":
            right = min(width, round(x + w + step * w))
        elif side == "top":
            top = max(0, round(y - step * h))
        else:
            bottom = min(height, round(y + h + step * h))
    if right - left < MIN_SIDE or bottom - top < MIN_SIDE:
        return list(box), {}
    return [left, top, right - left, bottom - top], {
        s: v[0] for s, v in sorted(best.items())
    }
