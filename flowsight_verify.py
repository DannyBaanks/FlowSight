"""Whole-object verifier: does a box hold one complete object of a class?

Each box is described by two MobileNet vectors, the box crop and a context crop
50 % larger on every side. A linear head per class, trained on COCO boxes
against parts, shifted, enlarged, merged and background boxes, returns a
probability. It never changes labels and it is a hypothesis, not a detection.
"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

VERSION = "verify-1"
WEIGHTS = Path(__file__).with_suffix(".json")
SHA256 = "df1b2de125801d75c954488eec92445cd53d32a1752b32cecf4edd30e361d42e"
CONTEXT = 0.5
DIM = 2560
# Switch rule chosen on the seven FlowSight development panels.
ALPHA = 0.05
MARGIN = 0.2


def clamp(box, size):
    x, y, w, h = box
    width, height = size
    left, top = max(0, int(round(x))), max(0, int(round(y)))
    right = min(width, max(left + 1, int(round(x + w))))
    bottom = min(height, max(top + 1, int(round(y + h))))
    return [left, top, right - left, bottom - top]


def context(box, size):
    x, y, w, h = box
    return clamp([x - CONTEXT * w, y - CONTEXT * h, w * (1 + 2 * CONTEXT), h * (1 + 2 * CONTEXT)], size)


def embed(im, boxes, encode):
    """(n, 2560) float32: crop vector then context vector, both unit length."""
    if not boxes:
        return np.zeros((0, DIM), np.float32)
    inner = [clamp(b, im.size) for b in boxes]
    outer = [context(b, im.size) for b in inner]
    v = encode(im, inner + outer)
    return np.column_stack((v[: len(inner)], v[len(inner) :])).astype(np.float32)


@lru_cache(maxsize=1)
def model():
    raw = WEIGHTS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("verify checksum mismatch")
    data = json.loads(raw)
    heads = {}
    for label, head in data["heads"].items():
        w = np.asarray(head["weight"], dtype=np.float32)
        if w.shape != (DIM,):
            raise ValueError("invalid verify head")
        w.flags.writeable = False
        heads[label] = (w, float(head["bias"]))
    return heads


def probability(x, label, heads=None):
    """Probabilities for rows of x, or None when the class has no head."""
    heads = model() if heads is None else heads
    if label not in heads:
        return None
    w, b = heads[label]
    z = np.asarray(x, dtype=np.float32) @ w + b
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def choose(im, label, top, pool, scores, encode):
    """Pick among the top box and the admissible pool by probability + ALPHA * rank score.

    The top box is kept unless another box wins by more than MARGIN. Returns
    (box, trace). Classes without a head keep the top box.
    """
    trace = {"version": VERSION, "changed": False, "verification": "PENDING"}
    heads = model()
    if label not in heads:
        return list(top), trace | {"reason": "unsupported_label"}
    boxes = [list(top)] + [list(b) for b in pool]
    p = probability(embed(im, boxes, encode), label, heads)
    s = np.asarray(scores, dtype=float)
    value = p + ALPHA * np.concatenate([[s.max() if len(s) else 0.0], s])
    i = int(np.argmax(value))
    changed = i > 0 and value[i] - value[0] > MARGIN
    pick = boxes[i] if changed else boxes[0]
    return pick, trace | {
        "changed": bool(changed),
        "reason": "switched" if changed else "keep",
        "previous": boxes[0],
        "box": pick,
        "probability": round(float(p[i if changed else 0]), 4),
        "previous_probability": round(float(p[0]), 4),
        "margin": round(float(value[i] - value[0]), 6),
    }
