"""Rank admissible Recurrent-3 boxes by learned within-photo preferences."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from flowsight_box_encoder import FIELDS, select

VERSION = "pairwise-1"
WEIGHTS = Path(__file__).with_suffix(".json")
SHA256 = "b53679d581920440db5bfa3f98d27786361c43f31db4e0fb9da84a3b3cc4e71b"


def expand(x, label, labels):
    """Share a global score and learn a residual for each predicted class."""
    active = (np.asarray(labels) == label)[None, :, None]
    return np.column_stack((x, (x[:, None, :] * active).reshape(len(x), -1)))


@lru_cache(maxsize=1)
def model():
    raw = WEIGHTS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("pairwise checksum mismatch")
    data = json.loads(raw)
    labels = tuple(data["labels"])
    params = np.asarray([data[k] for k in ("mean", "scale", "weight")], dtype=float)
    if (
        data["version"] != VERSION
        or data["features"] != list(FIELDS)
        or params.shape != (3, len(FIELDS) * (len(labels) + 1))
        or not np.isfinite(params).all()
        or (params[1] <= 0).any()
        or not labels
        or sorted(set(labels)) != list(labels)
    ):
        raise ValueError("invalid pairwise model")
    params.setflags(write=False)
    return labels, params


def score(x, label, labels, params):
    mean, scale, weight = params
    return np.clip((expand(x, label, labels) - mean) / scale, -4, 4) @ weight


def decide(x, label, old):
    labels, params = model()
    if label not in labels:
        return None, old, {"reason": "unsupported_label"}
    scores = score(x, label, labels, params)
    pick, reason = select(scores, old, 1.0)
    best = int(scores.argmax())
    return (
        scores,
        pick,
        {
            "reason": reason,
            "incumbent": old,
            "challenger": best,
            "margin": round(float(scores[best] - scores[old]), 6),
        },
    )
