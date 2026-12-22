"""Learn to rank eligible boxes for an already recognized object."""

from __future__ import annotations

import numpy as np

import flowsight_coverage as coverage
from flowsight_relations import iou
from flowsight_selection import activation_overlap

VERSION = "decision-2"


def measure(candidates, size, spatial, rows, memory, scores, positives, occupancy):
    """Describe only boxes that survived the original positive and negative gates."""
    ids = list(candidates)
    boxes = [candidates[i]["box"] for i in ids]
    full = [0, 0, *size]
    sims = scores[np.ix_(ids, positives)]
    nearest = -np.sort(-sims, axis=1)
    background = [i for i, r in enumerate(rows) if r["positive"]]
    others = [i for i in background if i not in positives and not rows[i]["scene"]]
    rival = scores[np.ix_(ids, others)].max(axis=1) if others else np.zeros(len(ids))
    target = memory[positives].mean(axis=0)
    mean = memory[background].mean(axis=0)
    direction = target - mean
    support = activation_overlap(boxes, size, spatial, direction)
    top = np.argsort(-sims.max(axis=0), kind="stable")[:4]
    local = memory[np.asarray(positives)[top]].mean(axis=0) - mean
    specific = activation_overlap(boxes, size, spatial, local)
    projected = coverage.cells(spatial) @ occupancy[:-1] + occupancy[-1]
    heat = np.clip(projected, 0, 1).reshape(coverage.CELLS, coverage.CELLS)
    cells = np.arange(coverage.CELLS)

    def span(x, w, limit):
        return np.clip((x + w) * coverage.CELLS / limit - cells, 0, 1) - np.clip(
            x * coverage.CELLS / limit - cells, 0, 1
        )

    feats = []
    for box in boxes:
        x, y, w, h = box
        mask = np.outer(span(y, h, size[1]), span(x, w, size[0]))
        features = [
            w / size[0],
            h / size[1],
            w * h / (size[0] * size[1]),
            float(box == full),
            abs(np.log(w / h)),
            abs(x + w / 2 - size[0] / 2) / size[0],
            abs(y + h / 2 - size[1] / 2) / size[1],
        ]
        for signal in (heat, heat**2, heat**4):
            shared = float((signal * mask).sum())
            features.extend(
                [
                    shared / max(mask.sum(), 1e-6),
                    shared / max(signal.sum(), 1e-6),
                    shared / max(mask.sum() + signal.sum() - shared, 1e-6),
                ]
            )
        feats.append(features)
    overlap = np.array(
        [
            [iou(a, b) if a != b and a != full and b != full else 0 for a in boxes]
            for b in boxes
        ]
    )
    votes = np.exp((nearest[:, 0] - nearest[:, 0].max()) / 0.05)
    penalty = np.array(
        [
            max(0, 0.15 - (c["similarity"] - c["against"]))
            if c["against_id"] is not None
            else 0
            for c in candidates.values()
        ]
    )
    return np.column_stack(
        [
            np.array(feats),
            nearest[:, 0],
            nearest[:, :4].mean(axis=1),
            sims.mean(axis=1),
            nearest[:, 0] - rival,
            support,
            specific,
            overlap @ votes / len(ids),
            overlap.mean(axis=1),
            penalty,
        ]
    )


def fit(samples, regularization=0.25):
    """Each photo has the same total influence. Learn differences within a photo."""
    gram = 0
    rhs = 0
    count = 0
    for x, overlaps in samples:
        if len(x) < 2:
            continue
        y = 0.5 * overlaps**2 + 0.5 * (overlaps >= 0.5)
        centered = x - x.mean(axis=0)
        gram += centered.T @ centered / len(x)
        rhs += centered.T @ (y - y.mean()) / len(x)
        count += 1
    if count < 8:
        raise ValueError("insufficient distinct training photos")
    penalty = regularization * np.maximum(gram.diagonal(), 1e-6)
    return np.linalg.solve(gram + np.diag(penalty), rhs)


def fitted(db):
    if (
        db is None
        or not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='decision_fit'"
        ).fetchone()
    ):
        raise ValueError("decision requires a trained snapshot")
    row = db.execute(
        "SELECT weights FROM decision_fit WHERE version=?", (VERSION,)
    ).fetchone()
    if row is None:
        raise ValueError("missing or stale decision fit")
    if not isinstance(row[0], bytes) or len(row[0]) != 25 * 8:
        raise ValueError("invalid decision fit")
    weights = np.frombuffer(row[0], dtype="<f8")
    if not np.isfinite(weights).all():
        raise ValueError("invalid decision coefficients")
    return weights


def invalidate(db):
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='decision_fit'"
    ).fetchone():
        db.execute("DELETE FROM decision_fit")


MIN_GAIN = 0.07
MIN_SEPARATION = 0.02


def choose(candidates, context, size, features, weights):
    """Change the winner only with an unambiguous lead over eligible alternatives."""
    ids = list(candidates)
    old = ids.index(context)
    values = features @ weights
    if values.shape != (len(ids),) or not np.isfinite(values).all():
        raise ValueError("invalid final scores")
    order = np.argsort(-values, kind="stable")
    best = int(order[0])
    gain = float(values[best] - values[old])
    separation = float(values[best] - values[order[1]]) if len(order) > 1 else 0.0
    original = candidates[context]["box"]
    challenger = candidates[ids[best]]["box"]

    def touches_frame(box):
        x, y, w, h = box
        return sum((x == 0, y == 0, x + w == size[0], y + h == size[1])) >= 3

    if gain <= MIN_GAIN:
        reason = "insufficient_gain"
    elif separation <= MIN_SEPARATION:
        reason = "ambiguous"
    elif original[2] * original[3] < 0.08 * size[0] * size[1]:
        reason = "small_object"
    elif challenger == [0, 0, *size]:
        reason = "full_frame"
    elif touches_frame(original) or touches_frame(challenger):
        # The crop does not establish both object boundaries in one axis.
        reason = "frame_boundary"
    else:
        reason = "selected"
    changed = reason == "selected"
    return ids[best] if changed else context, {
        "version": VERSION,
        "changed": changed,
        "reason": reason,
        "previous": original,
        "challenger": challenger,
        "gain": round(gain, 6),
        "separation": round(separation, 6),
        "min_gain": MIN_GAIN,
        "min_separation": MIN_SEPARATION,
    }
