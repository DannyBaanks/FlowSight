"""Choose a box for an already recognized label. No labels enter blind proposals."""

from __future__ import annotations

import json
import math

import numpy as np

from flowsight_relations import iou

VERSION = "context-2"
MIN_GAIN = 0.05
MIN_VISUAL_GAIN = 0.01


def activation_overlap(boxes, size, spatial, direction):
    """Soft IoU with class evidence on the original MobileNet feature grid."""
    width, height = size
    heat = np.maximum(0, np.einsum("i,ijk->jk", direction, spatial))
    heat = np.maximum(0, heat - heat.mean()) ** 2
    heat /= max(1e-6, float(heat.max()))

    def span(start, length, extent, count):
        cells = np.arange(count)
        return np.clip((start + length) * count / extent - cells, 0, 1) - np.clip(
            start * count / extent - cells, 0, 1
        )

    values = []
    for x, y, w, h in boxes:
        mask = np.outer(
            span(y, h, height, heat.shape[0]), span(x, w, width, heat.shape[1])
        )
        intersection = (mask * heat).sum()
        values.append(intersection / max(1e-6, mask.sum() + heat.sum() - intersection))
    return np.array(values)


def choose(candidates, size, spatial, rows, memory, scores, positives):
    """Only candidates passing the original similarity and negative gates may vote."""
    indices = list(candidates)
    boxes = [candidates[i]["box"] for i in indices]
    old = max(range(len(indices)), key=lambda k: candidates[indices[k]]["rank_score"])
    full = [0, 0, *size]
    positive = scores[np.ix_(indices, positives)]
    order = np.argsort(-positive, axis=1, kind="stable")
    nearest = np.take_along_axis(positive, order[:, :4], axis=1)
    visual = 0.4 * nearest[:, 0] + 0.6 * nearest.mean(axis=1)
    # Compare proportions without using coordinates or absolute size of past boxes.
    shapes = [json.loads(rows[j]["box"]) for j in positives]
    aspect = np.array([math.log(w / h) for _, _, w, h in shapes])
    ratios = np.array([math.log(w / h) for _, _, w, h in boxes])
    geometry = np.exp(-np.abs(ratios[:, None] - aspect[order[:, :5]])).mean(axis=1)

    # Nearby, overlapping windows with support for this label reinforce each other.
    # The entire frame is neither a neighbour nor an object-sized proposal.
    votes = np.exp((nearest[:, 0] - nearest[:, 0].max()) / 0.04)
    neighbours = np.array(
        [
            sum(
                iou(b, other) * votes[j]
                for j, other in enumerate(boxes)
                if i != j and other != full
            )
            / len(boxes)
            for i, b in enumerate(boxes)
        ]
    )
    # Penalize a candidate that also covers a region more convincingly
    # explained by a different object. Never count landscapes or negatives.
    background = [i for i, r in enumerate(rows) if r["positive"]]
    target = rows[positives[0]]["label"]
    other_classes = [
        i for i in background if not rows[i]["scene"] and rows[i]["label"] != target
    ]
    competing = np.zeros(len(boxes))
    if other_classes:
        rival = scores[np.ix_(indices, other_classes)].max(axis=1)
        strength = np.clip((rival - np.maximum(nearest[:, 0], 0.48)) / 0.10, 0, 1)
        for i, b in enumerate(boxes):
            competing[i] = max(
                (
                    iou(b, other) * strength[j]
                    for j, other in enumerate(boxes)
                    if i != j and other != full
                ),
                default=0.0,
            )

    direction = memory[positives].mean(axis=0) - memory[background].mean(axis=0)
    activation = activation_overlap(boxes, size, spatial, direction)
    # A close counterexample below the hard veto still reduces confidence.
    penalty = np.array(
        [
            max(0.0, 0.15 - (c["similarity"] - c["against"]))
            if c["against_id"] is not None
            else 0.0
            for c in candidates.values()
        ]
    )
    total = (
        visual
        + 0.025 * geometry
        + 0.04 * neighbours
        + 0.25 * activation
        - 0.02 * competing
        - 0.05 * np.array([b == full for b in boxes])
        - penalty
    )
    if not np.isfinite(total).all():
        raise ValueError("invalid region scores")
    best = int(total.argmax())
    # Spatial activation often peaks on just one discriminative body part.
    # Require independent support from visual neighbours or a counterexample.
    contrast = visual - penalty
    supported = contrast[best] - contrast[old] > MIN_VISUAL_GAIN
    chosen = best if supported and total[best] - total[old] > MIN_GAIN else old

    def evidence(k):
        return {
            "box": boxes[k],
            **{
                name: round(float(values[k]), 5)
                for name, values in (
                    ("visual", visual),
                    ("geometry", geometry),
                    ("neighbours", neighbours),
                    ("activation", activation),
                    ("competition", competing),
                    ("negative_penalty", penalty),
                    ("score", total),
                )
            },
        }

    return indices[chosen], {
        "version": VERSION,
        "changed": chosen != old,
        "margin": MIN_GAIN,
        "visual_margin": MIN_VISUAL_GAIN,
        "previous": evidence(old),
        "challenger": evidence(best),
    }


def policy(db):
    if (
        db is not None
        and db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='selection_policy'"
        ).fetchone()
        and db.execute(
            "SELECT 1 FROM selection_policy WHERE version=?", (VERSION,)
        ).fetchone()
    ):
        return "context"
    return "legacy"


def invalidate(db):
    """A policy only covers the snapshot on which it passed the control."""
    if policy(db) == "context":
        db.execute("DELETE FROM selection_policy WHERE version=?", (VERSION,))
