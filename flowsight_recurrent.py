"""Bounded second search. Keep blind proposals separate from memory-guided boxes."""

import cv2
import numpy as np

import flowsight_guided as guided
import flowsight_parts as parts
from flowsight_coverage import CELLS, cells
from flowsight_multiscale import _map
from flowsight_relations import iou

VERSION = "recurrent-3"
BUDGET = 6
MAX_ZOOMS = 2


def heatmap(grid, occupancy, target):
    features = cells(grid)
    obj = np.clip(features @ occupancy[:-1] + occupancy[-1], 0, 1)
    if target is not None:
        # Use the direction learned from the predicted class only. The
        # objectness term still lets a weak or missing class signal fall back.
        affinity = features @ target
        positive = np.maximum(0, affinity - affinity.mean())
        obj = 0.35 * obj + 0.65 * positive / max(0.05, positive.max())
    return obj.reshape(CELLS, CELLS).astype(np.float32)


def window(size, center, span):
    extent = [min(n, max(8, round(v))) for v, n in zip(span, size)]
    origin = [
        max(0, min(n - w, round(c - w / 2))) for c, w, n in zip(center, extent, size)
    ]
    return origin + extent


def focus(size, heat):
    """Expand the strongest distinct peaks to get context at higher resolution."""
    if min(size) < 64 or np.ptp(heat) < 1e-5:
        return []
    peaks = heat == cv2.dilate(heat, np.ones((3, 3), np.uint8))
    frames = []
    for index in np.argsort(-heat.ravel(), kind="stable"):
        y, x = divmod(int(index), CELLS)
        if not peaks[y, x] or heat[y, x] <= heat.mean():
            continue
        center = [(x + 0.5) * size[0] / CELLS, (y + 0.5) * size[1] / CELLS]
        side = max(size) * (0.52 if not frames else 0.38)
        frame = window(size, center, [side, side])
        if all(iou(frame, r) < 0.4 for r in frames):
            frames.append(frame)
            if len(frames) == MAX_ZOOMS:
                break
    return frames


def components(heat, frame):
    """Estimate extent from connected evidence at several levels, not just the peak."""
    low, high = float(heat.mean()), float(heat.max())
    if high - low < 1e-5:
        return []
    signal = np.maximum(heat - low, 0) / (high - low)
    total = float(signal.sum())
    choices = []
    for cut in (0.14, 0.34, 0.58):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (signal >= cut).astype(np.uint8)
        )
        for j in range(1, count):
            x, y, w, h, _ = map(int, stats[j])
            raw = _map((x, y, w, h), (CELLS, CELLS), frame)
            center = [raw[0] + raw[2] / 2, raw[1] + raw[3] / 2]
            mass = float(signal[labels == j].sum())
            quality = mass / (total + w * h - mass + 1e-6)
            for scale in (1.0, 1.45, 0.75):
                a, b = raw[2:]
                # Add a little context around narrow or isolated peaks.
                span = [max(a, b * 0.34) * scale, max(b, a * 0.34) * scale]
                box = window(
                    frame[2:], [center[0] - frame[0], center[1] - frame[1]], span
                )
                box[0] += frame[0]
                box[1] += frame[1]
                choices.append((quality / (1 + abs(scale - 1)), box))
    return sorted(choices, key=lambda item: (-item[0], item[1]))


def distinct(groups, original):
    """Round robin gives each scale a slot before any scale receives its next."""
    extra = []
    streams = [iter(group) for group in groups]
    while len(extra) < BUDGET:
        start = len(extra)
        for scale, stream in enumerate(streams):
            for strength, box in stream:
                if all(iou(box, prev) < 0.65 for prev in original) and all(
                    iou(box, r["box"]) < 0.55 for r in extra
                ):
                    extra.append(
                        {"box": box, "scale": scale, "strength": round(strength, 6)}
                    )
                    break
            if len(extra) == BUDGET:
                break
        if len(extra) == start:
            break
    return extra


def search(im, spatial, occupancy, target, original, extract, controls=False):
    full = heatmap(spatial, occupancy, target)
    frames = focus(im.size, full)
    groups = [components(full, [0, 0, *im.size])]
    if frames:
        crops = [im.crop((x, y, x + w, y + h)) for x, y, w, h in frames]
        for frame, grid in zip(frames, extract(crops, 448), strict=True):
            groups.append(components(heatmap(grid, occupancy, target), frame))
    proposals = distinct(groups, original)
    trace = {"frames": frames, "proposals": proposals}
    if controls:
        # Additional global boxes, capped at the actual second-pass budget.
        trace["global"] = [
            r["box"] for r in distinct(groups[:1], original)[: len(proposals)]
        ]
    return trace


def choose(old, rows, previous, boxes):
    """Protect against a confident part displacing its enclosing object."""
    # Strong joint support on the original crop and in the full image
    # is safer than a zoom on an isolated high-contrast feature.
    if old["activation"] >= 0.20 and old["appearance"] >= 0.50:
        return None, "protected"
    eligible = []
    for row in rows:
        if row["support"] < 4 or row["appearance"] < 0.10:
            continue
        gain = guided.score(row) - guided.score(old)
        if gain < 0.10:
            continue
        box = boxes[row["index"]]
        ratio = box[2] * box[3] / (previous[2] * previous[3])
        visual = row["similarity"] - old["similarity"]
        local = row["appearance"] - old["appearance"]
        global_gain = row["activation"] - old["activation"]
        # A drastic scale change needs independent visual confirmation.
        stronger = visual >= 0.03 and local >= -0.04 and global_gain >= 0.04
        comparable = 0.5 <= ratio <= 2 and local >= 0.06 and visual >= -0.02
        if stronger or comparable:
            eligible.append(row)
    if not eligible:
        return None, "keep" if rows else "veto"
    ranked = sorted(eligible, key=guided.score, reverse=True)
    if len(ranked) > 1 and guided.score(ranked[0]) - guided.score(ranked[1]) <= 0.01:
        return None, "tie"
    return ranked[0]["index"], "replace"


def review(im, result, records, spatial, occupancy, extract, evaluate, controls=False):
    trace = {"version": VERSION, "changed": False, "frames": [], "proposals": []}
    if result["parts"]["reason"] == "same_image" or min(im.size) < 64:
        return trace | {
            "reason": "same_image"
            if result["parts"]["reason"] == "same_image"
            else "small_image"
        }
    hits = result["hits"]
    label = hits[0]["label"] if hits and not hits[0]["scene"] else None
    graphs = parts.fit(records)[0] if label else {}
    target = parts.unit(graphs[label][0].mean(axis=0)) if label in graphs else None
    trace.update(
        search(im, spatial, occupancy, target, result["regions"], extract, controls)
    )
    boxes = [r["box"] for r in trace["proposals"]]
    if not boxes:
        return trace | {"reason": "no_proposals"}
    prior = result["guided"]
    if target is None or "chosen" not in prior:
        return trace | {"reason": "no_object"}
    old = next((r for r in prior["candidates"] if r["index"] == prior["chosen"]), None)
    if old is None:
        return trace | {"reason": "outside"}
    candidates, grids = evaluate(boxes, label)
    rows = guided.measure(
        records, label, im.size, spatial, grids, boxes, candidates, False
    )
    pick, reason = choose(old, rows, hits[0]["box"], boxes)
    trace.update(reason=reason, chosen=pick, candidates=rows, previous=hits[0]["box"])
    if pick is not None:
        winner = candidates[pick]
        hits[0] = winner | {
            "similarity": round(winner["similarity"], 4),
            "rank_score": hits[0]["rank_score"],
        }
        trace["changed"] = True
    return trace
