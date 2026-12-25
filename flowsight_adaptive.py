"""Blind two-resolution search for small objects, with a fixed proposal budget."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from flowsight_attention import region_mean
from flowsight_coverage import CELLS, CHANNELS, cells
from flowsight_multiscale import (
    MAX_CROPS,
    ZOOM,
    _contours,
    _crop,
    _distinct,
    _map,
    _rgb,
    _seeds,
    _zoom,
)
from flowsight_recurrent import window
from flowsight_relations import iou

VERSION = "adaptive-2"
WEIGHTS = Path(__file__).with_suffix(".json")
SHA256 = "3b6abcec07319626a591ecd49029cb71e360e853dfbbe5a2a4c012d10961ee3e"


def focus(size, spatial, direction):
    """Use local maxima to allocate the zoom budget to distinct neighborhoods."""
    heat = (cells(spatial) @ direction[:-1] + direction[-1]).reshape(CELLS, CELLS)
    if min(size) < 64 or np.ptp(heat) < 1e-6:
        return []
    side = (size[0] * size[1]) ** 0.5
    n = CELLS * 8
    heat = cv2.resize(heat.astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    peaks = (heat == cv2.dilate(heat, np.ones((13, 13), np.uint8))) & (
        heat > max(0.035, float(heat.mean()))
    )
    frame_list = []
    for k in sorted(np.flatnonzero(peaks), key=lambda k: -heat.flat[k]):
        y, x = divmod(int(k), n)
        center = [(x + 0.5) * size[0] / n, (y + 0.5) * size[1] / n]
        frame = window(size, center, [side * 0.32] * 2)
        if all(iou(frame, prev[0]) < 0.55 for prev in frame_list):
            frame_list.append((frame, float(heat[y, x])))
            if len(frame_list) == MAX_CROPS:
                break
    return frame_list


def zoom_heat(grid, direction):
    if grid.shape != (CHANNELS, 7, 7) or not np.isfinite(grid).all():
        raise ValueError("invalid zoom grid")
    g = grid.reshape(CHANNELS, -1).T
    unit = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
    return (unit @ direction[:-1] + direction[-1]).reshape(7, 7).astype(np.float32)


def candidates(im, frame, heat, peak):
    x, y, w, h = frame
    patch = im.crop((x, y, x + w, y + h))
    n = 56
    resized = cv2.resize(heat, (n, n), interpolation=cv2.INTER_CUBIC)
    high = float(resized.max())
    if high < 0.08:
        return []
    choices = {}
    for box, quality in _contours(_rgb(patch, (ZOOM, ZOOM))):
        left, top, a, b = _map(box, (ZOOM, ZOOM), [0, 0, n, n])
        if min(a, b) >= 4:
            choices[left, top, a, b] = min(quality, 2)
    peaks = (resized == cv2.dilate(resized, np.ones((9, 9), np.uint8))) & (
        resized >= high * 0.55
    )
    for k in sorted(np.flatnonzero(peaks), key=lambda k: -resized.flat[k])[:3]:
        v, u = divmod(int(k), n)
        for a, b in [
            (10, 10),
            (14, 14),
            (20, 20),
            (25, 25),
            (12, 22),
            (22, 12),
            (16, 30),
            (30, 16),
        ]:
            choices.setdefault(tuple(window((n, n), (u, v), (a, b))), 0.0)
    signal = np.maximum(resized - 0.06, 0)
    mean = region_mean(signal)
    left, top, a, b = np.array(list(choices)).T
    inside = mean(left, top, left + a, top + b)
    mass = inside * a * b
    score = mass / (a * b * max(0.2, high) * 0.55 + signal.sum() - mass * 0.6 + 1e-6)
    rating = (
        score
        * (0.4 + high)
        * (0.15 + peak)
        * (1 + 0.35 * np.array(list(choices.values())))
    )
    output = []
    for k in np.argsort(-rating, kind="stable"):
        box = _map((int(left[k]), int(top[k]), int(a[k]), int(b[k])), (n, n), frame)
        if (
            min(box[2:]) >= 8
            and 0.001 <= box[2] * box[3] / (im.width * im.height) <= 0.026
        ):
            output.append((float(rating[k]), box))
            if len(output) == 12:
                break
    return output


@lru_cache(maxsize=1)
def model():
    raw = WEIGHTS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("adaptive weights checksum mismatch")
    values = np.asarray(json.loads(raw), dtype=np.float64)
    if values.shape != (2, CHANNELS + 1) or not np.isfinite(values).all():
        raise ValueError("invalid adaptive weights")
    values.setflags(write=False)
    return values


def refine(im, regions, spatial, occupancy, extract):
    """Search without a label. Only the final three large slots may be replaced."""
    result = regions.copy()
    trace = {"version": VERSION, "slots": [], "frames": [], "crops": 0}
    if len(regions) != 10 or min(im.size) < 64:
        return result, trace | {"reason": "ineligible"}
    prior = cells(spatial) @ occupancy[:-1] + occupancy[-1]
    if np.maximum(prior, 0).mean() > 0.24 or np.ptp(prior) < 1e-6:
        return result, trace | {"reason": "skip"}
    slots = [
        i
        for i in (9, 8, 7)
        if regions[i][2] * regions[i][3] >= 0.02 * im.width * im.height
    ]
    if not slots:
        return result, trace | {"reason": "protected"}
    broad, local = model()
    # Share the six-crop budget. Reserve contour evidence before allocating
    # the remaining crops to local maxima of the learned center map.
    seeds = _seeds(im, prior.reshape(CELLS, CELLS))[:3]
    proposed = focus(im.size, spatial, broad)
    frames = proposed[: MAX_CROPS - len(seeds)]
    if not frames and not seeds:
        return result, trace | {"reason": "no_peak"}
    for _, seed in seeds:
        trace["frames"].append(
            {"box": _crop(im.size, seed), "source": "contour_or_occupancy"}
        )
    contours = (
        _distinct(_zoom(im, seeds, occupancy, extract), MAX_CROPS) if seeds else []
    )
    proposals = []
    if frames:
        crops = [im.crop((x, y, x + w, y + h)) for (x, y, w, h), _ in frames]
        for (frame, peak), grid in zip(frames, extract(crops, ZOOM), strict=True):
            heat = zoom_heat(grid, local)
            trace["frames"].append(
                {
                    "box": frame,
                    "source": "learned",
                    "peak": round(peak, 6),
                    "local": round(float(heat.max()), 6),
                }
            )
            proposals.extend(candidates(im, frame, heat, peak))
    trace["crops"] = len(trace["frames"])
    trace["sources"] = []

    def insert(box, source):
        if not slots or any(iou(box, old) >= 0.40 for old in result):
            return
        index = slots.pop(0)
        result[index] = box
        trace["slots"].append(index + 1)
        trace["sources"].append(source)

    for score, box in contours:
        if score < 0.72 or len(trace["slots"]) >= 2:
            break
        insert(box, "contour_or_occupancy")
    for score, box in sorted(proposals, key=lambda r: (-r[0], r[1])):
        if not slots or score <= 0:
            break
        insert(box, "learned")
    return result, trace | {"reason": "refined" if trace["slots"] else "no_match"}
