"""Blind, bounded zoom for small objects using a frozen Coverage-1 snapshot."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from flowsight_coverage import CELLS, cells
from flowsight_relations import iou

VERSION = "multiscale-1"
MAX_CROPS = 6
ZOOM = 224


def _rgb(im, size):
    scaled = im.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(
        Image.alpha_composite(Image.new("RGBA", size, "#808080"), scaled).convert("RGB")
    )


def _map(box, source, target):
    """Map endpoints, including a crop origin, so the far edge cannot drift."""
    x, y, w, h = box
    left, top, width, height = target
    sx, sy = width / source[0], height / source[1]
    a, b = round(x * sx), round(y * sy)
    return [left + a, top + b, round((x + w) * sx) - a, round((y + h) * sy) - b]


def _contours(rgb):
    """Closed edge groups over several thresholds, including nested silhouettes."""
    h, w = rgb.shape[:2]
    smooth = cv2.GaussianBlur(rgb, (5, 5), 0.9)
    kernel = np.ones((3, 3), np.uint8)
    for threshold in (45, 100, 180):
        edges = cv2.Canny(smooth, threshold, threshold * 2, L2gradient=True)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:128]:
            x, y, a, b = cv2.boundingRect(contour)
            if min(a, b) < 5 or max(a, b) > 3.5 * min(a, b):
                continue
            fill = cv2.contourArea(contour) / (a * b)
            if fill < 0.32:
                continue
            # Surround contrast discounts fine edges inside textured backgrounds.
            pad = max(2, min(a, b) // 3)
            outer = smooth[
                max(0, y - pad) : min(h, y + b + pad),
                max(0, x - pad) : min(w, x + a + pad),
            ]
            inner = smooth[y : y + b, x : x + a]
            delta = np.linalg.norm(np.subtract(cv2.mean(inner), cv2.mean(outer)))
            yield [x, y, a, b], fill + min(delta / 80, 1.5)


def _distinct(proposals, limit):
    kept = []
    for score, box in sorted(proposals, key=lambda item: (-item[0], item[1])):
        if all(iou(box, other) < 0.4 for _, other in kept):
            kept.append((score, box))
            if len(kept) == limit:
                break
    return kept


def _seeds(im, heat):
    w, h = im.size
    seeds = []
    for side in (320, 560):
        scale = min(1, side / max(w, h))
        size = round(w * scale), round(h * scale)
        if min(size) < 16:
            continue
        for raw, strength in _contours(_rgb(im, size)):
            box = _map(raw, size, [0, 0, w, h])
            x, y, a, b = box
            if min(a, b) < 8 or not 0.001 <= a * b / (w * h) <= 0.016:
                continue
            support = heat[int((y + b / 2) * CELLS / h), int((x + a / 2) * CELLS / w)]
            seeds.append((strength + 1.6 * support, box))
        if scale == 1:
            break
    # A weak outline should still get a close look at local activation peaks.
    peaks = heat - cv2.GaussianBlur(heat, (0, 0), 2)
    y, x = np.nonzero(
        (peaks == cv2.dilate(peaks, np.ones((3, 3), np.uint8))) & (peaks > 0.1)
    )
    for i, j in zip(y, x):
        box = _map((int(j), int(i), 1, 1), (CELLS, CELLS), [0, 0, w, h])
        if min(box[2:]) >= 8:
            seeds.append((0.8 + 2 * peaks[i, j] + heat[i, j], box))
    return _distinct(seeds, MAX_CROPS)


def _crop(size, box):
    x, y, w, h = box
    side = 4 * max(w, h)
    a, b = min(size[0], side), min(size[1], side)
    left = max(0, min(size[0] - a, x + (w - a) // 2))
    top = max(0, min(size[1] - b, y + (h - b) // 2))
    return [left, top, a, b]


def _zoom(im, seeds, direction, extract):
    frames = [_crop(im.size, box) for _, box in seeds]
    patches = [im.crop((x, y, x + w, y + h)) for x, y, w, h in frames]
    maps = extract(patches, ZOOM)
    for (strength, seed), frame, patch, grid in zip(seeds, frames, patches, maps):
        # Read the same class-independent occupancy model at the finer scale.
        unit = grid / np.maximum(np.linalg.norm(grid, axis=0), 1e-6)
        occupancy = np.einsum("chw,c->hw", unit, direction[:-1]) + direction[-1]
        heat = cv2.resize(occupancy, (ZOOM, ZOOM))
        candidates = [(seed, 1.0)]
        for box, quality in _contours(_rgb(patch, (ZOOM, ZOOM))):
            mapped = _map(box, (ZOOM, ZOOM), frame)
            if iou(seed, mapped) >= 0.25:
                candidates.append((mapped, quality))
        for box, quality in candidates:
            x, y, w, h = box
            if min(w, h) < 8 or not 0.001 <= w * h / (im.width * im.height) <= 0.02:
                continue
            a, b, c, d = _map(
                (x - frame[0], y - frame[1], w, h), frame[2:], [0, 0, ZOOM, ZOOM]
            )
            if min(c, d) < 1:
                continue
            center = heat[b : b + d, a : a + c].mean()
            score = (
                center + 0.5 * (center - heat.mean()) + 0.18 * strength + 0.12 * quality
            )
            yield float(score), box


def refine(im, regions, spatial, direction, extract):
    """Only the last three proposals may change. No query or lesson data enters."""
    trace = {"version": VERSION, "crops": 0, "slots": []}
    result = regions.copy()
    if len(regions) != 10 or min(im.size) < 64:
        return result, trace
    heat = (cells(spatial) @ direction[:-1] + direction[-1]).reshape(CELLS, CELLS)
    if np.maximum(heat, 0).mean() > 0.24 or np.ptp(heat) < 1e-6:
        return result, trace
    seeds = _seeds(im, heat)
    if not seeds:
        return result, trace
    trace["crops"] = len(seeds)
    slots = [
        i
        for i in (9, 8, 7)
        if regions[i][2] * regions[i][3] >= 0.02 * im.width * im.height
    ]
    for score, box in _distinct(_zoom(im, seeds, direction, extract), MAX_CROPS):
        if not slots or score < 0.72:
            break
        if any(iou(box, old) >= 0.45 for old in regions):
            continue
        i = slots.pop(0)
        result[i] = box
        trace["slots"].append(i + 1)
    return result, trace
