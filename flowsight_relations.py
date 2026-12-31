"""Photo contours and spatial relations. FSR1 describes hypotheses, never object IDs."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import sys

import cv2
import numpy as np
from PIL import Image

import flowsight_pixels as px

LEVELS = (36, 50, 65, 100, 150)
MAX_SIDE = 480
MAX_REGIONS = 16


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    intersection = max(0, min(x+w, u+s)-max(x, u))*max(0, min(y+h, v+t)-max(y, v))
    return intersection/(w*h+s*t-intersection)


@dataclass
class Region:
    box: tuple[int, int, int, int]
    outline: list[tuple[int, int]]
    support: int
    fill: int
    mirror: int
    colors: tuple[str, str, str]
    axis: str

    @property
    def center(self):
        x, y, w, h = self.box
        return x+w/2, y+h/2


def _interiors(variation, edges, tolerance):
    # A weak spot in a boundary can join an entire shape to the background.
    # Recover it from smooth neighboring pixels only if much of its perimeter
    # also lies near an independently measured edge.
    kernel = np.ones((5, 5), np.uint8)
    flat = (variation <= tolerance).astype(np.uint8)
    core = cv2.morphologyEx(flat, cv2.MORPH_OPEN, kernel)
    grown = cv2.dilate(core, kernel)
    near = cv2.dilate(edges, kernel)
    islands = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    for contour in islands:
        x, y = contour[:, 0].T
        if np.count_nonzero(near[y, x]) >= .45*len(contour):
            yield contour


def _contours(smooth, low, variation, tolerance):
    # Hysteresis follows weak edges connected to strong ones, across RGB channels.
    edges = cv2.Canny(smooth, low, 2*low, L2gradient=True)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    outer = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(closed, outer, -1, 255, cv2.FILLED)
    # Suppress narrow connections before enumerating connected silhouettes.
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    islands = list(cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
    if variation is not None:
        islands.extend(_interiors(variation, edges, tolerance))
    for contour in sorted(islands, key=cv2.contourArea, reverse=True)[:64]:
        box = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if area >= max(24, edges.size*.001) and box[2]*box[3] < edges.size*.85:
            yield box, area, contour


def _nested(smooth, low):
    # _contours keeps outer silhouettes only, so a wall hides its own windows.
    # List what lies inside another contour if it nearly fills its box.
    edges = cv2.Canny(smooth, low, 2*low, L2gradient=True)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    found, tree = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    inside = [c for c, links in zip(found, tree[0]) if links[3] >= 0] if found else []
    for contour in sorted(inside, key=cv2.contourArea, reverse=True)[:64]:
        box = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if area >= max(24, edges.size*.001) and area >= .6*box[2]*box[3]:
            yield box, area, contour


def _repeated(layers):
    # Keep boxes that at least two edge thresholds agree on.
    for layer in layers:
        for box, area, contour in layer:
            support = sum(any(iou(box, other) >= .6 for other, _, _ in other_layer)
                          for other_layer in layers)
            if support >= min(2, len(layers)):
                # Give repeatability priority, then prefer large, compact silhouettes.
                score = area*area/(box[2]*box[3])
                yield support, score, box, contour


def _measure(rgb, original, candidate):
    support, _, (x, y, w, h), contour = candidate
    H, W = rgb.shape[:2]
    ow, oh = original
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED, offset=(-x, -y))
    selected = mask.astype(bool)
    flipped = selected[:, ::-1]
    mirror = (selected & flipped).sum()/(selected | flipped).sum()
    local = rgb[y:y+h, x:x+w]
    bands = []
    for part in np.array_split(np.arange(h), 3):
        colors = local[part][selected[part]]
        bands.append(np.median(colors, axis=0).astype(np.uint8).tobytes().hex())
    # Use the principal axis of the filled contour, independent of the bounding box.
    yy, xx = np.nonzero(selected)
    vals, axes = np.linalg.eigh(np.cov([xx, yy]))
    angle = math.degrees(math.atan2(axes[1, 1], axes[0, 1])) % 180
    if vals[1] < 1.6*vals[0]:
        axis = "compact"
    elif 65 <= angle <= 115:
        axis = "vertical"
    elif angle <= 25 or angle >= 155:
        axis = "horizontal"
    else:
        axis = "diagonal"
    poly = cv2.approxPolyDP(contour, max(.7, .008*cv2.arcLength(contour, True)), True)
    outline = [((2*int(a)+1)*ow//(2*W), (2*int(b)+1)*oh//(2*H)) for a, b in poly[:, 0]]
    left, top = x*ow//W, y*oh//H
    box = left, top, (x+w)*ow//W-left, (y+h)*oh//H-top
    return Region(box, outline, support, round(100*selected.mean()), round(100*mirror),
                  tuple(bands), axis)


def regions(im, limit=6, *, levels=LEVELS, interiors=True, denoise=True, nested=False):
    """One vote per edge threshold. Overlapping boxes compete for a single slot.

    nested=True also lists regions inside other regions. They only take the slots
    left free, so the first items are the same as without it.
    """
    if not 1 <= limit <= MAX_REGIONS:
        raise ValueError("expected 1..16 regions")
    w, h = px._size(*im.size)
    scale = min(1, MAX_SIDE/max(w, h))
    size = max(1, round(w*scale)), max(1, round(h*scale))
    if min(size) < 5:
        return []
    preview = im.preview() if isinstance(im, px.Raster16) else im
    rgba = preview.convert("RGBA").resize(size, Image.Resampling.BOX)
    rgb = np.asarray(Image.alpha_composite(Image.new("RGBA", size, "#808080"), rgba).convert("RGB"))
    # Smooth compression artifacts without averaging across strong edges.
    # Measurements of local color still use the unfiltered preview.
    signal = cv2.bilateralFilter(rgb, 7, 25, 3) if denoise else rgb
    smooth = cv2.GaussianBlur(signal, (5, 5), .9)
    # Maximum per-channel range among the eight neighbors and the center.
    variation = None
    if interiors:
        variation = cv2.morphologyEx(smooth, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(axis=2)
    layers = [list(_contours(smooth, t, variation, 4+t//18 if denoise else t//25))
              for t in levels]
    passes = [layers]
    if nested:
        passes.append([list(_nested(smooth, t)) for t in levels])
    result = []
    for candidates in passes:
        for item in sorted(_repeated(candidates), key=lambda c: (-c[0], -c[1], c[2])):
            if len(result) == limit:
                break
            if all(iou(item[2], previous[2]) < .4 for previous in result):
                result.append(item)
    return [_measure(rgb, im.size, item) for item in result]


def link(a, b):
    """Direction uses centers. Gap is the lower bound from bounding rectangles."""
    x, y = a.center
    u, v = b.center
    dx, dy = u-x, v-y
    w, h = a.box[2:]
    s, t = b.box[2:]
    gap = math.hypot(max(0, abs(dx)-(w+s)/2), max(0, abs(dy)-(h+t)/2))
    horizontal = "right" if dx > 0 else "left" if dx < 0 else "same-x"
    vertical = "below" if dy > 0 else "above" if dy < 0 else "same-y"
    return f"{horizontal},{vertical} box-gap={gap:.1f}px height-ratio={t/h:.2f}"


def describe(size, items, budget=2048):
    if not 512 <= budget <= px.MAX_TEXT:
        raise ValueError("relations budget must be 512..16384 characters")
    header = (f"FSR1 {size[0]} {size[1]} APPROX contour candidates, not object IDs\n"
              "x,y,w,h px top-left | axis | votes/5 | fill%,mirrorLR% | RGB top/mid/base")
    if not items:
        return header + "\nNo stable contours at this scale."
    lines = [header]
    for i, obj in enumerate(items):
        box = ",".join(map(str, obj.box))
        line = (f"R{i+1} {box} | {obj.axis} | {obj.support}/5 | {obj.fill},{obj.mirror}"
                f" | {'/'.join(obj.colors)}")
        block = [line]
        if i:
            j = min(range(i), key=lambda j: math.dist(items[j].center, obj.center))
            block.append(f"R{i+1} vs R{j+1} centers: {link(items[j], obj)}")
        # Never split a region from its relation or reference a missing region.
        if len("\n".join(lines+block)) + len("\nMore omitted.") > budget:
            lines.append("More omitted.")
            break
        lines.extend(block)
    return "\n".join(lines)


def relations(im, budget=2048, limit=6):
    return describe(im.size, regions(im, limit, nested=True), budget)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args(argv)
    try:
        print(relations(px.read_image(args.source), args.budget, args.limit))
        return 0
    except px.ERRORS as exc:
        print(f"DENY {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
