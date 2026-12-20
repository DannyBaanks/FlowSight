"""Compare single-threshold and repeatable contours on independent paired shapes."""
from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import random

from train_focus import Image, fg, np, raster
import flowsight_relations as rel

SEEDS = range(2300, 2380)
HOLDOUT = range(4000, 4100)
CONFIRM = range(5000, 5100)
POLICIES = {"single50": dict(levels=(50,), interiors=False, denoise=False),
            "edges": dict(interiors=False, denoise=False),
            "combined": dict(denoise=False), "filtered": {}}


def scene(seed):
    rng = random.Random(seed)
    field = fg.make_blank_flow_image(36, 26)
    a, b = rng.uniform(0, 6), rng.uniform(.18, .91)
    fg.write_vector_field(field, lambda x, y: .67*math.sin(a+b*x+y*.22),
                          lambda x, y: .75*math.cos(b*y-x*.11))
    fg.write_scalar_field(field, lambda x, y: 128+78*math.cos(a+b*(x+y)))
    background = field.resize((324, 234), Image.Resampling.BICUBIC).convert("RGBA")
    im = background
    boxes = []
    for i in (0, 1):
        if seed % 2:
            x, y = rng.randint(55, 105)+i*160, rng.randint(50, 184)
        else:
            x, y = rng.randint(50, 274), rng.randint(43, 74)+i*116
        rx, ry = sorted([rng.randint(9, 17), rng.randint(26, 40)])
        if rng.random() > .5:
            rx, ry = ry, rx
        n = rng.choice([4, 24])
        lines = ["CANVAS 324 234", "COLOR #00000000", f"FILL #{rng.randrange(1<<24):06x}"]
        for j in range(n):
            theta = (j+.5)*math.tau/n
            lines.append(f"{'LINE' if j else 'MOVE'} {round(x+rx*math.cos(theta))} {round(y+ry*math.sin(theta))}")
        layer = raster("\n".join(lines+["CLOSE"]))
        left, top, right, bottom = layer.getchannel("A").getbbox()
        boxes.append((left, top, right-left, bottom-top))
        im = Image.alpha_composite(im, layer)
    return im, boxes, background


def score(predictions, truth):
    if len(predictions) != 2:
        return False, False
    ordered = max((predictions, predictions[::-1]),
                  key=lambda items: min(rel.iou(o.box, b) for o, b in zip(items, truth)))
    found = all(rel.iou(o.box, b) >= .5 for o, b in zip(ordered, truth))
    axes = all(o.axis == ("vertical" if h > w else "horizontal")
               for o, (_, _, w, h) in zip(ordered, truth))
    centers = [(x+w/2, y+h/2) for x, y, w, h in truth]
    # Equal centers are rare. Require both displacement signs, including ties.
    direction = np.array_equal(np.sign(np.subtract(*centers)),
                               np.sign(np.subtract(*(o.center for o in ordered))))
    return found, found and axes and direction


def jpeg(image):
    data = io.BytesIO()
    image.convert("RGB").save(data, format="JPEG", quality=75)
    data.seek(0)
    with Image.open(data) as decoded:
        return decoded.convert("RGBA")


def evaluate(seeds, compress=False):
    results = []
    for seed in seeds:
        im, boxes, background = scene(seed)
        if compress:
            im, background = jpeg(im), jpeg(background)
        # Same per-channel histogram and pixel colors, destroyed neighborhood structure.
        array = np.array(im)
        np.random.default_rng(seed).shuffle(array.reshape(-1, 4))
        shuffled = Image.fromarray(array)
        for name, policy in POLICIES.items():
            guesses = rel.regions(im, 2, **policy)
            found, correct = score(guesses, boxes)
            row = dict(seed=seed, method=name, found=found, correct=correct,
                       background=bool(rel.regions(background, 2, **policy)),
                       shuffled=bool(rel.regions(shuffled, 2, **policy)),
                       truth=boxes, predictions=[(g.box, g.axis, g.support) for g in guesses])
            results.append(row)
    for method in POLICIES:
        rows = [r for r in results if r["method"] == method]
        print(method, "scenes", len(rows), *(f"{key}={sum(r[key] for r in rows)}"
              for key in ("found", "correct", "background", "shuffled")))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--calibrate", action="store_true")
    split.add_argument("--confirm", action="store_true")
    parser.add_argument("--jpeg", action="store_true")
    args = parser.parse_args()
    seeds = SEEDS if args.calibrate else CONFIRM if args.confirm else HOLDOUT
    results = evaluate(seeds, args.jpeg)
    if args.out:
        rel.px._write(args.out, json.dumps(results, separators=(",", ":")).encode())
