"""Embed COCO boxes for verify-1: complete objects against near misses.

Input: rows*.jsonl with id, size and boxes per class (COCO XYWH), from shards no
FlowSight panel has used. Output: one .npz with x (n, 2560, float16), y, label,
kind and photo id. Sampling is deterministic per photo.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from recurrent_eval import download
from selection_eval import pixels

import flowsight_memory as visual
import flowsight_verify as verify
from flowsight_relations import iou

MAX_POS = 3


def usable(b, size):
    return min(b[2:]) >= 12 and b[2] * b[3] / (size[0] * size[1]) >= 0.002


def inside(b, size):
    return verify.clamp(b, size)


def samples(row, rng):
    size = row["size"]
    W, H = size
    out = []
    for label, refs in sorted(row["boxes"].items()):
        good = sorted([b for b in refs if usable(b, size)], key=lambda b: -b[2] * b[3])[:MAX_POS]
        if not good:
            continue

        def best(b):
            return max(iou(b, g) for g in refs)

        for g in good:
            out.append((label, 1, "object", inside(g, size)))
            x, y, w, h = g
            for _ in range(6):
                j = [x + rng.uniform(-.08, .08) * w, y + rng.uniform(-.08, .08) * h,
                     w * rng.uniform(.9, 1.1), h * rng.uniform(.9, 1.1)]
                j = inside(j, size)
                if iou(j, g) >= 0.75 and min(j[2:]) >= 8:
                    out.append((label, 1, "jitter", j))
                    break
            tries = {
                "part": lambda: [x + rng.uniform(0, .5) * w, y + rng.uniform(0, .5) * h,
                                 w * rng.uniform(.3, .55), h * rng.uniform(.3, .55)],
                "shift": lambda: [x + rng.choice([-1, 1]) * rng.uniform(.45, .8) * w,
                                  y + rng.choice([-1, 1]) * rng.uniform(.2, .8) * h, w, h],
                "enlarged": lambda: [x - rng.uniform(.5, .9) * w, y - rng.uniform(.5, .9) * h,
                                     w * rng.uniform(2.2, 2.8), h * rng.uniform(2.2, 2.8)],
            }
            for kind, make in tries.items():
                for _ in range(8):
                    b = inside(make(), size)
                    if min(b[2:]) >= 8 and best(b) < 0.4:
                        out.append((label, 0, kind, b))
                        break
        if len(good) >= 2:
            a, c = good[0], good[1]
            u = [min(a[0], c[0]), min(a[1], c[1]), max(a[0] + a[2], c[0] + c[2]), max(a[1] + a[3], c[1] + c[3])]
            b = inside([u[0], u[1], u[2] - u[0], u[3] - u[1]], size)
            if best(b) < 0.4:
                out.append((label, 0, "merge", b))
        g = good[0]
        for _ in range(12):
            w, h = min(W, g[2] * rng.uniform(.7, 1.3)), min(H, g[3] * rng.uniform(.7, 1.3))
            b = inside([rng.uniform(0, W - w), rng.uniform(0, H - h), w, h], size)
            if min(b[2:]) >= 8 and best(b) < 0.1:
                out.append((label, 0, "background", b))
                break
    return out


def main(args):
    rows = [json.loads(l) for path in args.rows for l in Path(path).open()]
    if args.limit:
        rows = rows[: args.limit]
    print("photos", len(rows), flush=True)
    X, Y, L, K, I, B = [], [], [], [], [], []
    with ThreadPoolExecutor(6) as pool:
        for n, (row, raw) in enumerate(zip(rows, pool.map(lambda r: download((r["id"], None)), rows)), 1):
            rng = np.random.default_rng(row["id"])
            with pixels(raw) as path:
                _, im = visual.load(path, None)
            if list(im.size) != list(row["size"]):
                raise ValueError("size mismatch")
            s = samples(row, rng)
            if not s:
                continue
            X.append(verify.embed(im, [b for *_, b in s], visual.encode).astype(np.float16))
            for label, y, kind, b in s:
                Y.append(y); L.append(label); K.append(kind); I.append(row["id"]); B.append(b)
            if n % 50 == 0:
                print(n, len(Y), flush=True)
    np.savez_compressed(args.out, x=np.concatenate(X), y=np.array(Y, np.int8), label=np.array(L),
                        kind=np.array(K), id=np.array(I), box=np.array(B))
    print("done", len(Y), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    main(parser.parse_args())
