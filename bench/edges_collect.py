"""Collect single-side move descriptors on historical panels for edges-1.

Starts from the recorded Recurrent-3 object box when its label matches the
panel target. Reference boxes are used only for the training target (IoU).
Writes one JSON line per photo: id, label, box, size, moves, x, iou.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from recurrent_eval import download
from selection_eval import pixels

import flowsight_edges as edges
import flowsight_memory as visual
from flowsight_relations import iou


def memory_rows():
    with visual.database() as db:
        rows = db.execute(
            """SELECT * FROM lessons WHERE withdrawn IS NULL AND encoder=?
            ORDER BY id LIMIT ?""",
            (visual.VERSION, visual.LIMIT),
        ).fetchall()
    vectors = np.frombuffer(b"".join(r["vector"] for r in rows), "<f4").reshape(
        len(rows), 1280
    )
    return rows, vectors


def positives(rows, label):
    return [j for j, r in enumerate(rows) if r["label"] == label and not r["scene"] and r["positive"]]


def class_scores(scores, rows, label):
    pos = [j for j, r in enumerate(rows) if r["label"] == label and not r["scene"] and r["positive"]]
    neg = [j for j, r in enumerate(rows) if r["label"] == label and not r["scene"] and not r["positive"]]
    if not pos:
        return None
    sim = scores[:, pos].max(axis=1)
    against = scores[:, neg].max(axis=1) if neg else np.zeros(len(scores))
    return sim, against


def start(entry, key):
    hits = entry[key]["hits"]
    hit = hits[0] if hits else None
    p = entry["photo"]
    if not hit or hit["scene"] or hit["label"] != p["label"]:
        return None
    return hit["box"]


def refine_inputs(im, box, rows, vectors, label):
    moves = edges.variants(box, im.size)
    if not moves:
        return None
    boxes = [box] + [m[2] for m in moves]
    scores = np.clip(visual.encode(im, boxes) @ vectors.T, -1, 1)
    cs = class_scores(scores, rows, label)
    if cs is None:
        return None
    field = edges.heat(im, box, visual.features, vectors[positives(rows, label)])
    return moves, edges.describe(im, box, moves, *cs, field)


def main(args):
    rows, vectors = memory_rows()
    entries = []
    for folder, key in args.panels:
        for e in map(json.loads, (Path(folder) / "raw.jsonl").open()):
            b = start(e, key)
            if b is not None:
                entries.append((e, b))
    print("photos", len(entries), flush=True)
    done = set()
    if args.out.exists():
        done = {json.loads(l)["id"] for l in args.out.open()}
    with ThreadPoolExecutor(6) as pool, args.out.open("a") as out:
        todo = [(e, b) for e, b in entries if e["photo"]["id"] not in done]
        images = pool.map(lambda t: download((t[0]["photo"]["id"], t[0]["sha256"])), todo)
        for (e, box), raw in zip(todo, images):
            p = e["photo"]
            with pixels(raw) as path:
                _, im = visual.load(path, None)
            if list(im.size) != list(p["size"]):
                raise ValueError("size mismatch")
            got = refine_inputs(im, box, rows, vectors, p["label"])
            if got is None:
                continue
            moves, x = got
            ious = [max(iou(m[2], g) for g in p["boxes"]) for m in moves]
            out.write(
                json.dumps(
                    {
                        "id": p["id"],
                        "label": p["label"],
                        "box": box,
                        "size": p["size"],
                        "boxes": p["boxes"],
                        "iou0": max(iou(box, g) for g in p["boxes"]),
                        "moves": moves,
                        "x": np.round(x, 6).tolist(),
                        "iou": ious,
                    }
                )
                + "\n"
            )
            out.flush()
            done.add(p["id"])
            if len(done) % 20 == 0:
                print(len(done), flush=True)
    print("done", len(done), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", nargs=2, action="append", dest="panels", required=True,
                        metavar=("FOLDER", "KEY"))
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
