"""Reconstruct confirmed object/background maps from the pinned COCO annotations."""

import argparse
import json
import os
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from selection_eval import digest, fetch, pixels, snapshot, utc, visual
from visual_hour import DATA, LABELS, read_checked

import flowsight_parts as parts
from flowsight_relations import iou


def annotations():
    records = read_checked(
        DATA / "annotations.json",
        "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f",
    )
    categories = {c["id"]: LABELS.get(c["name"]) for c in records["categories"]}
    index = defaultdict(list)
    for item in records["annotations"]:
        label = categories[item["category_id"]]
        if label and not item["iscrowd"]:
            index[item["image_id"], label].append(item)
    return index


def occupancy(items, box):
    match = max(items, key=lambda item: iou(item["bbox"], box))
    if iou(match["bbox"], box) < 0.5:
        raise ValueError("no matching annotated instance")
    x, y, w, h = box
    bitmap = np.zeros((h, w), np.uint8)
    for polygon in match["segmentation"]:
        points = np.array(polygon).reshape(-1, 2) - [x, y]
        cv2.fillPoly(bitmap, [np.rint(points * 16).astype(np.int32)], 100, shift=4)
    mask = cv2.resize(bitmap, (parts.SIDE, parts.SIDE), interpolation=cv2.INTER_AREA)
    return parts.mask_cells(mask.ravel().tolist()), match["id"]


def train(memory, out):
    os.umask(0o077)
    visual.check_private_location(out)
    if out.exists():
        raise FileExistsError(out)
    source, _ = snapshot(memory)
    plan = Path(__file__).with_name("coverage_plan.json").read_bytes()
    with closing(
        sqlite3.connect(
            (memory / "memory.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        receipt = json.loads(
            db.execute(
                "SELECT receipt FROM coverage_fit WHERE version=?",
                (visual.coverage.VERSION,),
            ).fetchone()[0]
        )
        if receipt["plan"] != digest(plan):
            raise ValueError("training plan mismatch")
        lessons = defaultdict(list)
        for idx, sha, name, box in db.execute(
            """SELECT l.id,l.sha,l.label,l.box FROM lessons l
            JOIN linked_views v ON v.lesson=l.id WHERE l.withdrawn IS NULL AND l.scene=0
            AND l.positive=1 AND l.encoder=? AND v.version=?""",
            (visual.VERSION, visual.linked.VERSION),
        ):
            lessons[sha].append((idx, name, json.loads(box)))
    index = annotations()
    found = {}
    decoded = set()
    rows = json.loads(plan)["train"]
    with ThreadPoolExecutor(10) as pool:
        for i in range(0, len(rows), 10):
            batch = rows[i : i + 10]
            for row, data in zip(batch, pool.map(fetch, batch)):
                with pixels(data) as path:
                    sha, im = visual.load(path, None)
                if sha in decoded:
                    raise ValueError("duplicate training image")
                decoded.add(sha)
                for idx, name, box in lessons.get(sha, []):
                    mask, instance = occupancy(index[row["id"], name], box)
                    crop = visual.px._crop(im, box)[1]
                    cells = parts.encode(visual.features([crop], 224)[0])
                    found[idx] = (cells, mask)
                    print("lesson", idx, row["id"], instance, digest(cells + mask))
            print(utc(), len(decoded), len(found), flush=True)
    if (
        decoded != set(receipt["decoded"])
        or len(found) != sum(map(len, lessons.values()))
        or not found
    ):
        raise ValueError("incomplete backfill")
    original = (memory / "memory.sqlite").read_bytes()
    if digest(original) != source or snapshot(memory)[0] != source:
        raise ValueError("source changed")
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    target = out / "memory.sqlite"
    with target.open("xb") as fp:
        fp.write(original)
    with closing(sqlite3.connect(target)) as db, db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN IMMEDIATE")
        for idx, (cells, mask) in sorted(found.items()):
            parts.store(db, idx, cells, mask)
    print(utc(), parts.VERSION, len(found), snapshot(out)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("memory", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    train(args.memory, args.out)
