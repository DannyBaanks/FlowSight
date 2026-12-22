"""Evaluate 100 previously unused COCO train2017 images, with no memory writes.

The optional PyArrow dependency is needed only to stream the pinned Parquet shard.
Each whole-photo comparison precedes the separate known-box occlusion experiment.
"""

import argparse
import asyncio
import hashlib
import json
import os
import sqlite3
import sys
import urllib.request
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from pathlib import Path

from linked_eval import check, check_parts
from selection_eval import (
    aggregate,
    client,
    digest,
    inspect,
    pixels,
    save,
    snapshot,
    transitions,
    utc,
    visual,
)
from visual_hour import DATA, read_checked

import flowsight_parts as parts

URL = "https://huggingface.co/datasets/detection-datasets/coco/resolve/cf0b22332314a937e9dc8a1957b21725430bb41d/data/train-00000-of-00040-67e35002d152155c.parquet"
SHA = "7988824fcc230c9c2e827d06d4c3e8c38a4bb568c2a88caa4a36174c35c8c9dc"
SIZE = 484730488
LABELS = {
    4: "avión",
    10: "hidrante",
    14: "ave",
    15: "gato",
    20: "elefante",
    22: "cebra",
    74: "reloj",
    77: "oso de peluche",
}


@contextmanager
def verified(path):
    if path is None:
        with os.fdopen(os.memfd_create("coco-parts", os.MFD_CLOEXEC), "wb") as f:
            with urllib.request.urlopen(URL, timeout=120) as src:
                while f.tell() < SIZE:
                    block = src.read(min(1048576, SIZE - f.tell()))
                    if not block:
                        raise ValueError("short download")
                    f.write(block)
            f.flush()
            with verified(Path(f"/proc/{os.getpid()}/fd/{f.fileno()}")) as checked:
                yield checked
        return
    with path.open("rb") as fp:
        digest = hashlib.sha256()  # hashlib.file_digest needs Python 3.11
        for block in iter(lambda: fp.read(1048576), b""):
            digest.update(block)
        if digest.hexdigest() != SHA:
            raise ValueError("incorrect source shard")
        fp.seek(0)
        yield fp


def select(rows, excluded):
    """Round robin over classes. Alternate smaller and larger objects within each."""
    groups = defaultdict(list)
    for row in rows:
        key = row["image_id"]
        w, h = row["width"], row["height"]
        if key in excluded or min(w, h) < 220:
            continue
        obj = row["objects"]
        boxes = defaultdict(list)
        for cat, b in zip(obj["category"], obj["bbox"]):
            if cat not in LABELS:
                continue
            x, y, right, bottom = b
            if not (0 <= x < right <= w + 0.01 and 0 <= y < bottom <= h + 0.01):
                raise ValueError("unexpected XYXY coordinates")
            boxes[cat].append([x, y, right - x, bottom - y])
        for cat, refs in boxes.items():
            box = max(refs, key=lambda r: r[2] * r[3])
            ratio = box[2] * box[3] / (w * h)
            if min(box[2:]) < 12 or not 0.002 <= ratio <= 0.95:
                continue
            groups[cat, ratio <= 0.02].append(
                {
                    "id": key,
                    "label": LABELS[cat],
                    "boxes": refs,
                    "box": box,
                    "size": [w, h],
                }
            )
    for values in groups.values():
        values.sort(key=lambda r: r["id"], reverse=True)
    selected = {}
    for turn in range(100):
        count = len(selected)
        for cat in LABELS:
            for small in (turn % 2 == 0, turn % 2 != 0):
                pool = groups[cat, small]
                while pool and pool[-1]["id"] in selected:
                    pool.pop()
                if pool:
                    row = pool.pop()
                    selected[row["id"]] = row
                    break
            if len(selected) == 100:
                return selected
        if len(selected) == count:
            break
    raise ValueError("not enough distinct photos")


def images(shard, plan):
    for batch in shard.iter_batches(
        batch_size=10, columns=["image_id", "image"], use_threads=False
    ):
        for row in batch.to_pylist():
            key = row["image_id"]
            if key in plan:
                yield plan[key], row["image"]["bytes"]


def occlusion(model, im, box):
    x, y, w, h = box
    patch = im.crop((round(x), round(y), round(x + w), round(y + h)))
    covered = patch.copy()
    covered.paste((128, 128, 128, 255), (0, 0, round(patch.width / 3), patch.height))
    results = {}
    for key, grid in zip(("intact", "covered"), visual.features([patch, covered], 224)):
        ranks = parts.match(model, parts.decode(parts.encode(grid)))
        results[key] = {
            "graph": ranks[0]["label"] if ranks else None,
            "appearance": max(
                ranks, key=lambda item: item["appearance"], default={}
            ).get("label"),
        }
    return results


async def run(memory, out, source, exclude=None):
    import pyarrow.parquet as pq

    os.umask(0o077)
    base, known = snapshot(memory)
    with closing(
        sqlite3.connect(
            (memory / "memory.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        rows = list(
            db.execute(
                "SELECT * FROM lessons WHERE withdrawn IS NULL AND encoder=? ORDER BY id",
                (visual.VERSION,),
            )
        )
        model = parts.fit(parts.read(db, rows))
        known.update(
            json.loads(
                db.execute(
                    "SELECT receipt FROM coverage_fit WHERE version=?",
                    (visual.coverage.VERSION,),
                ).fetchone()[0]
            )["decoded"]
        )
    val = read_checked(
        DATA / "annotations.json",
        "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f",
    )
    excluded = {r["id"] for r in val["images"]}
    del val
    previous = None
    if exclude is not None:
        raw = exclude.read_bytes()
        previous = digest(raw)
        prior = [json.loads(line) for line in raw.splitlines()]
        if not prior:
            raise ValueError("empty prior results")
        excluded.update(r["photo"]["id"] for r in prior)
        known.update(r["decoded"] for r in prior)
    if out.exists():
        raise FileExistsError(out)
    with verified(source) as fp:
        shard = pq.ParquetFile(fp)
        plan = select(
            shard.read(
                columns=["image_id", "width", "height", "objects"], use_threads=False
            ).to_pylist(),
            excluded,
        )
        out.mkdir(parents=True, mode=0o700)
        with (out / "plan.json").open("x") as f:
            save(f, plan)
        modes = ("context", "linked", "parts")
        results = {k: [] for k in modes}
        crops = Counter()
        seen = set()
        report = {
            "started": utc(),
            "command": sys.argv,
            "source": URL,
            "sha256": SHA,
            "memory": base,
            "version": parts.POLICY,
            "excluded_sha256": previous,
        }
        async with client(memory) as a, client(memory) as b, client(memory) as c:
            with (out / "fresh.jsonl").open("x") as log:
                for row, data in images(shard, plan):
                    with pixels(data) as path:
                        sha, im = visual.load(path, None)
                        if (
                            sha in known
                            or row["id"] in seen
                            or list(im.size) != row["size"]
                        ):
                            raise ValueError(
                                "duplicate, training photo or size mismatch"
                            )
                        known.add(sha)
                        seen.add(row["id"])
                        answers = await asyncio.gather(
                            *(
                                call(
                                    "recall",
                                    image_path=path,
                                    locator="multiscale",
                                    selector=k,
                                )
                                for call, k in zip((a, b, c), modes)
                            )
                        )
                    check(answers[0], answers[1])
                    check_parts(answers[1], answers[2])
                    crop = occlusion(model, im, row["box"])
                    for condition, choices in crop.items():
                        for mode, name in choices.items():
                            crops[condition + "_" + mode] += int(name == row["label"])
                    for mode, result in zip(modes, answers):
                        results[mode].append(inspect(row, result))
                    save(
                        log,
                        {
                            "photo": row,
                            "sha256": digest(data),
                            "decoded": sha,
                            "crop": crop,
                            **dict(zip(modes, answers)),
                        },
                    )
                    if len(seen) % 10 == 0:
                        print(utc(), len(seen), flush=True)
        if seen != set(plan) or snapshot(memory)[0] != base:
            raise ValueError("incomplete panel or changed memory")
        report.update(
            totals={k: aggregate(v) for k, v in results.items()},
            crop=dict(crops),
            changes=transitions(results["linked"], results["parts"]),
            finished=utc(),
            raw=digest((out / "fresh.jsonl").read_bytes()),
        )
        with (out / "report.json").open("x") as f:
            save(f, report)
        for k in modes:
            print(k, report["totals"][k]["total"])
        print(report["crop"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--source", type=Path, help="optional local copy of the pinned Parquet shard"
    )
    parser.add_argument(
        "--exclude",
        type=Path,
        help="previous fresh.jsonl to exclude by ID and decoded hash",
    )
    args = parser.parse_args()
    asyncio.run(run(args.memory, args.out, args.source, args.exclude))
