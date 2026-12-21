"""Paired fixed-class experiment. The recognizer only receives full image pixels."""

import argparse
import asyncio
import json
import multiprocessing
import os
import resource
import sqlite3
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from itertools import islice
from pathlib import Path

import numpy as np
from parts_reserve import DATA, SHA, images, read_checked, select, verified
from PIL import ImageOps
from selection_eval import client, digest, pixels, save, snapshot, utc, visual

import flowsight_guided as guided
from flowsight_relations import iou

MODES = ("parts", "appearance", "shuffled", "guided")
IOU = 0.5
SEED = 1220


def paired(base, result):
    if any(
        base.get(k) != result.get(k)
        for k in (
            "regions",
            "selection",
            "linked",
            "parts",
            "status",
            "multiscale",
            "coverage",
        )
    ):
        raise ValueError("first stage changed")
    trace = result["guided"]
    a, b = base["hits"], result["hits"]
    if (
        len(base["regions"]) != 10
        or [h["label"] for h in a] != [h["label"] for h in b]
        or a[1:] != b[1:]
        or trace["changed"] != (a != b)
    ):
        raise ValueError("label, rank or budget drift")
    if trace["changed"] and (
        a[0]["scene"]
        or b[0]["scene"]
        or a[0]["rank_score"] != b[0]["rank_score"]
        or a[0]["box"] != base["regions"][trace["previous"]]
        or b[0]["box"] != base["regions"][trace["chosen"]]
    ):
        raise ValueError("invalid swap")
    if "candidates" in trace:
        idx = guided.choose(trace["candidates"], trace["previous"])[0]
        if idx != trace["chosen"] or base["regions"][idx] != b[0]["box"]:
            raise ValueError("decision does not replay")


def measure(entry):
    p, base, trace = entry["photo"], entry["base"], entry["result"]["guided"]
    regions = base["regions"]
    hit = next(iter(base["hits"]), {})

    def overlap(box):
        return max(iou(box, b) for b in p["boxes"])

    name = hit.get("label") == p["label"]
    available = max(map(overlap, regions)) >= IOU
    record = {
        "id": p["id"],
        "label": p["label"],
        "name": name,
        "available": available,
        "small": small(p),
        "choices": {},
        "iou": {},
        "joint": {},
    }
    for mode in MODES:
        box = hit.get("box")
        if mode != "parts" and "candidates" in trace:
            idx = guided.choose(trace["candidates"], trace["previous"], mode)[0]
            box = regions[idx]
        value = overlap(box) if box and not hit.get("scene") else 0.0
        record["choices"][mode] = box
        record["iou"][mode] = value
        record["joint"][mode] = name and value >= IOU
        if record["joint"][mode] and not available:
            raise ValueError("joint hit outside the proposal budget")
    return record


def small(p):
    return p["box"][2] * p["box"][3] <= 0.02 * p["size"][0] * p["size"][1]


def report(rows):
    if not rows:
        raise ValueError("empty panel")
    eligible = [r for r in rows if r["name"] and r["available"]]
    totals = {
        "n": len(rows),
        "name": sum(r["name"] for r in rows),
        "available": sum(r["available"] for r in rows),
        "eligible": len(eligible),
        "small": sum(r["small"] for r in rows),
    }
    for mode in MODES:
        diff = np.array(
            [int(r["joint"][mode]) - int(r["joint"]["parts"]) for r in rows]
        )
        boot = np.random.default_rng(SEED).choice(diff, size=(10000, len(diff))).mean(1)
        totals[mode] = {
            "joint": sum(r["joint"][mode] for r in rows),
            "mean_iou": round(
                float(np.mean([r["iou"][mode] for r in rows if r["name"]])), 4
            )
            if totals["name"]
            else None,
            "swaps": sum(r["choices"][mode] != r["choices"]["parts"] for r in rows),
            "gain": [r["id"] for r, d in zip(rows, diff) if d == 1],
            "loss": [r["id"] for r, d in zip(rows, diff) if d == -1],
            "delta_pp_bootstrap95": np.round(
                np.percentile(boot, [2.5, 97.5]) * 100, 2
            ).tolist(),
        }
    return totals


def prior(root, memory):
    base, known = snapshot(memory)
    with closing(
        sqlite3.connect(
            (memory / "memory.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        known.update(
            json.loads(
                db.execute(
                    "select receipt from coverage_fit where version=?",
                    (visual.coverage.VERSION,),
                ).fetchone()[0]
            )["decoded"]
        )
    val = read_checked(
        DATA / "annotations.json",
        "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f",
    )
    exclude = {r["id"] for r in val["images"]}
    panels = {}
    for panel in ["reserve", "reserve2"]:
        folder = root / panel
        info = json.loads((folder / "report.json").read_bytes())
        raw = (folder / "fresh.jsonl").read_bytes()
        if (
            info["memory"] != base
            or info["raw"] != digest(raw)
            or info["sha256"] != SHA
        ):
            raise ValueError("source, memory or panel drift")
        rows = [json.loads(line) for line in raw.splitlines()]
        if len(rows) != 100:
            raise ValueError("incomplete prior panel")
        for e in rows:
            key = e["photo"]["id"]
            if key in exclude or e["decoded"] in known:
                raise ValueError("overlap in prior panels")
            exclude.add(key)
            known.add(e["decoded"])
        panels[panel] = {e["photo"]["id"]: e for e in rows}
    return base, known, exclude, panels


def write(path, obj):
    with path.open("x") as fp:
        save(fp, obj)


def predict(path):
    # No access to labels, reference boxes, filenames or error groups.
    begin = time.perf_counter()
    base = visual.recall(path, selector="parts", locator="multiscale")
    middle = time.perf_counter()
    result = visual.recall(
        path, selector="guided", locator="multiscale", guided_details=True
    )
    end = time.perf_counter()
    paired(base, result)
    return {
        "base": base,
        "result": result,
        "seconds": [middle - begin, end - middle],
        "worker_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def infer(raw):
    with pixels(raw) as path:
        return predict(path)


async def predict_panel(stream, pool, call):
    # Bound in-flight JPEGs and preserve the order of the source manifest.
    first = True
    while batch := list(islice(stream, 6)):
        tasks = [pool.submit(infer, data) for _, data in batch]
        for (photo, data), task in zip(batch, tasks, strict=True):
            prediction = await asyncio.wrap_future(task)
            if first:
                result = prediction["result"]
                with pixels(data) as path:
                    actual = await call(
                        "recall",
                        image_path=path,
                        selector="guided",
                        locator="multiscale",
                    )
                if (
                    actual["hits"] != result["hits"]
                    or actual["regions"] != result["regions"]
                    or actual["guided"]["reason"] != result["guided"]["reason"]
                ):
                    raise ValueError("MCP disagreement")
            yield photo, data, prediction | {"mcp": first}
            first = False


def check_pixels(im, p, seen):
    if list(im.size) != p["size"]:
        raise ValueError("size mismatch")
    x, y, w, h = p["box"]
    crop = im.crop((round(x), round(y), round(x + w), round(y + h)))
    hashes = {
        visual.px.digest(view).hex()
        for item in (im, crop)
        for view in (item, ImageOps.mirror(item))
    }
    if seen.intersection(hashes):
        raise ValueError("repeated photo, crop or reflection")
    seen.update(hashes)


async def run(args, pool):
    import pyarrow.parquet as pq

    os.umask(0o077)
    memory = args.prior / "experiment"
    os.environ["FLOWSIGHT_VISUAL_DIR"] = str(memory.resolve())
    base, known, exclude, panels = prior(args.prior, memory)
    out = args.out
    out.mkdir(mode=0o700)
    seen = known - {e["decoded"] for items in panels.values() for e in items.values()}
    with verified(args.source) as fp:
        shard = pq.ParquetFile(fp)
        fresh = select(
            shard.read(
                columns=["image_id", "width", "height", "objects"], use_threads=False
            ).to_pylist(),
            exclude,
        )
        protocol = {
            "started": utc(),
            "command": sys.argv,
            "memory": base,
            "source": SHA,
            "guided": digest(Path(guided.__file__).read_bytes()),
            "iou": IOU,
            "seed": SEED,
            "shuffle": guided.SHUFFLE_SEED,
            "policy": guided.VERSION,
            "classes": dict(Counter(r["label"] for r in fresh.values())),
            "small": sum(map(small, fresh.values())),
            "fresh": fresh,
        }
        write(out / "plan.json", protocol)
        print(
            utc(), "locked", protocol["classes"], "small", protocol["small"], flush=True
        )
        plans = {k: {i: e["photo"] for i, e in v.items()} for k, v in panels.items()}
        plans["fresh"] = fresh
        async with client(memory) as call:
            for name, plan in plans.items():
                folder = out / name
                folder.mkdir()
                path = folder / "raw.jsonl"
                ids = set()
                times = []
                peak = 0
                with path.open("x") as log:
                    async for p, data, prediction in predict_panel(
                        images(shard, plan), pool, call
                    ):
                        key = p["id"]
                        if key in ids:
                            raise ValueError("repeated ID")
                        ids.add(key)
                        with pixels(data) as image_path:
                            sha, im = visual.load(image_path, None)
                            check_pixels(im, p, seen)
                            if name in panels:
                                prior_entry = panels[name][key]
                                if (
                                    sha != prior_entry["decoded"]
                                    or digest(data) != prior_entry["sha256"]
                                ):
                                    raise ValueError("original changed")
                        if (
                            name == "reserve2"
                            and prediction["base"] != panels[name][key]["parts"]
                        ):
                            raise ValueError("historical Parts-2 drift")
                        times.append(prediction["seconds"])
                        peak = max(peak, prediction["worker_kib"])
                        save(
                            log,
                            dict(
                                photo=p, decoded=sha, sha256=digest(data), **prediction
                            ),
                        )
                        if args.viewer:
                            im.convert("RGB").save(folder / f"{key}.webp", quality=85)
                        if len(ids) % 10 == 0:
                            print(utc(), name, len(ids), flush=True)
                if ids != set(plan) or snapshot(memory)[0] != base:
                    raise ValueError("panel or memory changed")
                rows = [measure(json.loads(s)) for s in path.read_text().splitlines()]
                stats = report(rows)
                stats.update(
                    raw=digest(path.read_bytes()),
                    finished=utc(),
                    median_ms=np.round(np.median(times, axis=0) * 1000, 2).tolist(),
                    max_worker_kib=peak,
                    maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
                write(folder / "scores.json", rows)
                write(folder / "report.json", stats)
                print(name, stats["parts"]["joint"], stats["guided"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--viewer", action="store_true", help="Save private WebP previews"
    )
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    os.environ["FLOWSIGHT_VISUAL_DIR"] = str((args.prior / "experiment").resolve())
    with ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        asyncio.run(run(args, pool))
