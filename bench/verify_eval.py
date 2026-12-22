"""Paired evaluation of verify-1 against edges-1 and ranked on frozen COCO plans.

Two visual_recall calls per photo: selector="edges" and selector="verify".
Boxes compared: ranked (edges.previous), edges, verify before edges
(verify.box) and verify after edges (the final hit). Reference boxes are only
used to score.
"""

import argparse
import asyncio
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from edges_eval import paired
from guided_eval import check_pixels, small, write
from pairwise_eval import prepare
from recurrent_eval import download
from selection_eval import client, digest, pixels, save, snapshot, utc, visual

import flowsight_edges as edges
import flowsight_pairwise as rank
import flowsight_verify as verify
from flowsight_relations import iou

MODES = ("ranked", "edges", "verify_only", "verify")
THRESHOLDS = (0.5, 0.75)


def predict(raw):
    with pixels(raw) as path:
        out, times = [], []
        for selector in ("edges", "verify"):
            start = time.perf_counter()
            out.append(visual.recall(path, locator="multiscale", selector=selector, guided_details=True))
            times.append(time.perf_counter() - start)
        return *out, times


def measure(p, a, b):
    if [h["label"] for h in a["hits"]] != [h["label"] for h in b["hits"]] or a["regions"] != b["regions"]:
        raise ValueError("verify changed labels or regions")
    hit = a["hits"][0] if a["hits"] else None
    label = hit["label"] if hit and not hit["scene"] else ""
    name = label == p["label"]
    if label:
        ranked = a["edges"].get("previous", hit["box"])
        if b["edges"].get("previous", b["hits"][0]["box"]) != b["verify"].get("box", ranked):
            raise ValueError("edges did not start from the verify box")
        boxes = {"ranked": ranked, "edges": hit["box"],
                 "verify_only": b["verify"].get("box", ranked), "verify": b["hits"][0]["box"]}
    else:
        boxes = {m: None for m in MODES}
    record = {"id": p["id"], "label": p["label"], "pred": label, "name": name, "small": small(p),
              "switched": bool(b.get("verify", {}).get("changed"))}
    for m, box in boxes.items():
        value = max(iou(box, g) for g in p["boxes"]) if box else 0.0
        record[m + "_iou"] = value
        for t in THRESHOLDS:
            record[f"{m}@{t}"] = name and value >= t
    return record


def report(rows):
    out = {"photos": len(rows), "name": sum(r["name"] for r in rows),
           "switched": sum(r["switched"] for r in rows),
           "hits": {m: {str(t): sum(r[f"{m}@{t}"] for r in rows) for t in THRESHOLDS} for m in MODES}}
    for t in THRESHOLDS:
        out[f"iou{t}"] = {f"{a}_vs_{b}": paired(rows, a, b, t)
                          for a, b in (("edges", "verify"), ("ranked", "verify"), ("ranked", "verify_only"))}
    s = [r for r in rows if r["small"]]
    out["small"] = {"photos": len(s), **{m: sum(r[f"{m}@0.5"] for r in s) for m in MODES}}
    return out


async def run(args):
    base_hash, seen, sources, plan = prepare(args)
    memory = args.prior / "experiment"
    os.environ["FLOWSIGHT_VISUAL_DIR"] = str(memory.resolve())
    args.out.mkdir(mode=0o700, parents=True)
    write(args.out / "plan.json", {"command": sys.argv, "started": utc(), "memory": base_hash,
                                   "model": rank.SHA256, "edges": edges.SHA256, "verify": verify.SHA256,
                                   "plan": plan})
    rows, times, checked = [], [], set()
    raw = args.out / "raw.jsonl"
    async with client(memory) as call:
        with (ThreadPoolExecutor(6) as downloads,
              ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool,
              raw.open("x") as out):
            for start in range(0, len(plan), 10):
                batch = plan[start: start + 10]
                images = list(downloads.map(download, [(p["id"], None) for p in batch]))
                jobs = [pool.submit(predict, data) for data in images]
                for p, data, job in zip(batch, images, jobs, strict=True):
                    a, b, seconds = await asyncio.wrap_future(job)
                    source = digest(data)
                    if source in sources:
                        raise ValueError("duplicate JPEG")
                    sources.add(source)
                    switched = bool(b.get("verify", {}).get("changed"))
                    with pixels(data) as path:
                        sha, im = visual.load(path, None)
                        check_pixels(im, p, seen)
                        if switched not in checked:
                            actual = await call("recall", image_path=path, selector="verify", locator="multiscale")
                            if any(actual.get(k) != b.get(k) for k in ("hits", "regions", "ranked", "verify", "edges", "status")):
                                raise ValueError("MCP mismatch")
                            checked.add(switched)
                    score = measure(p, a, b)
                    save(out, {"photo": p, "decoded": sha, "sha256": source, "edges": a, "verify": b,
                               "metrics": score, "seconds": seconds})
                    rows.append(score)
                    times.append(seconds)
                print(utc(), len(rows), flush=True)
    if snapshot(memory)[0] != base_hash:
        raise ValueError("memory changed")
    info = report(rows) | {"finished": utc(), "raw": digest(raw.read_bytes()),
                           "median_ms": np.round(np.median(times, axis=0) * 1000, 2).tolist(),
                           "mcp_checked": sorted(checked)}
    write(args.out / "report.json", info)
    print(json.dumps({k: info[k] for k in ("photos", "name", "switched", "hits")}))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "history", "recurrent", "hypotheses", "out", "plan"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    asyncio.run(run(parser.parse_args()))
