"""Evaluate extra instances from selector="instances" on frozen COCO plans.

The main box is scored as before. Each extra box counts as found when it
reaches IoU >= 0.50 with a reference object of the target class that no earlier
box already matched; otherwise it is a false box. Reference boxes are only used
to score.
"""

import argparse
import asyncio
import json
import multiprocessing
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from guided_eval import check_pixels, small, write
from pairwise_eval import prepare
from recurrent_eval import download
from selection_eval import client, digest, pixels, save, snapshot, utc, visual

import flowsight_verify as verify
from flowsight_relations import iou


def predict(raw):
    with pixels(raw) as path:
        start = time.perf_counter()
        result = visual.recall(path, locator="multiscale", selector="instances", guided_details=True)
        return result, time.perf_counter() - start


def measure(p, result):
    hit = result["hits"][0] if result["hits"] else None
    label = hit["label"] if hit and not hit["scene"] else ""
    name = label == p["label"]
    G = p["boxes"]
    used, extra = set(), []
    top = hit["box"] if label else None
    top_hit = bool(name and top and max(iou(top, g) for g in G) >= 0.5)
    if top_hit:
        used.add(max(range(len(G)), key=lambda j: iou(top, G[j])))
    for item in result.get("instances", {}).get("boxes", []):
        js = [j for j, g in enumerate(G) if name and iou(item["box"], g) >= 0.5 and j not in used]
        if js:
            used.add(max(js, key=lambda j: iou(item["box"], G[j])))
        extra.append({"found": bool(js), "source": item["source"], "probability": item["probability"]})
    return {"id": p["id"], "label": p["label"], "pred": label, "name": name, "small": small(p),
            "objects": len(G), "top": top_hit, "extra": extra}


def report(rows):
    objects = sum(r["objects"] for r in rows)
    top = sum(r["top"] for r in rows)
    found = sum(e["found"] for r in rows for e in r["extra"])
    false = sum(not e["found"] for r in rows for e in r["extra"])
    by = Counter((e["source"], e["found"]) for r in rows for e in r["extra"])
    multi = [r for r in rows if r["objects"] > 1]
    return {"photos": len(rows), "objects": objects, "top_hits": top, "extra_found": found, "extra_false": false,
            "extra_precision": round(found / max(1, found + false), 4),
            "recall_top": round(top / objects, 4), "recall_with_extra": round((top + found) / objects, 4),
            "photos_with_extra": sum(bool(r["extra"]) for r in rows),
            "multi_object_photos": len(multi),
            "by_source": {f"{s}:{'found' if f else 'false'}": n for (s, f), n in sorted(by.items())}}


async def run(args):
    base_hash, seen, sources, plan = prepare(args)
    memory = args.prior / "experiment"
    os.environ["FLOWSIGHT_VISUAL_DIR"] = str(memory.resolve())
    args.out.mkdir(mode=0o700, parents=True)
    write(args.out / "plan.json", {"command": sys.argv, "started": utc(), "memory": base_hash,
                                   "verify": verify.SHA256, "plan": plan})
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
                    result, seconds = await asyncio.wrap_future(job)
                    source = digest(data)
                    if source in sources:
                        raise ValueError("duplicate JPEG")
                    sources.add(source)
                    listed = bool(result.get("instances", {}).get("boxes"))
                    with pixels(data) as path:
                        sha, im = visual.load(path, None)
                        check_pixels(im, p, seen)
                        if listed not in checked:
                            actual = await call("recall", image_path=path, selector="instances", locator="multiscale")
                            if any(actual.get(k) != result.get(k) for k in ("hits", "regions", "verify", "edges", "instances", "status")):
                                raise ValueError("MCP mismatch")
                            checked.add(listed)
                    score = measure(p, result)
                    save(out, {"photo": p, "decoded": sha, "sha256": source, "result": result,
                               "metrics": score, "seconds": seconds})
                    rows.append(score)
                    times.append(seconds)
                print(utc(), len(rows), flush=True)
    if snapshot(memory)[0] != base_hash:
        raise ValueError("memory changed")
    info = report(rows) | {"finished": utc(), "raw": digest(raw.read_bytes()),
                           "median_ms": round(float(np.median(times)) * 1000, 2), "mcp_checked": sorted(checked)}
    write(args.out / "report.json", info)
    print(json.dumps({k: v for k, v in info.items() if k not in ("raw",)}))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "history", "recurrent", "hypotheses", "out", "plan"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    asyncio.run(run(parser.parse_args()))
