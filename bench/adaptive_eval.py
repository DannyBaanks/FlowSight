"""Matched blind and end-to-end evaluation, resumable after each photograph."""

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
from guided_eval import check_pixels, prior, small, write
from recurrent_eval import download
from selection_eval import client, digest, pixels, snapshot, utc, visual

import flowsight_adaptive as adaptive
from flowsight_relations import iou

MODES = ("multiscale", "adaptive")


def predict(raw):
    results = {}
    with pixels(raw) as path:
        for mode in MODES:
            start = time.perf_counter()
            answer = visual.recall(path, locator=mode, selector="hypotheses")
            results[mode] = {"result": answer, "seconds": time.perf_counter() - start}
    return results


def evaluate(photo, results):
    old, new = [results[m]["result"] for m in MODES]
    if old["regions"][:7] != new["regions"][:7]:
        raise ValueError("protected regions changed")
    row = {"id": photo["id"], "small": small(photo), "label": photo["label"]}
    for mode in MODES:
        answer = results[mode]["result"]
        regions = answer["regions"]
        trace = answer[mode]
        extra = [p["box"] for p in answer["recurrent"]["proposals"]]
        if len(regions) != 10 or trace["crops"] > 6 or len(extra) > 6:
            raise ValueError("budget drift")
        if mode == "adaptive" and (
            len(trace["frames"]) != trace["crops"]
            or not set(trace["slots"]) <= {8, 9, 10}
        ):
            raise ValueError("zoom drift")

        def overlap(b, photo=photo):
            return max(iou(b, ref) for ref in photo["boxes"])

        hit = next(iter(answer["hits"]), {})
        name = hit.get("label") == photo["label"]
        blind = max(map(overlap, regions))
        best = max(map(overlap, regions + extra))
        final = overlap(hit["box"]) if hit and not hit["scene"] else 0.0
        row[mode] = {
            "name": name,
            "blind": blind >= 0.5,
            "expanded": best >= 0.5,
            "joint": name and final >= 0.5,
            "available": name and best >= 0.5,
            "blind_iou": blind,
            "iou": final,
            "crops": trace["crops"],
        }
    return row


def summarize(rows):
    report = {"n": len(rows)}
    for key in ("blind", "expanded", "name", "available", "joint"):
        a, b = [np.array([r[m][key] for r in rows], int) for m in MODES]
        diff = b - a
        boot = np.random.default_rng(1220).choice(diff, (10000, len(rows))).mean(axis=1)
        report[key] = {
            "before": int(a.sum()),
            "after": int(b.sum()),
            "gain": [r["id"] for r, v in zip(rows, diff, strict=True) if v == 1],
            "loss": [r["id"] for r, v in zip(rows, diff, strict=True) if v == -1],
            "delta_pp95": np.round(np.percentile(boot, [2.5, 97.5]) * 100, 2).tolist(),
        }
    report["crops"] = [sum(r[m]["crops"] for r in rows) for m in MODES]
    return report


async def run(args):
    memory = args.prior / "experiment"
    os.environ["FLOWSIGHT_VISUAL_DIR"] = str(memory.resolve())
    base, seen, excluded, _ = prior(args.prior, memory)
    files = set()
    for folder in args.history:
        raw = (folder / "raw.jsonl").read_bytes()
        if digest(raw) != json.loads((folder / "report.json").read_bytes())["raw"]:
            raise ValueError("invalid history")
        for r in map(json.loads, raw.splitlines()):
            excluded.add(r["photo"]["id"])
            seen.add(r["decoded"])
            files.add(r["sha256"])
    for panel in args.exclude:
        raw_hashes = json.loads((panel / "report.json").read_bytes())["raw"]
        for key, expected in raw_hashes.items():
            data = (panel / f"{int(key)}.json").read_bytes()
            if digest(data) != expected:
                raise ValueError("changed prior photo")
            entry = json.loads(data)
            seen.update(entry["views"])
            files.add(entry["sha256"])
            excluded.add(entry["photo"]["id"])
    plan = [p for path in args.plans for p in json.loads(path.read_bytes()).values()]
    ids = {p["id"] for p in plan}
    if not plan or len(ids) != len(plan) or ids.intersection(excluded):
        raise ValueError("duplicate or previously seen photo")
    args.out.mkdir(exist_ok=True, parents=True, mode=0o700)
    meta = args.out / "plan.json"
    params = {
        "photos": plan,
        "memory": base,
        "weights": adaptive.SHA256,
        "policy": adaptive.VERSION,
        "command": sys.argv,
    }
    if meta.exists():
        old = json.loads(meta.read_bytes())
        if any(old[k] != v for k, v in params.items()):
            raise ValueError("resume mismatch")
    else:
        write(meta, params | {"started": utc()})
    scores = []
    pending = []
    hashes = {}

    def accept(entry, p):
        if (
            entry["photo"] != p
            or entry["sha256"] in files
            or seen.intersection(entry["views"])
        ):
            raise ValueError("reused photo or crop")
        files.add(entry["sha256"])
        seen.update(entry["views"])
        score = evaluate(p, entry["results"])
        if entry["metrics"] != score:
            raise ValueError("score drift")
        scores.append(score)
        hashes[p["id"]] = digest((args.out / f"{p['id']}.json").read_bytes())

    for p in plan:
        path = args.out / f"{p['id']}.json"
        if path.exists():
            accept(json.loads(path.read_bytes()), p)
        else:
            pending.append(p)
    print(utc(), "resume", len(scores), "pending", len(pending), flush=True)
    async with client(memory) as call:
        with (
            ThreadPoolExecutor(6) as downloads,
            ProcessPoolExecutor(
                args.workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool,
        ):
            for i in range(0, len(pending), 12):
                batch = pending[i : i + 12]
                images = list(downloads.map(download, [(p["id"], None) for p in batch]))
                tasks = [pool.submit(predict, raw) for raw in images]
                for j, (p, raw, task) in enumerate(
                    zip(batch, images, tasks, strict=True)
                ):
                    results = await asyncio.wrap_future(task)
                    with pixels(raw) as path:
                        sha, im = visual.load(path, None)
                        views = set()
                        check_pixels(im, p, views)
                        if j == 0:
                            check = await call(
                                "recall",
                                image_path=path,
                                locator="adaptive",
                                propose_only=True,
                            )
                            answer = results["adaptive"]["result"]
                            if check["hits"] or any(
                                answer[k] != check[k] for k in ("regions", "adaptive")
                            ):
                                raise ValueError("MCP blind drift")
                            if i == 0:
                                full = await call(
                                    "recall",
                                    image_path=path,
                                    locator="adaptive",
                                    selector="hypotheses",
                                )
                                if full != answer:
                                    raise ValueError("MCP mismatch")
                    entry = {
                        "photo": p,
                        "decoded": sha,
                        "views": sorted(views),
                        "sha256": digest(raw),
                        "metrics": evaluate(p, results),
                        "results": results,
                    }
                    if args.previews:
                        preview = args.out / f"{p['id']}.webp"
                        if not preview.exists():
                            im.convert("RGB").save(preview, quality=85)
                    write(args.out / f"{p['id']}.json", entry)
                    accept(entry, p)
                print(utc(), len(scores), flush=True)
    if snapshot(memory)[0] != base:
        raise ValueError("memory drift")
    report = {"finished": utc(), "raw": hashes, "all": summarize(scores)}
    for key, group in (
        ("small", [r for r in scores if r["small"]]),
        ("other", [r for r in scores if not r["small"]]),
    ):
        if group:
            report[key] = summarize(group)
    write(args.out / "report.json", report)
    for key in ("all", "small", "other"):
        if key in report:
            print(
                key,
                report[key]["n"],
                [
                    (name, report[key][name]["before"], report[key][name]["after"])
                    for name in ("blind", "expanded", "name", "joint")
                ],
            )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("plans", "history"):
        parser.add_argument("--" + name, type=Path, nargs="+", required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--previews", action="store_true")
    asyncio.run(run(parser.parse_args()))
