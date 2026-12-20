"""Compare isolated, receipt-backed teacher lessons and COCO supervision via stdio MCP."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from PIL import Image
from visual_eval import ROOT, client, digest, iou, overlap, read_rows, save, teach

MODELS = ("deepseek-v4.1-flash-1017", "qwen4-35b-a3b")


def decode(text, label, size):
    try:
        items = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(items, list) or len(items) > 8:
        return None
    found = [
        item.get("xyxy")
        for item in items
        if isinstance(item, dict) and item.get("label") == label
    ]
    if len(found) != 1:
        return None
    coords = found[0]
    if (
        not isinstance(coords, list)
        or len(coords) != 4
        or not all(type(v) is int and 0 <= v <= 1000 for v in coords)
    ):
        return None
    x, y, r, b = [round(v * s / 1000) for v, s in zip(coords, size * 2)]
    if min(r - x, b - y) < 8:
        return None
    return [x, y, r - x, b - y]


def paired(rows, files):
    pool = {}
    for row in rows:
        if row["split"] == "teach" and row["box"]:
            pool.setdefault(row["label"], row)
    selected = {r["id"]: r for r in pool.values()}
    proposals = {}
    for file in files:
        with file.open() as fp:
            for rec in map(json.loads, fp):
                if rec.get("phase", "blind") != "blind":
                    raise ValueError("review cannot be used as a blind vote")
                row = selected.get(rec["id"])
                if (
                    not row
                    or rec["sha256"] != row["sha256"]
                    or rec["model"] not in MODELS
                ):
                    raise ValueError("unexpected teacher source")
                if not rec.get("receipt") or not rec.get("text", "").strip():
                    continue
                key = (row["id"], rec["model"])
                if key in proposals:
                    raise ValueError("duplicate teacher response")
                with Image.open(row["image_path"]) as im:
                    proposals[key] = decode(rec["text"], row["label"], im.size)
    for key, row in selected.items():
        boxes = [proposals.get((key, m)) for m in MODELS]
        accepted = None
        if (
            all(boxes)
            and iou(*boxes) >= 0.5
            and all(iou(box, row["box"]) >= 0.5 for box in boxes)
        ):
            candidate = [round((a + b) / 2) for a, b in zip(*boxes)]
            with Image.open(row["image_path"]) as im:
                x, y, w, h = candidate
                if (
                    x + w <= im.width
                    and y + h <= im.height
                    and iou(candidate, row["box"]) >= 0.5
                ):
                    accepted = candidate
        yield row, boxes, accepted


async def measure(call, rows, mode, fp):
    totals = Counter()
    for r in rows:
        kw = {"image_path": r["image_path"], "locator": mode}
        # The MCP receives no question, reference box or label. Lock proposals first.
        blind = await call("recall", **kw, propose_only=True)
        response = await call("recall", **kw)
        hits = response["hits"]
        if (
            blind["hits"]
            or blind["regions"] != response["regions"]
            or any(h["same_image"] for h in hits)
        ):
            raise ValueError("non-blind test or partition leak")
        first = hits[0] if hits else {}
        name = first.get("label") == r["label"]
        totals["n"] += 1
        totals["top1"] += int(name)
        totals["unknown"] += int(not hits)
        if r["box"]:
            totals["objects"] += 1
            totals["name"] += int(name)
            totals["joint"] += int(name and overlap(first["box"], r["boxes"]) >= 0.5)
            for k in (1, 5, 10):
                totals[f"blind{k}"] += int(
                    any(overlap(box, r["boxes"]) >= 0.5 for box in blind["regions"][:k])
                )
        else:
            totals["scene_name"] += int(name)
        save(
            fp,
            {"id": r["id"], "mode": mode, "target": r["label"], "response": response},
        )
    return dict(totals)


async def run(data, out, memory, files):
    rows = read_rows(data)
    test = [r for r in rows if r["split"] == "test"]
    objects = [r for r in test if r["box"]]
    if len(test) != 60 or len(objects) != 48:
        raise ValueError("wrong test split")
    out.mkdir(parents=True, exist_ok=False)
    memory.mkdir(parents=True, exist_ok=False, mode=0o700)
    summary = {
        "manifest": digest((data / "manifest.json").read_bytes()),
        "teacher_inputs": [digest(f.read_bytes()) for f in files],
    }
    agreed = []
    with (out / "comparisons.jsonl").open("x") as fp:
        async with client(memory / "teachers") as call:
            for row, boxes, consensus in paired(rows, files):
                blind = await call(
                    "recall",
                    image_path=row["image_path"],
                    propose_only=True,
                    locator="baseline",
                )
                detail = {
                    "id": row["id"],
                    "label": row["label"],
                    "baseline": blind["regions"],
                    "models": dict(zip(MODELS, boxes)),
                    "consensus": consensus,
                    "iou": [round(iou(b, row["box"]), 4) if b else 0 for b in boxes],
                }
                if consensus:
                    event = await call(
                        "teach",
                        image_path=row["image_path"],
                        label=row["label"],
                        box=consensus,
                        confirmed=True,
                        source=f"adaption deepseek qwen coco verified {row['id']}",
                    )
                    if event["status"] != "TAUGHT":
                        raise ValueError(event)
                    agreed.append(row)
                    detail["event"] = event
                save(fp, detail)
            print("Accepted", len(agreed), flush=True)
    summary["accepted"] = len(agreed)

    async def arm(group, lessons, sample, modes):
        result = {}
        with (out / (group + ".jsonl")).open("x") as fp:
            async with client(memory / group) as call:
                for row in lessons:
                    if row["split"] != "teach":
                        raise ValueError("test row")
                    event = await teach(call, row)
                    if event["status"] != "TAUGHT":
                        raise ValueError(event)
                    save(fp, {"id": row["id"], "event": event})
                for mode in modes:
                    result[mode] = await measure(call, sample, mode, fp)
                    print(group, mode, result[mode], flush=True)
        return result

    summary["main"] = await arm(
        "main",
        [r for r in rows if r["split"] == "teach"],
        test,
        ["learned", "baseline"],
    )
    if len(agreed) >= 8:
        summary["teachers"] = await arm("teachers", [], objects, ["learned"])
        summary["control"] = await arm("control", agreed, objects, ["learned"])
    with (out / "scores.json").open("x") as fp:
        save(fp, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--memory", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT / "reports/pixels-local/birds")
    p.add_argument("responses", type=Path, nargs="+")
    args = p.parse_args()
    asyncio.run(run(args.data.resolve(), args.out, args.memory, args.responses))
