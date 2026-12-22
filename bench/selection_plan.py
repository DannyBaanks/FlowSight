"""Recover the previous controls and reserve unused COCO photos by ID and SHA."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from hour_report import analyze, read_events
from visual_eval import digest, read_rows
from visual_hour import DATA, LABELS, REV, get_bytes, pool


def reserve(candidates, seen, per_label):
    ids = {r["id"] for r in seen}
    hashes = {r["sha256"] for r in seen}
    selected = []
    counts = Counter()
    for label in LABELS.values():
        for r in candidates:
            if counts[label] >= per_label:
                break
            if r["label"] != label or r["id"] in ids or r["sha256"] in hashes:
                continue
            selected.append(r)
            counts[label] += 1
            ids.add(r["id"])
            hashes.add(r["sha256"])
    if len(counts) != len(LABELS):
        raise ValueError("not enough unseen categories")
    return selected


def prepare(hour, out, per_label):
    if per_label < 1:
        raise ValueError("positive limit required")
    state = analyze(hour)["state"]
    if state["phase"] != "Finalizado":
        raise ValueError("expected a completed hour")
    raw = (hour / "plan.json").read_bytes()
    plan = json.loads(raw)
    events = list(read_events(hour))
    last = (hour / "events.jsonl").read_bytes().splitlines()[-1]
    if (
        events[0]["sha256"] != digest(raw)
        or state["last_event_sha256"] != digest(last)
        or events[-1]["kind"] != "finished"
    ):
        raise ValueError("run or plan mismatch")
    meta = json.loads(
        get_bytes(
            f"https://huggingface.co/api/datasets/merve/coco/revision/{REV}?blobs=true",
            32_000_000,
            90,
        )
    )
    final, panel, candidates = pool(meta, plan["seed"])
    if (
        final != plan["final"]
        or panel != plan["panel"]
        or [r["id"] for r in candidates] != plan["order"]
    ):
        raise ValueError("COCO partition changed")
    seen = [e["sample"] for e in events if e["kind"] == "download"] + read_rows(DATA)
    fresh = reserve(candidates, seen, per_label)
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name, group in (("guard", final + panel), ("fresh", fresh)):
        data = json.dumps(group, ensure_ascii=False).encode()
        with (out / f"{name}.json").open("xb") as f:
            f.write(data)
        print(name, len(group), digest(data))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hour", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-label", type=int, default=10)
    args = parser.parse_args()
    prepare(args.hour, args.out, args.per_label)
