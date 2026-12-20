"""Render a local dashboard from the hash-chained visual run, without exposing raw replies."""

import argparse
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path


def read_events(folder):
    previous = "0" * 64
    with (folder / "events.jsonl").open("rb") as fp:
        for raw in fp:
            if not raw.endswith(b"\n"):
                break
            row = json.loads(raw)
            if row["previous"] != previous:
                raise ValueError("broken event chain")
            previous = hashlib.sha256(raw[:-1]).hexdigest()
            yield row


def analyze(folder):
    state = json.loads((folder / "status.json").read_text())
    plan = json.loads((folder / "plan.json").read_text())
    reserved = {r["id"] for r in plan["panel"] + plan["final"]}
    if len(reserved) != 30 or reserved.intersection(plan["order"]):
        raise ValueError("partition leak")
    labels = sorted({r["label"] for r in plan["panel"]})
    results = []
    history = []
    teachers = Counter()
    records = defaultdict(list)
    learned = set()
    closed = set()
    ids = set()
    for event in read_events(folder):
        kind = event["kind"]
        if kind == "start":
            history.append({"batch": 0, "panel": event["panel"]})
        elif kind == "batch_complete":
            history.append(event["summary"])
        elif kind == "response":
            teachers[event["model"]] += event["tokens"] or 0
        elif kind == "released":
            closed.update(event["ids"])
        elif kind == "lesson":
            if event["id"] in reserved or event["id"] not in ids:
                raise ValueError("unexpected lesson")
            learned.add(event["id"])
        elif kind == "before_teach":
            record = event["record"]
            key = record["id"]
            if key in ids or key in reserved:
                raise ValueError("duplicate or withheld photo")
            ids.add(key)
            best = next(iter(record["results"]["both"]["hits"]), {})
            item = {
                "id": key,
                "batch": event["batch"],
                "label": record["label"],
                "prediction": best.get("label"),
                "gate": event["gate"],
                "metrics": record["metrics"],
            }
            results.append(item)
        elif kind == "test":
            record = event["record"]
            if record["id"] not in reserved:
                raise ValueError("unknown evaluation row")
            records[event["phase"]].append((event["batch"], record["id"]))
    if state["phase"] == "Finalizado":
        for phase in ("final_frozen", "final_learner"):
            if sorted(k for _, k in records[phase]) != sorted(
                r["id"] for r in plan["final"]
            ):
                raise ValueError("incomplete final panel")
    return {
        "state": state,
        "history": history,
        "results": results,
        "categories": labels,
        "teachers": teachers,
        "learned": len(learned),
        "released": len(closed),
        "done": state["phase"] in ("Finalizado", "Interrumpido"),
    }


def render(folder):
    payload = analyze(folder)
    text = json.dumps(payload, ensure_ascii=False).replace("<", r"\u003c")
    target = folder.with_suffix(".html")
    tmp = target.with_suffix(".html.next")
    tmp.write_text(
        Path(__file__).with_suffix(".html").read_text().replace("/*PAYLOAD*/", text)
    )
    tmp.replace(target)
    return payload["done"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    while True:
        done = render(args.folder)
        if done or not args.watch:
            break
        time.sleep(12)
