"""Build a private, offline viewer alongside the panel previews."""

import argparse
import json
from pathlib import Path

from guided_eval import iou, measure


def pack(entry, panel, url):
    p = entry["photo"]
    a = entry["base"]
    h = next(iter(a["hits"]), {})
    metrics = measure(entry)
    old, new = [metrics["choices"][k] for k in ("parts", "guided")]
    joint = metrics["joint"]
    change = (
        "gain"
        if joint["guided"] and not joint["parts"]
        else "loss"
        if joint["parts"] and not joint["guided"]
        else "same"
    )
    group = (
        "hit"
        if joint["parts"]
        else "absent"
        if not metrics["available"]
        else "box"
        if metrics["name"]
        else "label"
    )
    return {
        "id": p["id"],
        "url": url,
        "panel": panel,
        "size": p["size"],
        "truth": p["label"],
        "label": h.get("label", "—"),
        "boxes": p["boxes"],
        "regions": a["regions"],
        "old": old,
        "new": new,
        "change": change,
        "group": group,
        "ious": [max(iou(b, r) for r in p["boxes"]) for b in a["regions"]],
        "trace": entry["result"]["guided"],
        "joint": joint,
    }


def build(root, output):
    cases = []
    for folder in ("reserve2", "fresh", "reserve", "examples"):
        raw = root / folder / "raw.jsonl"
        if not raw.exists():
            continue
        with raw.open() as f:
            for line in f:
                e = json.loads(line)
                key = e["photo"]["id"]
                cases.append(pack(e, folder, f"{folder}/{int(key)}.webp"))
    if not cases:
        raise ValueError("missing raw panels")
    cases.sort(
        key=lambda c: (
            c["panel"] != "reserve2",
            c["change"] != "gain",
            c["old"] == c["new"],
        )
    )
    html = Path(__file__).with_name("guided_view.html").read_text()
    data = json.dumps(cases, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    with (root / output).open("x") as out:
        out.write(html.replace('"FLOW_DATA"', data))
    print(len(cases), "casos")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root, "visor.html")
