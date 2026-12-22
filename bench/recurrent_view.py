"""Generate an offline diagnostic viewer using private WebP previews."""

import argparse
import json
from pathlib import Path

from recurrent_eval import PANELS, digest, iou, metrics


def collect(folder):
    raw = (folder / "raw.jsonl").read_bytes()
    report = json.loads((folder / "report.json").read_bytes())
    if digest(raw) != report["raw"] or len(raw.splitlines()) != report["n"]:
        raise ValueError("incomplete panel")
    for line in raw.splitlines():
        e = json.loads(line)
        p, base, result = e["photo"], e["base"], e["result"]
        trace = result["recurrent"]
        m = metrics(p, base, result)
        if m != e["metrics"]:
            raise ValueError("metrics drift")
        hit = next(iter(base["hits"]), {})
        proposals = [r["box"] for r in trace["proposals"]]
        yield {
            "id": int(p["id"]),
            "panel": folder.name,
            "size": p["size"],
            "label": hit.get("label", "—"),
            "truth": p["label"],
            "targets": p["boxes"],
            "before": hit.get("box"),
            "after": next(iter(result["hits"]), {}).get("box"),
            "metrics": m,
            "regions": base["regions"],
            "trace": trace,
            "overlaps": [max(iou(box, b) for b in p["boxes"]) for box in proposals],
        }


def build(root):
    cases = []
    for name in ("new", *PANELS):
        folder = root / name
        if (folder / "report.json").is_file():
            cases.extend(collect(folder))
    if not cases:
        raise ValueError("no completed panel")
    cases.sort(
        key=lambda c: (
            c["metrics"]["original"] or not c["metrics"]["after"],
            not c["metrics"]["after"] or c["metrics"]["before"],
            not c["metrics"]["expanded"] or c["metrics"]["original"],
            not c["metrics"]["changed"],
        )
    )
    template = Path(__file__).with_name("recurrent_view.html").read_text()
    data = json.dumps(cases, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    with (root / "atencion.html").open("x") as out:
        out.write(template.replace('"FLOW_DATA"', data))
    print(len(cases), "casos")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root)
