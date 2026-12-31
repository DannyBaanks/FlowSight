"""Build a self-contained inspector for the region measurements in FSR1."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from focus_view import preview
import flowsight_relations as rel


def write_view(im, output, limit=6):
    items = rel.regions(im, limit, nested=True)
    report = rel.describe(im.size, items, rel.px.MAX_TEXT)
    thumb = im.preview() if isinstance(im, rel.px.Raster16) else im
    payload = dict(width=im.width, height=im.height, photo=preview(thumb),
                   items=[asdict(item) for item in items], text=report)
    template = Path(__file__).with_name("relations.html").read_text(encoding="utf-8")
    page = template.replace("__SCENE__", json.dumps(payload).replace("<", "\\u003c"))
    rel.px._write(output, page.encode())
    print(f"FSR1 APPROX {im.width}x{im.height} regions={len(items)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()
    try:
        write_view(rel.px.read_image(args.image), args.html, args.limit)
    except rel.px.ERRORS as exc:
        parser.error(str(exc))
