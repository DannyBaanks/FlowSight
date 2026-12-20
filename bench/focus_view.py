"""Offline comparison of FSA1 policies with a common palette and budget."""
import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flowsight_focus as fs


def preview(im, pixel=False):
    im = im.copy()
    im.thumbnail((960, 720), Image.Resampling.NEAREST if pixel else Image.Resampling.LANCZOS)
    return base64.b64encode(fs.px.png_bytes(im)).decode("ascii")


def compare(path, budget):
    im = fs.px.read_image(path)
    if isinstance(im, fs.px.Raster16):
        im = im.preview()
    plan = fs.Plan(im, budget)
    record = dict(name=path.stem.replace("_", " "), width=im.width, height=im.height,
                  original=preview(im), budget=budget)
    for key, packet in (("uniform", plan.encode()), ("learned", plan.encode(plan.picks(fs.weights())))):
        approx = fs.render(packet)
        total = 0
        for top in range(0, im.height, 128):
            box = (0, top, im.width, min(top+128, im.height))
            diff = np.asarray(im.crop(box), np.int16) - np.asarray(approx.crop(box))
            total += np.abs(diff[:, :, :3]).sum()
        mae = total/(im.width*im.height*3)
        record[key] = dict(image=preview(approx, True), mae=round(float(mae), 4), text=packet)
    print(path.name, *(f"{key}={record[key]['mae']:.4f}/{len(record[key]['text'])}"
                       for key in ("uniform", "learned")), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--html", type=Path, required=True)
    args = parser.parse_args()
    data = json.dumps([compare(path, args.budget) for path in args.sources])
    template = Path(__file__).with_name("focus.html").read_text(encoding="utf-8")
    fs.px._write(args.html, template.replace("__DATA__", data.replace("<", "\\u003c")).encode())


if __name__ == "__main__":
    main()
