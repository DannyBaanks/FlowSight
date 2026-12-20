"""Measure decoded pixel fidelity and optionally build an offline inspection page."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flowsight_pixels as px


def measure(source, html=None):
    original = px.read_image(source)
    packet = px.pack(original)
    decoded = px.unpack(packet)
    if decoded.size != original.size or decoded.tobytes() != original.tobytes():
        raise ValueError("pixel reconstruction failed")
    result = dict(size=decoded.size, depth=getattr(decoded, "depth", 8), file_bytes=source.stat().st_size,
                  rgba_bytes=len(decoded.tobytes()), packet_bytes=len(packet),
                  codec=px.NAMES[px.HEADER.unpack_from(packet)[3]],
                  ascii_bytes=len(px.armor(packet)), sha256_wh_rgba=px.digest(decoded).hex(),
                  exact=True, maps=[])
    maps = []
    for budget in (512, 2048, 8192, 16384):
        text = px.text_map(decoded, budget=budget)
        restored = px.render(text)
        mae, peak, pos = px._error(original, restored)
        fields = text.splitlines()[0].split()
        result['maps'].append(dict(budget=budget, chars=len(text), grid=list(map(int, fields[5:7])),
                                   mae_rgba=round(mae, 4), peak=peak, peak_xy=pos))
        maps.append(text)
    if html:
        # Browser pixels originate from the verified decoder. Keep the original
        # straight alpha bytes even where a browser's canvas premultiplies them.
        rgba = base64.b64encode(zlib.compress(decoded.tobytes(), 6)).decode('ascii')
        data = json.dumps(dict(metrics=result, maps=maps, rgba=rgba)).replace('<', r'\u003c')
        template = Path(__file__).with_name("pixels.html").read_text(encoding="utf8")
        with html.open('x', encoding='utf8') as out:
            out.write(template.replace("/*DATA*/null", data))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(measure(args.source, args.html), indent=2))
    except px.ERRORS as e:
        parser.error(str(e))
