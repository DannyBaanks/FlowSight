#!/usr/bin/env python3
"""Build compact FSOA v1 glyph shape atlas for FlowSight Zig Shape OCR.

Renders ASCII + Spanish + UI punctuation glyphs across the pinned UI/TUI fonts
in `zig_ocr/fonts/` (or, with --system-fonts, the installed Linux fonts) at
multiple pixel sizes, extracts normalized 12x16 shape vectors plus
aspect ratio, relative baseline/cap vertical coordinates, and topological hole
count (Euler/border flood-fill), deduplicates near-identical templates, and
writes a compact binary atlas (`atlas.fsoa`) plus `atlas.manifest.json`
(atlas sha256, font sha256s, sizes, charset and Pillow/FreeType/numpy versions).

    python3 build_atlas.py              # rebuild zig_ocr/atlas.fsoa from the pinned fonts
    python3 build_atlas.py --check      # verify the committed atlas and that a rebuild matches
    python3 build_atlas.py --pip-pins   # Pillow/numpy pins needed for --check to compare
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
from collections import deque
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont

GRID_W = 12
GRID_H = 16
GRID_LEN = GRID_W * GRID_H  # 192 (multiple of 16 for Zig SIMD @Vector(16, f32))

# ASCII printable (33..126) + Spanish accents/punctuation + common UI glyphs
CHARSET = (
    "".join(chr(c) for c in range(33, 127))
    + "áéíóúüñÁÉÍÓÚÜÑ¡¿·•—"
)

CANDIDATE_FONTS = [
    "/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuSansMono[wght].ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
]

FONT_SIZES = [11, 12, 13, 14, 15, 16, 18]

HERE = Path(__file__).resolve().parent
FONTS_DIR = HERE / "fonts"
DEFAULT_ATLAS = HERE / "atlas.fsoa"

# Pinned fonts (files in zig_ocr/fonts/), in the exact order the atlas was first
# built with. Order matters: deduplication keeps the first shape seen.
# Ubuntu[wdth,wght].ttf appears twice because the old system paths Ubuntu-R.ttf
# and Ubuntu-B.ttf were both links to that one variable font.
PINNED_FONTS = [
    "UbuntuSans[wdth,wght].ttf",
    "UbuntuSansMono[wght].ttf",
    "Ubuntu[wdth,wght].ttf",
    "Ubuntu[wdth,wght].ttf",
    "UbuntuMono[wght].ttf",
    "NotoSans-Regular.ttf",
    "NotoSans-Bold.ttf",
    "NotoSansMono-Regular.ttf",
    "NotoSansMono-Bold.ttf",
    "DejaVuSans.ttf",
    "DejaVuSans-Bold.ttf",
    "DejaVuSansMono.ttf",
    "DejaVuSansMono-Bold.ttf",
    "LiberationSans-Regular.ttf",
    "LiberationSans-Bold.ttf",
    "LiberationMono-Regular.ttf",
    "LiberationMono-Bold.ttf",
]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_path_for(atlas_path: Path) -> Path:
    return atlas_path.with_name(atlas_path.stem + ".manifest.json")


def pinned_font_paths() -> list[str]:
    missing = [n for n in dict.fromkeys(PINNED_FONTS) if not (FONTS_DIR / n).is_file()]
    if missing:
        raise RuntimeError(f"Pinned fonts missing from {FONTS_DIR}: {', '.join(missing)}")
    return [str(FONTS_DIR / n) for n in PINNED_FONTS]


def build_env() -> dict[str, str]:
    """Library versions that change how glyphs rasterize (and so the atlas bytes)."""
    return {
        "pillow": PIL.__version__,
        "freetype": str(ImageFont.core.freetype2_version),
        "numpy": np.__version__,
    }


def pip_pins(manifest: dict) -> str:
    env = manifest.get("build_env", {})
    return f"Pillow=={env.get('pillow')} numpy=={env.get('numpy')}"


def count_holes(mask: np.ndarray) -> int:
    """Count enclosed background holes inside a binary glyph mask (0, 1, or 2+)."""
    h, w = mask.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = mask
    visited = np.zeros_like(padded, dtype=np.uint8)
    # Flood-fill exterior background starting at (0, 0)
    q = deque([(0, 0)])
    visited[0, 0] = 1
    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h + 2 and 0 <= nx < w + 2:
                if not visited[ny, nx] and padded[ny, nx] == 0:
                    visited[ny, nx] = 1
                    q.append((ny, nx))
    holes = 0
    for y in range(1, h + 1):
        for x in range(1, w + 1):
            if padded[y, x] == 0 and not visited[y, x]:
                # Measure hole size (ignore 1-pixel anti-alias pinholes if large glyph)
                area = 0
                q = deque([(y, x)])
                visited[y, x] = 1
                while q:
                    cy, cx = q.popleft()
                    area += 1
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h + 2 and 0 <= nx < w + 2:
                            if not visited[ny, nx] and padded[ny, nx] == 0:
                                visited[ny, nx] = 1
                                q.append((ny, nx))
                if area >= 2:
                    holes += 1
    return min(holes, 3)


def resample_bilinear(crop: np.ndarray, out_h: int = GRID_H, out_w: int = GRID_W) -> np.ndarray:
    """Bilinear resample float32 2D crop to (out_h, out_w) matching Zig implementation."""
    src_h, src_w = crop.shape
    ys = (np.arange(out_h, dtype=np.float32) + 0.5) * (src_h / float(out_h)) - 0.5
    xs = (np.arange(out_w, dtype=np.float32) + 0.5) * (src_w / float(out_w)) - 0.5
    ys = np.clip(ys, 0.0, max(0.0, src_h - 1.0))
    xs = np.clip(xs, 0.0, max(0.0, src_w - 1.0))
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    fy = (ys - y0)[:, None]
    fx = (xs - x0)[None, :]
    v00 = crop[y0[:, None], x0[None, :]]
    v01 = crop[y0[:, None], x1[None, :]]
    v10 = crop[y1[:, None], x0[None, :]]
    v11 = crop[y1[:, None], x1[None, :]]
    return (v00 * (1.0 - fx) + v01 * fx) * (1.0 - fy) + (v10 * (1.0 - fx) + v11 * fx) * fy


def normalize_vec(grid: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-L2 normalized vector (length 192)."""
    v = grid.reshape(-1).astype(np.float32)
    v = v - float(np.mean(v))
    norm = float(np.linalg.norm(v))
    if norm > 1e-6:
        v = v / norm
    return v


def render_glyph(font: ImageFont.FreeTypeFont, ch: str, ref_top: float, ref_bot: float):
    """Render a single glyph and return feature dict or None."""
    canvas_w, canvas_h = 64, 64
    img = Image.new("L", (canvas_w, canvas_h), 0)
    draw = ImageDraw.Draw(img)
    draw.text((16, 16), ch, fill=255, font=font)
    arr = np.asarray(img, dtype=np.float32)
    ys, xs = np.where(arr >= 36.0)
    if len(ys) < 2:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = arr[y0:y1, x0:x1] / 255.0
    gw = x1 - x0
    gh = y1 - y0
    ref_h = max(1.0, ref_bot - ref_top)

    grid = resample_bilinear(crop, GRID_H, GRID_W)
    vec = normalize_vec(grid)
    bin_mask = (crop >= 0.35).astype(np.uint8)
    holes = count_holes(bin_mask)

    aspect_q8 = int(round(min(65535.0, (gw / float(gh)) * 256.0)))
    y_top_q8 = int(round(max(-1024.0, min(1024.0, ((y0 - ref_top) / ref_h) * 256.0))))
    y_bot_q8 = int(round(max(-1024.0, min(1024.0, ((y1 - ref_top) / ref_h) * 256.0))))

    return {
        "codepoint": ord(ch),
        "vec": vec,
        "aspect_q8": aspect_q8,
        "y_top_q8": y_top_q8,
        "y_bot_q8": y_bot_q8,
        "holes": holes,
    }


def measure_font_ref(font: ImageFont.FreeTypeFont) -> tuple[float, float]:
    """Measure reference cap-top and baseline-bottom using 'HXM0'."""
    img = Image.new("L", (128, 64), 0)
    draw = ImageDraw.Draw(img)
    draw.text((16, 16), "HXM0", fill=255, font=font)
    arr = np.asarray(img, dtype=np.float32)
    ys, _ = np.where(arr >= 48.0)
    if len(ys) == 0:
        return 16.0, 30.0
    return float(ys.min()), float(ys.max()) + 1.0


def build_atlas(out_path: Path, system_fonts: bool = False, quiet: bool = False) -> dict:
    """Write the atlas and its manifest next to it; return the manifest."""
    if system_fonts:
        fonts = [p for p in CANDIDATE_FONTS if os.path.isfile(p)]
        if not fonts:
            raise RuntimeError("No candidate TrueType fonts found on disk")
    else:
        fonts = pinned_font_paths()

    by_cp: dict[int, list[dict]] = {}
    raw_count = 0

    for fp in fonts:
        for sz in FONT_SIZES:
            try:
                font = ImageFont.truetype(fp, sz)
            except OSError:
                if not system_fonts:
                    raise
                continue
            ref_top, ref_bot = measure_font_ref(font)
            for ch in CHARSET:
                feat = render_glyph(font, ch, ref_top, ref_bot)
                if feat is None:
                    continue
                raw_count += 1
                cp = feat["codepoint"]
                bucket = by_cp.setdefault(cp, [])
                # Deduplicate near-identical shapes for the same codepoint
                dup = False
                for ex in bucket:
                    cos = float(np.dot(feat["vec"], ex["vec"]))
                    if (
                        cos >= 0.965
                        and abs(feat["aspect_q8"] - ex["aspect_q8"]) <= 28
                        and feat["holes"] == ex["holes"]
                        and abs(feat["y_top_q8"] - ex["y_top_q8"]) <= 32
                        and abs(feat["y_bot_q8"] - ex["y_bot_q8"]) <= 32
                    ):
                        dup = True
                        break
                if not dup:
                    bucket.append(feat)

    templates = []
    for cp in sorted(by_cp.keys()):
        templates.extend(by_cp[cp])

    # Pre-sort by aspect_q8 ascending so Zig runtime needs zero sorting on load.
    templates.sort(key=lambda t: (t["aspect_q8"], t["codepoint"]))

    # Binary format FSOA v3 (little-endian, pre-sorted by aspect, SoA quantized i8 + 4x8 coarse):
    # Header (16 bytes): magic "FSOA", version u16=3, grid_w u16=12, grid_h u16=16,
    #                    reserved u16=0, count u32
    # Section 1 — Meta SoA (count * 12 bytes):
    #   codepoint: u32, aspect_q8: u16, y_top_q8: i16, y_bot_q8: i16, holes: u8, pad: u8
    # Section 2 — Coarse 4x8 SoA (count * 32 bytes):
    #   32 * i8 (3x2 block-averaged from 12x16, zero-mean unit-L2, quantized * 256)
    # Section 3 — Fine 12x16 SoA (count * 192 bytes):
    #   192 * i8 quantized as round(clamp(v * 256.0, -127.0, 127.0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sHHHHI", b"FSOA", 3, GRID_W, GRID_H, 0, len(templates)))
        for t in templates:
            f.write(
                struct.pack(
                    "<IHhhBB",
                    t["codepoint"],
                    t["aspect_q8"],
                    t["y_top_q8"],
                    t["y_bot_q8"],
                    t["holes"],
                    0,
                )
            )
        for t in templates:
            g = t["vec"].reshape(GRID_H, GRID_W)
            coarse = g.reshape(8, 2, 4, 3).mean(axis=(1, 3)).reshape(-1)
            coarse = coarse - float(np.mean(coarse))
            cnorm = float(np.linalg.norm(coarse))
            if cnorm > 1e-6:
                coarse = coarse / cnorm
            qc = np.round(np.clip(coarse * 256.0, -127.0, 127.0)).astype(np.int8)
            f.write(qc.tobytes())
        for t in templates:
            q = np.round(np.clip(t["vec"] * 256.0, -127.0, 127.0)).astype(np.int8)
            f.write(q.tobytes())

    font_hashes: dict[str, str] = {}
    font_entries = []
    for fp in fonts:
        if fp not in font_hashes:
            font_hashes[fp] = sha256_file(fp)
        name = os.path.basename(fp) if not system_fonts else fp
        font_entries.append({"file": name, "sha256": font_hashes[fp]})
    manifest = {
        "format": "FSOA v3",
        "atlas_sha256": sha256_file(out_path),
        "atlas_bytes": out_path.stat().st_size,
        "templates": len(templates),
        "font_source": "system" if system_fonts else "pinned",
        "fonts": font_entries,
        "font_sizes": FONT_SIZES,
        "grid": [GRID_W, GRID_H],
        "charset_sha256": hashlib.sha256(CHARSET.encode("utf-8")).hexdigest(),
        "build_env": build_env(),
    }
    manifest_path_for(out_path).write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if not quiet:
        size_kb = out_path.stat().st_size / 1024.0
        print(
            f"Built {out_path}: {len(templates)} unique templates "
            f"(from {raw_count} rendered across {len(fonts)} fonts x {len(FONT_SIZES)} sizes, "
            f"{len(by_cp)} codepoints, {size_kb:.1f} KiB) sha256={manifest['atlas_sha256']}"
        )
    return manifest


def check_atlas(atlas_path: Path = DEFAULT_ATLAS) -> int:
    """0 = committed atlas verified and a rebuild matches it; 1 = mismatch;
    3 = atlas and fonts match the manifest, but this machine's Pillow/FreeType/numpy
    differ from the manifest's, so a rebuild can't be compared byte for byte."""
    mpath = manifest_path_for(atlas_path)
    if not atlas_path.is_file() or not mpath.is_file():
        print(f"missing {atlas_path} or {mpath}")
        return 1
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    actual = sha256_file(atlas_path)
    if actual != manifest.get("atlas_sha256"):
        print(f"{atlas_path.name} does not match its manifest: {actual} != {manifest.get('atlas_sha256')}")
        return 1
    if manifest.get("font_source") != "pinned":
        print("the manifest comes from a --system-fonts build; rebuild with the pinned fonts")
        return 1
    if [e.get("file") for e in manifest.get("fonts", [])] != PINNED_FONTS:
        print("the manifest's font list differs from PINNED_FONTS")
        return 1
    for entry in manifest["fonts"]:
        fp = FONTS_DIR / entry["file"]
        if not fp.is_file() or sha256_file(fp) != entry.get("sha256"):
            print(f"pinned font missing or changed: {entry['file']}")
            return 1
    here = build_env()
    want = manifest.get("build_env", {})
    diff = [f"{k} {want.get(k)} (manifest) vs {v} (here)" for k, v in here.items() if want.get(k) != v]
    if diff:
        print("atlas and pinned fonts match the manifest, but a rebuild can't be compared here: " + "; ".join(diff))
        print(f"to compare, install: {pip_pins(manifest)}")
        return 3
    with tempfile.TemporaryDirectory() as td:
        rebuilt = build_atlas(Path(td) / "atlas.fsoa", quiet=True)
    if rebuilt["atlas_sha256"] != manifest["atlas_sha256"]:
        print(
            f"rebuild differs: {rebuilt['atlas_sha256']} ({rebuilt['templates']} templates) "
            f"!= {manifest['atlas_sha256']} ({manifest['templates']} templates)"
        )
        return 1
    print(f"atlas OK: rebuild reproduces {manifest['atlas_sha256']} ({manifest['templates']} templates)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", type=Path, default=DEFAULT_ATLAS, help="atlas path (default zig_ocr/atlas.fsoa)")
    ap.add_argument("--system-fonts", action="store_true", help="use installed system fonts instead of zig_ocr/fonts/")
    ap.add_argument("--check", action="store_true", help="verify the atlas against its manifest and rebuild it to compare")
    ap.add_argument("--pip-pins", action="store_true", help="print the Pillow/numpy pins recorded in the manifest")
    args = ap.parse_args(argv)
    if args.pip_pins:
        print(pip_pins(json.loads(manifest_path_for(args.out).read_text(encoding="utf-8"))))
        return 0
    if args.check:
        return check_atlas(args.out)
    build_atlas(args.out, system_fonts=args.system_fonts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
