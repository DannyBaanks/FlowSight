"""FSA1. A bounded coarse map with a 3x3 refinement for each '+' in reading order.

Only the encoder needs the learned ranking. A text-only recipient can render
the entire approximation from the packet. Exact samples stay in the source.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

import flowsight_pixels as px

FEATURES = ("contrast", "peak", "gain_mae", "gain_mse", "local_edge", "surround",
            "chroma", "chroma_change", "coarse_error", "fine_error")
MODEL = Path(__file__).with_name("focus_v1.json")


def weights():
    model = json.loads(MODEL.read_text(encoding="ascii"))
    vector = np.array(model["weights"], dtype=np.float64)
    if (model["features"] != list(FEATURES) or vector.shape != (len(FEATURES),)
            or not np.isfinite(vector).all()):
        raise ValueError("incompatible focus model")
    return vector


def _shape(w, h, cells):
    # Include the newline at the start of every row in the cost.
    best = None
    for rows in range(1, min(h, cells // 2) + 1):
        cols = min(w, cells // rows - 1)
        if cols < 1:
            continue
        ratio = (cols*h)/(rows*w)
        score = cols*rows * min(ratio, 1/ratio)**0.4
        if best is None or score > best[0]:
            best = score, cols, rows
    return best[1:]


def _nearest(a, colors):
    flat = a.reshape(-1, 4).astype(np.int32)
    result = np.empty(len(flat), np.uint8)
    for i in range(0, len(flat), 512):
        dist = flat[i:i+512, None] - colors
        result[i:i+512] = np.sum(dist*dist, axis=2).argmin(axis=1)
    return result.reshape(a.shape[:-1])


def _tiles(a, n):
    h, w, c = a.shape
    return a.reshape(h//n, n, w//n, n, c).transpose(0, 2, 1, 3, 4).reshape(-1, n, n, c)


def _features(samples, coarse, fine):
    # All measurements come from the image. Labels exist only in the trainer.
    a = _tiles(samples, 6).astype(np.float64)
    small = _tiles(fine, 3).repeat(2, axis=1).repeat(2, axis=2)
    residual = np.abs(a - coarse.reshape(-1, 1, 1, 4))
    detailed = np.abs(a - small)
    axes = (1, 2, 3)
    c, f = residual.mean(axes), detailed.mean(axes)
    edge = sum(np.abs(np.diff(a, axis=k)).mean(axes) for k in (1, 2))
    bg = np.asarray(Image.fromarray(coarse).resize(
        (max(1, coarse.shape[1]//3), max(1, coarse.shape[0]//3)), Image.Resampling.BOX
    ).resize((coarse.shape[1], coarse.shape[0]), Image.Resampling.BILINEAR))
    surround = np.abs(coarse.astype(float) - bg).mean(axis=2).ravel()
    chroma = np.ptp(a[:, :, :, :3], axis=3)
    return np.column_stack((
        a.std(axis=(1, 2)).mean(axis=1), residual.max(axes), c-f,
        ((residual**2 - detailed**2).mean(axes))/255, edge, surround,
        chroma.mean((1, 2)), chroma.std((1, 2)), c, f,
    )) / 255


class Plan:
    """Shared input, palette and cost accounting for all policies."""
    def __init__(self, im, budget=2048):
        if not 512 <= budget <= px.MAX_TEXT:
            raise ValueError("focus budget must be 512..16384 characters")
        if min(im.size) < 3:
            raise ValueError("use map for images smaller than 3 pixels per side")
        self.budget = budget
        self.w, self.h = px._size(*im.size)
        preview = im.preview() if isinstance(im, px.Raster16) else im
        if preview.mode != "RGBA":
            preview = preview.convert("RGBA")
        n = min(32, budget//64)
        # Derive one common palette independently of the allocation strategy.
        sample = preview.copy() if max(im.size) <= 384 else preview.resize(
            tuple(max(1, round(s*384/max(im.size))) for s in im.size), Image.Resampling.BOX)
        if sample.getextrema()[3] == (255, 255):
            sample = sample.convert("RGB")
        quant = sample.quantize(n, dither=Image.Dither.NONE).convert("RGBA")
        self.colors = np.array(sorted(color for _, color in quant.getcolors(256)), dtype=np.uint8)
        self.legend = " ".join(f"{px.SYMBOLS[i]}={bytes(rgb).hex()}" for i, rgb in enumerate(self.colors))
        remaining = budget - len(self.legend) - 48
        self.cols, self.rows = _shape(self.w//3, self.h//3, remaining//4)
        self.uc, self.ur = _shape(self.w, self.h, remaining)
        self.k = min(self.cols*self.rows, (remaining - (self.cols+1)*self.rows)//10)

        def scaled(c, r):
            return np.asarray(preview.resize((c, r), Image.Resampling.BOX))
        self.uniform = _nearest(scaled(self.uc, self.ur), self.colors)
        self.base = _nearest(scaled(self.cols, self.rows), self.colors)
        self.fine = _nearest(scaled(3*self.cols, 3*self.rows), self.colors)
        self.features = _features(scaled(6*self.cols, 6*self.rows),
                                  self.colors[self.base], self.colors[self.fine])

    def picks(self, vector):
        scores = self.features @ vector
        return np.argsort(-scores, kind="stable")[:self.k]

    def encode(self, selected=None):
        """None gives a uniform grid. Refinements cost precisely ten characters."""
        grid = self.uniform if selected is None else self.base
        rows, cols = grid.shape
        lines = [f"FSA1 {self.w} {self.h} {cols} {rows} APPROX RGBA8", self.legend]
        alphabet = np.frombuffer(px.SYMBOLS.encode(), dtype="S1")
        codes = alphabet[grid]
        if selected is not None:
            ids = np.sort(selected)
            if len(ids) != self.k or len(set(ids)) != self.k or ids[0] < 0 or ids[-1] >= grid.size:
                raise ValueError("invalid refinement indices")
            # A constant patch can be represented by its own single symbol.
            # It may differ from the original coarse color. Keep that change.
            tiles = _tiles(self.fine[:, :, None], 3).reshape(-1, 9)
            codes.flat[ids] = alphabet[tiles[ids, 0]]
            ids = ids[np.any(tiles[ids] != tiles[ids, :1], axis=1)]
            codes.flat[ids] = b"+"
        lines.extend(row.tobytes().decode("ascii") for row in codes)
        if selected is not None:
            lines.extend(row.tobytes().decode("ascii") for row in alphabet[tiles[ids]])
        text = "\n".join(lines)
        if len(text) > self.budget:
            raise ValueError("focus map exceeds budget")
        return text


def focus(im, budget=2048):
    plan = Plan(im, budget)
    return plan.encode(plan.picks(weights()))


def landmarks(im, budget=512):
    """Summarize strong local deviations before palette reduction. No class labels."""
    from PIL import ImageFilter
    from scipy import ndimage

    if not 256 <= budget <= px.MAX_TEXT:
        raise ValueError("landmark budget must be 256..16384 characters")
    preview = im.preview() if isinstance(im, px.Raster16) else im
    w, h = px._size(*preview.size)
    scale = min(1, 160/max(w, h))
    cols, rows = max(1, round(w*scale)), max(1, round(h*scale))
    sample = preview.convert("RGBA").resize((cols, rows), Image.Resampling.BOX)
    # Composite on neutral grey so invisible colors cannot create landmarks.
    rgb = Image.alpha_composite(Image.new("RGBA", sample.size, "#808080"), sample).convert("RGB")
    pixels = np.asarray(rgb)
    bg = np.asarray(rgb.filter(ImageFilter.GaussianBlur(4)), np.int16)
    delta = np.abs(pixels-bg).mean(axis=2)
    mask = delta >= max(16., np.percentile(delta, 99))
    padded = np.pad(mask, 2)
    closed = ndimage.binary_closing(padded, iterations=2)[2:-2, 2:-2]
    labels, _ = ndimage.label(closed)
    lines = [f"FSL1 {w} {h} APPROX RGB8 over grey. Local contrast, not object IDs.",
             "x,y,w,h pixels from top left | peak/255 | mean RGB top/mid/bottom | most chromatic RGB"]
    regions = []
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        selected = (labels[box] == i) & mask[box]
        if selected.sum() >= 3:
            regions.append((delta[box][selected].max(), box))
    for peak, (y, x) in sorted(regions, key=lambda pair: -pair[0]):
        crop = rgb.crop((x.start, y.start, x.stop, y.stop))
        bands = crop.resize((1, 3), Image.Resampling.BOX)
        means = "/".join(bytes(color).hex() for color in np.asarray(bands))
        colors = pixels[y, x].reshape(-1, 3)
        vivid = colors[np.ptp(colors, axis=1).argmax()].tobytes().hex()
        left, top = x.start*w//cols, y.start*h//rows
        width, height = x.stop*w//cols-left, y.stop*h//rows-top
        line = f"{left},{top},{width},{height} | {peak:.0f} | {means} | {vivid}"
        if len("\n".join([*lines, line])) > budget:
            break
        lines.append(line)
    return "\n".join(lines)


def decode_grid(text):
    if not text.isascii() or len(text.removesuffix("\n").removesuffix("\r")) > px.MAX_TEXT:
        raise ValueError("invalid or oversized ASCII focus map")
    header, legend, *lines = text.splitlines()
    magic, w, h, cols, rows, status, mode = header.split()
    w, h, cols, rows = map(int, (w, h, cols, rows))
    px._size(w, h)
    if ((magic, status, mode) != ("FSA1", "APPROX", "RGBA8") or
            not 1 <= cols <= w or not 1 <= rows <= h or len(lines) < rows):
        raise ValueError("invalid focus header")
    table = {}
    for item in legend.split():
        code, value = item.split("=")
        if len(code) != 1 or code not in px.SYMBOLS or code in table or len(value) != 8:
            raise ValueError("invalid focus palette")
        table[code] = list(bytes.fromhex(value))
    base = lines[:rows]
    extra = lines[rows:]
    if (any(len(line) != cols for line in base) or any(len(line) != 9 for line in extra)
            or sum(r.count("+") for r in base) != len(extra)
            or not set("".join(base)) <= table.keys() | {"+"}
            or not set("".join(extra)) <= table.keys()):
        raise ValueError("invalid focus cells")
    cells = np.array([table.get(key, [0]*4) for row in base for key in row], np.uint8)
    grid = cells.reshape(rows, cols, 4)
    if extra:
        if cols*3 > w or rows*3 > h:
            raise ValueError("refinements smaller than one pixel")
        grid = grid.repeat(3, axis=0).repeat(3, axis=1)
        indices = (i for i, code in enumerate("".join(base)) if code == "+")
        for i, line in zip(indices, extra):
            y, x = divmod(i, cols)
            patch = np.array([table[key] for key in line], np.uint8).reshape(3, 3, 4)
            grid[3*y:3*y+3, 3*x:3*x+3] = patch
    return w, h, grid


def render(text):
    w, h, grid = decode_grid(text)
    return px._expand(Image.fromarray(grid), w, h)


def vector(text):
    """Describe the decoded mosaic as integer, nonoverlapping ISyVG paths."""
    w, h, grid = decode_grid(text)
    rows, cols = grid.shape[:2]

    def boundaries(size, n):
        # Invert pixel-centre sampling, including exact half-pixel ties.
        return [(2*i*size + n-1)//(2*n) for i in range(n+1)]

    xs, ys = boundaries(w, cols), boundaries(h, rows)
    program = [f"CANVAS {w} {h}", "COLOR #00000000"]
    active = {}
    for y in range(rows + 1):
        spans = {}
        if y < rows:
            if ys[y] == ys[y+1]:
                continue
            row = grid[y]
            stops = np.flatnonzero(np.any(row[1:] != row[:-1], axis=1)) + 1
            start = 0
            for stop in [*stops, cols]:
                if xs[stop] > xs[start] and row[start, 3]:
                    key = xs[start], xs[stop], row[start].tobytes().hex()
                    spans[key] = active.pop(key, ys[y])
                start = stop
        for (left, right, color), top in active.items():
            program.extend((f"FILL #{color}", f"MOVE {left} {top}",
                            f"LINE {right} {top}", f"LINE {right} {ys[y]}",
                            f"LINE {left} {ys[y]}", "CLOSE"))
            if len(program) > 20000:
                raise ValueError("ISyVG operation limit exceeded, lower the map budget")
        active = spans
    return "\n".join(program) + "\n"


def main(argv=None):
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("map", "render", "vector", "landmarks"):
        sp = sub.add_parser(action)
        sp.add_argument("source")
        if action == "landmarks":
            sp.add_argument("--budget", type=int, default=512)
            continue
        sp.add_argument("output")
        if action == "map":
            sp.add_argument("--budget", type=int, default=2048)
            sp.add_argument("--policy", choices=("learned", "uniform", "contrast", "gain_mae"),
                            default="learned")
    args = parser.parse_args(argv)
    try:
        if args.action == "landmarks":
            print(landmarks(px.read_image(args.source), args.budget))
            return 0
        if args.action == "map":
            p = Plan(px.read_image(args.source), args.budget)
            if args.policy == "uniform":
                packet = p.encode()
            else:
                scores = weights() if args.policy == "learned" else np.eye(
                    len(FEATURES))[FEATURES.index(args.policy)]
                packet = p.encode(p.picks(scores))
            data = packet.encode("ascii")
        else:
            with open(args.source, "rb") as src:
                packet = src.read(px.MAX_TEXT+3).decode("ascii")
            data = px.png_bytes(render(packet)) if args.action == "render" else vector(packet).encode("ascii")
        px._write(args.output, data)
        print(f"FSA1 APPROX {args.action} bytes={len(data)}")
        return 0
    except px.ERRORS as e:
        print(f"DENY {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
