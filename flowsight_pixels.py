"""FlowSight pixel probes. Lossless RGBA storage and bounded, renderable text maps.

FSP1: big-endian magic, width, height, codec, SHA256 of dimensions + RGBA8/16,
then the payload. The optional text transport is one FSP85 line. Neither
container is a copy of the camera file. No EXIF rotation or color management.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
from PIL import Image, features

HEADER = struct.Struct(">4sHHB32s")
RAW, DELTA, PNG, WEBP, RAW16, DELTA16, SPLIT16 = range(7)
NAMES = ("raw", "delta-zlib", "png", "webp-lossless", "raw16", "delta-zlib16", "split16")
SYMBOLS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz@#"
MAX_PIXELS = 16_777_216
MAX_TEXT = 16_384
MAX_BYTES = HEADER.size + MAX_PIXELS * 8
ARMOR = b"FSP85 "


def _size(w, h):
    if not (1 <= w <= 8192 and 1 <= h <= 8192 and w*h <= MAX_PIXELS):
        raise ValueError("expected 1..8192 per side, at most 16777216 pixels")
    return w, h


class Raster16:
    """Pillow does not expose four 16-bit channels. Keep all samples in NumPy."""
    depth = 16

    def __init__(self, pixels):
        self.height, self.width, channels = pixels.shape
        self.size = _size(self.width, self.height)
        if channels != 4 or pixels.dtype != np.uint16:
            raise ValueError("expected 16-bit RGBA")
        self.pixels = pixels

    def tobytes(self):
        return self.pixels.astype(">u2", copy=False).tobytes()

    def crop(self, box):
        x, y, r, b = box
        return Raster16(self.pixels[y:b, x:r])

    def getpixel(self, xy):
        x, y = xy
        return self.pixels[y, x].tolist()

    def getchannel(self, name):
        return self.pixels[:, :, "RGBA".index(name)]

    def preview(self):
        return Image.fromarray((self.pixels >> 8).astype(np.uint8))


def _decode16(stream):
    import cv2
    with Image.open(stream, formats=["PNG"]) as probe:
        size = _size(*probe.size)
        if getattr(probe, "is_animated", False):
            raise ValueError("expected one static frame")
        stream.seek(0)
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("oversized PNG")
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None or im.dtype != np.uint16 or im.shape[1::-1] != size:
        raise ValueError("invalid 16-bit PNG")
    return Raster16(cv2.cvtColor(im, cv2.COLOR_GRAY2RGBA if im.ndim == 2 else cv2.COLOR_BGRA2RGBA))


def png_bytes(im):
    if isinstance(im, Raster16):
        import cv2
        ok, data = cv2.imencode(".png", cv2.cvtColor(im.pixels, cv2.COLOR_RGBA2BGRA))
        if not ok:
            raise ValueError("PNG encoding failed")
        return data.tobytes()
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _decode(source, formats, expected=None):
    with Image.open(source, formats=formats) as im:
        _size(*im.size)
        if expected and im.size != expected:
            raise ValueError("inconsistent dimensions")
        if getattr(im, "is_animated", False):
            raise ValueError("expected one static frame")
        if im.mode not in ("1", "L", "LA", "P", "RGB", "RGBA"):
            raise ValueError(f"unsupported input mode {im.mode}")
        return im.convert("RGBA")


def armor(packet):
    # b85encode creates Python objects per group. Limit peak memory for photos.
    chunks = (base64.b85encode(packet[i:i+65536]) for i in range(0, len(packet), 65536))
    return ARMOR + b"".join(chunks) + b"\n"


def read_image(path, packet_only=False):
    """Accept an original raster, a verified binary packet or its text envelope."""
    with open(path, "rb") as stream:
        head = stream.read(len(ARMOR))
        stream.seek(0)
        if head.startswith(b"FSP1") or head == ARMOR:
            limit = MAX_BYTES * 5 // 4 + 10 if head == ARMOR else MAX_BYTES
            data = stream.read(limit + 1)
            if len(data) > limit:
                raise ValueError("oversized pixel packet")
            if head == ARMOR:
                encoded = data[len(ARMOR):].rstrip(b"\r\n")
                if len(encoded) % 5 == 1:
                    raise ValueError("incomplete Base85 group")
                data = b"".join(base64.b85decode(encoded[i:i+81920])
                                for i in range(0, len(encoded), 81920))
            return unpack(data)
        if packet_only:
            raise ValueError("rebuild expects an FSP1 or FSP85 packet")
        if head.startswith(b"\x89PNG") and stream.read(25)[24:25] == b"\x10":
            stream.seek(0)
            return _decode16(stream)
        stream.seek(0)
        return _decode(stream, ["PNG", "JPEG", "WEBP"])


def digest(im):
    sha = hashlib.sha256(struct.pack(">HH", *im.size))
    sha.update(im.tobytes())
    return sha.digest()


def _deltas(im):
    # Decorrelate R and B against G, then predict each byte from the left.
    # uint8 arithmetic is deliberately modulo 256, including hidden RGB at A=0.
    a = im.pixels.copy() if isinstance(im, Raster16) else np.array(im)
    a[:, :, 0] -= a[:, :, 1]
    a[:, :, 2] -= a[:, :, 1]
    a[:, 1:] -= a[:, :-1]
    planes = a.transpose(2, 0, 1)
    if a.dtype == np.uint16:
        # 8-bit colors expanded to 16 bits have identical high and low bytes.
        hi = (planes >> 8).astype(np.uint8)
        lo = planes.astype(np.uint8) - hi
        return zlib.compress(hi.tobytes() + lo.tobytes(), 6)
    return zlib.compress(planes.tobytes(), 6)


def _undeltas(payload, w, h, deep=False):
    limit = w*h*(8 if deep else 4)
    decoder = zlib.decompressobj()
    raw = decoder.decompress(payload, limit + 1)
    if len(raw) != limit or not decoder.eof or decoder.unused_data:
        raise ValueError("invalid residual stream")
    a = np.frombuffer(raw, dtype=np.uint8)
    if deep:
        hi, lo = np.split(a, 2)
        a = (hi.astype(np.uint16) << 8) | (lo + hi)
    a = a.reshape(4, h, w).cumsum(axis=2, dtype=a.dtype)
    a[0] += a[1]
    a[2] += a[1]
    return (Raster16 if deep else Image.fromarray)(a.transpose(1, 2, 0))


def pack(im):
    """Keep the smallest verified payload among available candidates."""
    w, h = _size(*im.size)
    if isinstance(im, Raster16):
        best = _deltas(im)
        codec = DELTA16
        if len(best) >= w*h*8:
            codec, best = RAW16, im.tobytes()
        # Two independent 8-bit packets. The second is a signed correction
        # modulo 256, so coarse pixels alone remain a usable preview.
        high = im.preview()
        coarse = pack(high)
        if 4 + len(coarse) + HEADER.size < len(best):
            low = im.pixels.astype(np.uint8) - np.asarray(high)
            fine = pack(Image.fromarray(low))
            if 4 + len(coarse) + len(fine) < len(best):
                codec, best = SPLIT16, struct.pack(">I", len(coarse)) + coarse + fine
        packet = HEADER.pack(b"FSP1", w, h, codec, digest(im)) + best
        unpack(packet)
        return packet
    if im.mode != "RGBA":
        raise ValueError("expected RGBA")
    reference = digest(im)
    best = im.tobytes()
    codec = RAW
    candidate = _deltas(im)
    if len(candidate) < len(best):
        codec, best = DELTA, candidate
    opaque = im.getextrema()[3] == (255, 255)
    src = im.convert("RGB") if opaque else im
    for kind, fmt in ((PNG, "PNG"), (WEBP, "WEBP")):
        if kind == WEBP and not features.check("webp"):
            continue
        buf = io.BytesIO()
        if kind == WEBP:
            src.save(buf, fmt, lossless=True, exact=True, method=4)
        else:
            src.save(buf, fmt, compress_level=6)
        candidate = buf.getvalue()
        if len(candidate) < len(best) and digest(_decode(buf, [fmt], im.size)) == reference:
            codec, best = kind, candidate
    packet = HEADER.pack(b"FSP1", w, h, codec, reference) + best
    unpack(packet)  # verify the actual decoder before returning anything
    return packet


def unpack(packet):
    if not HEADER.size <= len(packet) <= MAX_BYTES:
        raise ValueError("invalid packet length")
    magic, w, h, codec, reference = HEADER.unpack_from(packet)
    if magic != b"FSP1" or codec >= len(NAMES):
        raise ValueError("unknown pixel packet")
    _size(w, h)
    payload = packet[HEADER.size:]
    if len(payload) > w*h*(8 if codec >= RAW16 else 4):
        raise ValueError("payload larger than raw pixels")
    if codec == SPLIT16:
        split = 4 + int.from_bytes(payload[:4], "big")
        parts = (payload[4:split], payload[split:])
        for part in parts:
            if len(part) < HEADER.size or part[4:8] != packet[4:8] or part[8] >= RAW16:
                raise ValueError("expected two matching 8-bit packets")
        high, correction = (np.asarray(unpack(part)) for part in parts)
        im = Raster16((high.astype(np.uint16) << 8) | (high + correction))
    elif codec == RAW16:
        im = Raster16(np.frombuffer(payload, ">u2").reshape(h, w, 4).astype(np.uint16))
    elif codec == RAW:
        im = Image.frombytes("RGBA", (w, h), payload)
    elif codec in (DELTA, DELTA16):
        im = _undeltas(payload, w, h, codec == DELTA16)
    else:
        im = _decode(io.BytesIO(payload), ["PNG" if codec == PNG else "WEBP"], (w, h))
    if digest(im) != reference:
        raise ValueError("RGBA digest mismatch")
    return im


def _crop(im, box):
    x, y, w, h = box or (0, 0, *im.size)
    if min(x, y) < 0 or min(w, h) < 1 or x+w > im.width or y+h > im.height:
        raise ValueError("outside image, expected x y width height")
    return (x, y), im.crop((x, y, x+w, y+h)) if box else im


def point(im, x, y):
    _crop(im, (x, y, 1, 1))
    depth = getattr(im, "depth", 8)
    pixel = im.getpixel((x, y))
    bits = " ".join(f"{b:0{depth}b}" for b in pixel)
    color = "".join(f"{b:0{depth//4}x}" for b in pixel)
    return f"EXACT ({x},{y}) RGBA{depth} #{color} MSB..LSB {bits}"


def plane(im, box, channel, bit, budget=2048):
    (x, y), patch = _crop(im, box)
    depth = getattr(im, "depth", 8)
    if channel not in tuple("RGBA") or not 0 <= bit < depth:
        raise ValueError(f"expected R/G/B/A and bit 0..{depth-1}")
    title = f"EXACT {channel} bit={bit} (0=LSB) xy={x},{y} {patch.width}x{patch.height}"
    if len(title) + (patch.width+1)*patch.height > min(budget, MAX_TEXT):
        raise ValueError("bit plane exceeds budget, request a smaller region")
    a = np.asarray(patch.getchannel(channel))
    rows = ((a >> bit & 1) + ord("0")).astype(np.uint8).tobytes().decode("ascii")
    return title + "\n" + "\n".join(rows[i:i+patch.width] for i in range(0, len(rows), patch.width))


def _grid(pixels):
    """Return reversible table and rows, using literal RGBA for tiny or rich crops."""
    w, h = pixels.size
    raw = pixels.tobytes()
    table = {}
    step = 8 if isinstance(pixels, Raster16) else 4
    for i in range(0, len(raw), step):
        table.setdefault(raw[i:i+step], len(table))
        if len(table) > len(SYMBOLS):
            break
    if len(table) <= len(SYMBOLS) and (step*2+3)*len(table) + w*h < step*2*w*h:
        legend = " ".join(f"{SYMBOLS[j]}={p.hex()}" for p, j in table.items())
        codes = "".join(SYMBOLS[table[raw[i:i+step]]] for i in range(0, len(raw), step))
        return legend + "\n" + "\n".join(codes[i:i+w] for i in range(0, len(codes), w))
    return "hex\n" + "\n".join(raw[i:i+step*w].hex() for i in range(0, len(raw), w*step))


def _error(patch, restored):
    # Track the largest residual in original coordinates without materializing
    # an int16 difference array for a multi-megapixel photograph.
    total = 0
    peak = -1
    for y in range(0, patch.height, 128):
        band = (0, y, patch.width, min(y+128, patch.height))
        if isinstance(patch, Raster16):
            d = np.abs(patch.crop(band).pixels.astype(np.int32) - restored.crop(band).pixels)
        else:
            d = np.abs(np.asarray(patch.crop(band), dtype=np.int16) - np.asarray(restored.crop(band)))
        total += int(d.sum())
        maximum = int(d.max())
        if maximum > peak:
            peak = maximum
            dy, dx, _ = np.unravel_index(d.argmax(), d.shape)
            pos = int(dx), int(y+dy)
    return total/(patch.width*patch.height*4), peak, pos


def text_map(im, box=None, budget=2048, exact=False):
    """Complete ASCII packet within budget, or deny. Never truncate rows."""
    if not 256 <= budget <= MAX_TEXT:
        raise ValueError(f"expected 256..{MAX_TEXT} characters")
    (x, y), patch = _crop(im, box)
    w, h = patch.size
    prefix = f"FSM1 {x} {y} {w} {h}"
    deep = isinstance(patch, Raster16)
    depth = 16 if deep else 8
    solid = np.all(patch.pixels == patch.pixels[0, 0]) if deep else bool(patch.getcolors(1))
    if solid or w*h <= budget:
        grid = patch.crop((0, 0, 1, 1)) if solid else patch
        result = f"{prefix} {grid.width} {grid.height} EXACT RGBA{depth}\n" + _grid(grid)
        if len(result) <= budget:
            return result
    if exact:
        raise ValueError("exact map exceeds budget, request a smaller region or use pack")
    count = min(32, budget // 48)
    cells = max(1, budget - 96 - (19 if deep else 11)*count)
    preview = patch.preview() if deep else patch
    while cells > 0:
        scale = min(1.0, (cells/(w*h))**0.5)
        gw = max(1, min(cells, int(w*scale)))
        gh = max(1, min(cells//gw, int(h*scale)))
        grid = preview.resize((gw, gh), Image.Resampling.BOX)
        grid = grid.quantize(count, method=Image.Quantize.FASTOCTREE,
                             dither=Image.Dither.NONE).convert("RGBA")
        if deep:
            grid = Raster16(np.asarray(grid, dtype=np.uint16) * 257)
        body = _grid(grid)
        if len(body) + 96 <= budget:
            break
        cells = min(cells-1, int(cells*(budget-96)/len(body)))
    else:
        raise ValueError("increase map budget")
    restored = _expand(grid, w, h)
    mae, peak, (dx, dy) = _error(patch, restored)
    quality = f"APPROX RGBA{depth} mae={mae:.3f} max={peak} at={x+dx},{y+dy}" if peak else f"EXACT RGBA{depth}"
    result = f"{prefix} {gw} {gh} {quality}\n{body}"
    if len(result) > budget:
        raise ValueError("increase map budget")
    return result


def _expand(grid, w, h):
    # Cell-centred nearest-neighbor with the same tie rule as the web viewer.
    xs = ((2*np.arange(w)+1)*grid.width)//(2*w)
    ys = ((2*np.arange(h)+1)*grid.height)//(2*h)
    if isinstance(grid, Raster16):
        return Raster16(grid.pixels[ys[:, None], xs])
    return Image.fromarray(np.asarray(grid)[ys[:, None], xs])


def render(text):
    """Rebuild only from the ASCII map, without source pixels or external state."""
    if len(text) > MAX_TEXT + 2:
        raise ValueError("oversized text map")
    header, legend, *rows = text.splitlines()
    magic, x, y, w, h, gw, gh, status, mode, *_ = header.split()
    x, y, w, h, gw, gh = map(int, (x, y, w, h, gw, gh))
    _size(w, h)
    if (magic != "FSM1" or mode not in ("RGBA8", "RGBA16") or status not in ("APPROX", "EXACT")
            or min(x, y) < 0 or not 1 <= gw <= w or not 1 <= gh <= h or len(rows) != gh):
        raise ValueError("invalid map header")
    step = 8 if mode == "RGBA16" else 4
    if legend == "hex":
        if any(len(r) != step*2*gw for r in rows):
            raise ValueError("invalid hex row")
        raw = bytes.fromhex("".join(rows))
    else:
        table = {}
        for entry in legend.split():
            key, value = entry.split("=")
            if len(key) != 1 or key not in SYMBOLS or key in table or len(value) != step*2:
                raise ValueError("invalid legend")
            table[key] = bytes.fromhex(value)
        if any(len(r) != gw for r in rows) or not set("".join(rows)) <= table.keys():
            raise ValueError("invalid palette row")
        raw = b"".join(table[c] for row in rows for c in row)
    if len(raw) != gw*gh*step:
        raise ValueError("invalid RGBA bytes")
    if step == 8:
        grid = Raster16(np.frombuffer(raw, ">u2").reshape(gh, gw, 4).astype(np.uint16))
    else:
        grid = Image.frombytes("RGBA", (gw, gh), raw)
    return _expand(grid, w, h)


ERRORS = (OSError, ValueError, Image.DecompressionBombError, zlib.error, EOFError, SyntaxError)


def _write(path, data):
    # A destination must be new. No implicit overwrites, even via symlinks.
    with Path(path).open("xb") as f:
        f.write(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("pack", "rebuild", "render", "map", "point", "plane"):
        sp = sub.add_parser(action)
        sp.add_argument("source")
        if action in ("pack", "rebuild", "render"):
            sp.add_argument("output")
        if action == "pack":
            sp.add_argument("--text", action="store_true", help="ASCII Base85 transport for exact data")
        if action in ("map", "plane"):
            sp.add_argument("--box", nargs=4, type=int, metavar=("X", "Y", "W", "H"), required=action == "plane")
            sp.add_argument("--budget", type=int, default=2048)
        if action == "map":
            sp.add_argument("--exact", action="store_true")
        if action == "point":
            sp.add_argument("x", type=int)
            sp.add_argument("y", type=int)
        if action == "plane":
            sp.add_argument("channel", choices=list("RGBA"))
            sp.add_argument("bit", type=int)
    args = parser.parse_args(argv)
    try:
        if args.action == "render":
            with open(args.source, "rb") as src:
                im = render(src.read(MAX_TEXT+3).decode("ascii"))
        else:
            im = read_image(args.source, packet_only=args.action == "rebuild")
        if args.action in ("render", "rebuild"):
            _write(args.output, png_bytes(im))
            print(f"PNG {im.width}x{im.height} sha256_wh_rgba={digest(im).hex()}")
        elif args.action == "pack":
            packet = pack(im)
            codec = NAMES[HEADER.unpack_from(packet)[3]]
            data = armor(packet) if args.text else packet
            _write(args.output, data)
            print(f"EXACT {im.width}x{im.height} codec={codec} raw={im.width*im.height*getattr(im,'depth',8)//2} "
                  f"packet={len(packet)} written={len(data)} sha256_wh_rgba={digest(im).hex()}")
        elif args.action == "map":
            print(text_map(im, args.box, args.budget, args.exact))
        elif args.action == "point":
            print(point(im, args.x, args.y))
        else:
            print(plane(im, args.box, args.channel, args.bit, args.budget))
        return 0
    except ERRORS as e:
        print(f"DENY {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
