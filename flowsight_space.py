"""FSD1. Reversible RGBA bit planes and optional aligned axial depth in mm.

Rows start at the top left. Each bit layer is packed MSB first in pixel then
RGBA order, low layers first, padded to a byte. Depth is a separate big-endian
uint16 plane. Zero means unknown. Camera axes are right, down, forward.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct
import sys
import zlib

import cv2
import numpy as np
from PIL import Image

import flowsight_pixels as px
import flowsight_relations as rel

HEADER = struct.Struct(">4sHHBB4d")
MAX_BYTES = px.MAX_PIXELS*11 + 4096


@dataclass
class Scene:
    image: Image.Image | px.Raster16
    depth: np.ndarray | None = None
    camera: tuple[float, float, float, float] | None = None

    def __post_init__(self):
        w, h = px._size(*self.image.size)
        if not isinstance(self.image, px.Raster16) and self.image.mode != "RGBA":
            raise ValueError("expected RGBA")
        if (self.depth is None) != (self.camera is None):
            raise ValueError("supply both aligned depth and camera")
        if self.depth is not None:
            if self.depth.shape != (h, w) or self.depth.dtype != np.uint16:
                raise ValueError("depth must be aligned uint16 millimeters")
            fx, fy, cx, cy = self.camera
            if not (1e-4 <= fx <= 1e8 and 1e-4 <= fy <= 1e8 and
                    abs(cx) <= 1e7 and abs(cy) <= 1e7):
                raise ValueError("invalid camera parameters")

    @property
    def bits(self):
        return getattr(self.image, "depth", 8)

    @property
    def pixels(self):
        return self.image.pixels if self.bits == 16 else np.asarray(self.image)

    def xyz(self, x, y):
        px._crop(self.image, (x, y, 1, 1))
        if self.depth is None or self.depth[y, x] == 0:
            return None
        z = int(self.depth[y, x])
        fx, fy, cx, cy = self.camera
        return ((x+.5-cx)*z/fx, (y+.5-cy)*z/fy, z)

    def point(self, x, y):
        xyz = self.xyz(x, y)
        pos = "XYZ=UNKNOWN" if xyz is None else "XYZ_mm=(%.3f,%.3f,%d) supplied-Z" % xyz
        return px.point(self.image, x, y) + "\n" + pos


def depth_png(path):
    with open(path, "rb") as src:
        header = src.read(26)
        if header[:8] != b"\x89PNG\r\n\x1a\n" or header[24:] != b"\x10\0":
            raise ValueError("use a 16-bit grayscale PNG of axial depth in millimeters")
        src.seek(0)
        with Image.open(src, formats=["PNG"]) as im:
            px._size(*im.size)
            if getattr(im, "is_animated", False):
                raise ValueError("expected one depth frame")
            return np.array(im, dtype=np.uint16)


def pack(scene):
    """Encode one bit layer at a time. No raster or original file is embedded."""
    w, h = scene.image.size
    camera = scene.camera or (0.,)*4
    header = HEADER.pack(b"FSD1", w, h, scene.bits, int(scene.depth is not None), *camera)
    encoder = zlib.compressobj()
    body = bytearray(header)
    a = scene.pixels
    for bit in range(scene.bits):
        # Stripe boundaries are byte-aligned even for odd widths.
        for row in range(0, h, 256):
            plane = (a[row:row+256] >> bit) & 1
            body.extend(encoder.compress(np.packbits(plane)))
    if scene.depth is not None:
        body.extend(encoder.compress(scene.depth.astype(">u2").tobytes()))
    body.extend(encoder.flush())
    body.extend(hashlib.sha256(body).digest())
    return bytes(body)


def unpack(packet):
    if not HEADER.size+32 < len(packet) <= MAX_BYTES:
        raise ValueError("invalid FSD1 length")
    data = memoryview(packet)
    if hashlib.sha256(data[:-32]).digest() != data[-32:]:
        raise ValueError("FSD1 checksum mismatch")
    magic, w, h, bits, metric, *camera = HEADER.unpack_from(packet)
    px._size(w, h)
    if magic != b"FSD1" or bits not in (8, 16) or metric not in (0, 1) or (not metric and any(camera)):
        raise ValueError("invalid FSD1 header")
    length = (w*h+1)//2
    limit = bits*length+metric*w*h*2
    decoder = zlib.decompressobj()
    raw = decoder.decompress(data[HEADER.size:-32], limit+1)
    if len(raw) != limit or not decoder.eof or decoder.unused_data:
        raise ValueError("invalid FSD1 plane stream")
    planes = np.frombuffer(raw, np.uint8, count=bits*length).reshape(bits, length)
    if w*h % 2 and (planes[:, -1] & 15).any():
        raise ValueError("invalid FSD1 padding")
    rgba = np.zeros(h*w*4, np.uint16 if bits == 16 else np.uint8)
    for plane in planes[::-1]:
        for start in range(0, length, 1 << 18):
            chunk = plane[start:start+(1 << 18)]
            dest = rgba[start*8:(start+len(chunk))*8]
            dest <<= 1
            dest |= np.unpackbits(chunk, count=len(dest))
    rgba = rgba.reshape(h, w, 4)
    image = px.Raster16(rgba) if bits == 16 else Image.fromarray(rgba)
    if not metric:
        return Scene(image)
    depth = np.frombuffer(raw, ">u2", offset=length*bits).reshape(h, w).astype(np.uint16)
    return Scene(image, depth, tuple(camera))


def read(path, *, packet_only=False):
    with open(path, "rb") as src:
        if src.read(4) == b"FSD1":
            src.seek(0)
            return unpack(src.read(MAX_BYTES+1))
    if packet_only:
        raise ValueError("expected FSD1")
    return Scene(px.read_image(path))


def _region_depth(scene, region):
    x, y, w, h = region.box
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.array(region.outline, np.int32)-(x, y)], 1)
    z = scene.depth[y:y+h, x:x+w][mask != 0]
    valid = z[z != 0]
    if not len(valid):
        return None
    return float(np.median(valid)), round(100*len(valid)/len(z))


def describe(scene, budget=2048, limit=6):
    if not 512 <= budget <= px.MAX_TEXT:
        raise ValueError("spatial budget must be 512..16384")
    im = scene.image
    metric = scene.depth is not None
    lines = [f"FSD1 {im.width}x{im.height} RGBA{scene.bits} EXACT bits | APPROX contours xywh_px"]
    if metric:
        fx, fy, cx, cy = scene.camera
        lines += [f"SUPPLIED axial Z mm, 0 unknown. fx,fy,cx,cy={fx:g},{fy:g},{cx:g},{cy:g} px.",
                  "XYZ right/down/forward mm. Center at median Z. WH assumes front-facing flat box."]
    else:
        lines += ["Z=UNKNOWN. No metric dimensions from RGB alone.",
                  "IF upright, equal real height and front-facing: Z_i/Z_ref=h_ref/h_i. Hypothesis only."]
    ref = None
    for i, region in enumerate(rel.regions(im, limit), 1):
        x, y, w, h = region.box
        line = (f"R{i} {x},{y},{w},{h} {region.axis} RGB=#{region.colors[1]} "
                f"votes={region.support}/5")
        if metric:
            info = _region_depth(scene, region)
            if info:
                z, coverage = info
                line += (f" XYZ=({(x+w/2-cx)*z/fx:.1f},{(y+h/2-cy)*z/fy:.1f},{z:.1f})"
                         f" WH=({w*z/fx:.1f},{h*z/fy:.1f}) valid={coverage}%")
            else:
                line += " XYZ=UNKNOWN"
        elif region.axis == "vertical" and region.support >= 3:
            if ref is None:
                ref = i, h
            line += f" IF Z/Z_R{ref[0]}={ref[1]/h:.3f}"
        if len("\n".join(lines+[line]))+15 > budget:
            lines.append("More omitted.")
            break
        lines.append(line)
    if len(lines) == 3:
        lines.append("No stable contours.")
    return "\n".join(lines)


def export_ply(scene, output, step=1):
    """Export only known samples. Preserve integer raster indices and RGBA."""
    if scene.depth is None or not 1 <= step <= 8192:
        raise ValueError("PLY needs supplied Z and step 1..8192")
    count = np.count_nonzero(scene.depth[::step, ::step])
    if not count:
        raise ValueError("no sampled depth")
    color_type = "uchar" if scene.bits == 8 else "ushort"
    head = ["ply", "format binary_little_endian 1.0", "comment XYZ mm right down forward",
            f"element vertex {count}", "property float x", "property float y", "property float z",
            "property ushort u", "property ushort v"]
    head.extend(f"property {color_type} {channel}" for channel in ("red", "green", "blue", "alpha"))
    head.append("end_header")
    colors = scene.pixels
    fx, fy, cx, cy = scene.camera
    dtype = [("xyz", "<f4", 3), ("uv", "<u2", 2), ("rgba", f"<u{scene.bits//8}", 4)]
    with Path(output).open("xb") as dst:
        dst.write(("\n".join(head)+"\n").encode("ascii"))
        for v in range(0, scene.image.height, step):
            u = np.flatnonzero(scene.depth[v, ::step])*step
            z = scene.depth[v, u].astype(float)
            points = np.empty(len(u), dtype)
            points["xyz"] = np.column_stack(((u+.5-cx)*z/fx, (v+.5-cy)*z/fy, z))
            points["uv"][:, 0] = u
            points["uv"][:, 1] = v
            points["rgba"] = colors[v, u]
            dst.write(points.tobytes())
    return count


# This second PLY profile is an exact bit volume, independent of camera geometry.
# Vertices with a zero nibble are absent. Color attributes use 0 or 255 for display.
VOXEL = np.dtype([("xyz", "<f4", 3), ("bits", "u1", 4)])


def _voxel_header(w, h, bits, digest, count):
    return (f"ply\nformat binary_little_endian 1.0\ncomment FSB1 {w} {h} {bits} {digest}\n"
            f"element vertex {count}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "property uchar alpha_bit\nend_header\n").encode("ascii")


def bit_volume(scene, output):
    """Export a sparse, reversible PLY. Z here is bit index, never distance."""
    w, h = scene.image.size
    rgba = scene.pixels.reshape(-1, 4)
    present = np.bitwise_or.reduce(rgba, axis=1)
    count = sum(np.count_nonzero(present & (1 << k)) for k in range(scene.bits))
    header = _voxel_header(w, h, scene.bits, px.digest(scene.image).hex(), count)
    with Path(output).open("xb") as dst:
        dst.write(header)
        for k in range(scene.bits):
            for start in range(0, w*h, 65536):
                ids = np.flatnonzero(present[start:start+65536] & (1 << k))+start
                rows = np.empty(len(ids), VOXEL)
                rows["xyz"][:, 0] = ids % w
                rows["xyz"][:, 1] = ids // w
                rows["xyz"][:, 2] = k
                rows["bits"] = ((rgba[ids] >> k) & 1)*255
                dst.write(rows.tobytes())
    return count


def from_volume(path):
    """Read the strict FlowSight FSB1 profile, with no external source pixels."""
    with Path(path).open("rb") as src:
        lines = [src.readline(256) for _ in range(12)]
        _, _, sw, sh, sb, digest = lines[2].decode("ascii").split()
        w, h = px._size(int(sw), int(sh))
        _, _, sc = lines[3].split()
        count, bits = int(sc), int(sb)
        if (bits not in (8, 16) or not 0 <= count <= w*h*bits or
                b"".join(lines) != _voxel_header(w, h, bits, digest, count)):
            raise ValueError("invalid FSB1 PLY header")
        rgba = np.zeros((h*w, 4), np.uint16 if bits == 16 else np.uint8)
        last = -1
        for start in range(0, count, 65536):
            n = min(count-start, 65536)
            rows = np.frombuffer(src.read(n*VOXEL.itemsize), dtype=VOXEL, count=n)
            xyz, flags = rows["xyz"], rows["bits"]
            if (not np.isfinite(xyz).all() or (xyz < 0).any() or (xyz >= [w, h, bits]).any()
                    or (xyz != np.floor(xyz)).any() or ((flags != 0) & (flags != 255)).any()
                    or not flags.any(axis=1).all()):
                raise ValueError("invalid FSB1 vertex")
            x, y, k = xyz.astype(np.int64).T
            order = (k*h+y)*w+x
            if order[0] <= last or (np.diff(order) <= 0).any():
                raise ValueError("unordered or repeated FSB1 vertex")
            last = order[-1]
            values = ((flags & 1) << k[:, None]).astype(rgba.dtype)
            np.bitwise_or.at(rgba, y*w+x, values)
        if src.read(1):
            raise ValueError("extra FSB1 data")
    pixels = rgba.reshape(h, w, 4)
    im = px.Raster16(pixels) if bits == 16 else Image.fromarray(pixels)
    if px.digest(im).hex() != digest:
        raise ValueError("FSB1 pixel digest mismatch")
    return im


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("pack", "rebuild", "point", "describe", "ply", "volume", "unvolume"):
        sp = sub.add_parser(name)
        sp.add_argument("source")
        if name in ("pack", "rebuild", "ply", "volume", "unvolume"):
            sp.add_argument("output")
        if name == "pack":
            sp.add_argument("--depth-mm")
            sp.add_argument("--camera", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"))
        elif name == "point":
            sp.add_argument("x", type=int)
            sp.add_argument("y", type=int)
        elif name == "describe":
            sp.add_argument("--budget", type=int, default=2048)
        elif name == "ply":
            sp.add_argument("--step", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        if args.action == "unvolume":
            image = from_volume(args.source)
            px._write(args.output, px.png_bytes(image))
            print(f"EXACT sha256_wh_rgba={px.digest(image).hex()}")
            return 0
        if args.action == "pack":
            scene = Scene(px.read_image(args.source), depth_png(args.depth_mm) if args.depth_mm else None,
                          tuple(args.camera) if args.camera else None)
            data = pack(scene)
            copy = unpack(data)
            if (px.digest(scene.image) != px.digest(copy.image) or scene.camera != copy.camera
                    or not np.array_equal(scene.depth, copy.depth)):
                raise ValueError("round trip mismatch")
            px._write(args.output, data)
            print(f"FSD1 RGBA{scene.bits} EXACT bytes={len(data)} Z={'supplied' if scene.camera else 'unknown'}")
            return 0
        scene = read(args.source, packet_only=args.action in ("rebuild", "ply"))
        if args.action == "volume":
            print(f"FSB1 voxels={bit_volume(scene, args.output)} Z=bit_index")
        elif args.action == "rebuild":
            px._write(args.output, px.png_bytes(scene.image))
            print(f"EXACT sha256_wh_rgba={px.digest(scene.image).hex()}")
        elif args.action == "ply":
            print(f"PLY points={export_ply(scene, args.output, args.step)} XYZ_mm")
        elif args.action == "point":
            print(scene.point(args.x, args.y))
        else:
            print(describe(scene, args.budget))
        return 0
    except px.ERRORS as exc:
        print(f"DENY {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
