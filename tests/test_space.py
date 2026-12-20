"""Independent pixel and geometry checks for FlowSight volumes."""
import hashlib
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flowsight_space as sp
from bench.space_pairs import project, WORLDS


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize("size", [(1, 1), (9, 257), (260, 257)])
def test_roundtrip(bits, size, tmp_path):
    w, h = size
    rgba = np.random.default_rng(34).integers(0, 2**bits, (h, w, 4), dtype=f"uint{bits}")
    rgba[0, 0] = [1, 2, 4, 0]  # preserve invisible RGB
    im = sp.px.Raster16(rgba) if bits == 16 else Image.fromarray(rgba)
    scene = sp.Scene(im)
    packet = sp.pack(scene)
    assert sp.unpack(packet).image.tobytes() == im.tobytes()
    assert sp.unpack(packet).xyz(0, 0) is None
    file = tmp_path/"voxel.ply"
    sp.bit_volume(scene, file)
    assert sp.from_volume(file).tobytes() == im.tobytes()
    with pytest.raises(FileExistsError):
        sp.bit_volume(scene, file)


def test_bit_order_and_sparse_volume(tmp_path):
    mono = sp.Scene(Image.new("RGBA", (1, 1), (1, 2, 4, 8)))
    data = sp.pack(mono)
    assert zlib.decompress(data[sp.HEADER.size:-32]) == bytes([128,64,32,16,0,0,0,0])
    file = tmp_path/"v.ply"
    assert sp.bit_volume(mono, file) == 4
    vertices = file.read_bytes().split(b"end_header\n")[1]
    assert struct.unpack_from("<fffBBBB", vertices) == (0, 0, 0, 255, 0, 0, 0)
    empty = tmp_path/"zero.ply"
    assert sp.bit_volume(sp.Scene(Image.new("RGBA",(1,1))), empty) == 0
    assert sp.from_volume(empty).getpixel((0, 0)) == (0, 0, 0, 0)


def test_same_projection_distinct_worlds(tmp_path):
    a, b = (project(params) for params in WORLDS.values())
    assert a.image.tobytes() == b.image.tobytes()
    assert sp.pack(a) != sp.pack(b)
    assert a.xyz(88, 120)[2] == b.xyz(232, 120)[2] == 1500
    assert a.xyz(232, 120)[2] == b.xyz(88, 120)[2] == 3000
    restored = sp.unpack(sp.pack(a))
    np.testing.assert_array_equal(restored.depth, a.depth)
    assert restored.camera == a.camera
    a.depth[0, 0] = 0
    assert a.xyz(0, 0) is None
    file = tmp_path/"known.ply"
    assert sp.export_ply(a, file) == a.image.width*a.image.height-1
    body = file.read_bytes().split(b"end_header\n")[1]
    x, y, z, u, v, *rgba = struct.unpack_from("<fffHHBBBB", body)
    assert (u,v) == (1,0)
    assert (x,y,z) == pytest.approx(a.xyz(u,v))
    assert tuple(rgba) == a.image.getpixel((u,v))
    with pytest.raises(ValueError):
        sp.export_ply(sp.Scene(a.image), tmp_path/"invented.ply")
    unknown = sp.describe(sp.Scene(a.image))
    assert "Z=UNKNOWN" in unknown and "IF " in unknown and " WH=" not in unknown


def test_corruption_and_limits(tmp_path):
    a = project(WORLDS["a"])
    data = sp.pack(a)
    for invalid in (data[:-1], b"?", data+b"!", b"!" + data[1:]):
        with pytest.raises(ValueError):
            sp.unpack(invalid)
    for payload in (zlib.compress(b"bad"), zlib.compress(b"\0"*500000)):
        raw = data[:sp.HEADER.size]+payload
        with pytest.raises(ValueError):
            sp.unpack(raw + hashlib.sha256(raw).digest())
    for wrong in [(0, 1, 0, 1), (1, 1, float("nan"), 1), None]:
        with pytest.raises(ValueError):
            sp.Scene(a.image, a.depth, wrong)
    with pytest.raises(ValueError):
        sp.Scene(a.image, a.depth[1:], a.camera)
    with pytest.raises(ValueError):
        a.xyz(-1, 0)
    file = tmp_path/"bits.ply"
    sp.bit_volume(sp.Scene(Image.new("RGBA", (2, 1), "white")), file)
    raw = file.read_bytes()
    for i, bad in enumerate((raw[:-1], raw+b"x", raw[:-16]+raw[-32:-16], raw[:-1]+b"\x01")):
        path = tmp_path/f"bad{i}"
        path.write_bytes(bad)
        with pytest.raises(ValueError):
            sp.from_volume(path)


def test_cli_and_mcp(tmp_path):
    from flowsight_mcp import flowsight_inspect_lossless as inspect
    a = project(WORLDS["a"])
    image, depth, packet, out = (str(tmp_path/n) for n in ["im.png","z.png","im.fsd","out.png"])
    a.image.save(image)
    Image.fromarray(a.depth).save(depth)
    with pytest.raises(ValueError):
        sp.depth_png(image)
    args = ["pack", image, packet, "--depth-mm", depth, "--camera", "240", "240", "160", "120"]
    assert sp.main(args) == 0
    assert sp.main(args) == 2
    assert sp.main(["rebuild", packet, out]) == 0
    assert sp.px.read_image(out).tobytes() == a.image.tobytes()
    assert inspect(packet, mode="pixels", query="spatial", max_chars=512) == sp.describe(a, 512)
    assert "XYZ_mm" in inspect(packet, mode="pixels", query="xyz", x=88, y=120)
    assert inspect(packet, mode="pixels", query="point") == sp.px.point(a.image, 0, 0)
    assert inspect(image, mode="pixels", query="spatial", exact=True).startswith("DENY")
    assert inspect(image, query="xyz").startswith("DENY")
