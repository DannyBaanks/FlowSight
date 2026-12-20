"""Round trips through bytes, ASCII, CLI and the read-only MCP endpoint."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flowsight_pixels as px


def noise(w, h):
    return Image.fromarray(np.random.default_rng(812).integers(0, 256, (h, w, 4), dtype="uint8"))


@pytest.mark.parametrize("size", [(1, 1), (1, 513), (1025, 1), (263, 229), (641, 359)])
def test_round_trip(size, tmp_path):
    im = noise(*size)
    im.putpixel((0, 0), (37, 221, 4, 0))
    packet = px.pack(im)
    assert packet == px.pack(im)
    assert len(packet) <= len(im.tobytes()) + px.HEADER.size
    for name, data in [("binary", packet), ("text", px.armor(packet))]:
        path = tmp_path / name
        path.write_bytes(data)
        decoded = px.read_image(path)
        assert decoded.size == size
        assert decoded.tobytes() == im.tobytes()
    assert px._undeltas(px._deltas(im), *size).tobytes() == im.tobytes()


def test_packet_integrity():
    blob = px.pack(noise(8, 8))
    for bad in (b"", blob[:-1], blob[:9] + bytes(32) + blob[41:],
                blob[:4] + b"\xff\xff" + blob[6:], blob[:8] + b"\xff" + blob[9:]):
        with pytest.raises(px.ERRORS):
            px.unpack(bad)
    with pytest.raises(ValueError):
        px._undeltas(px._deltas(noise(64, 64)), 1, 1)


@pytest.mark.parametrize("size", [(97, 211), (1, 1050), (1783, 1)])
def test_approximation_reports_real_error_and_residual_position(size):
    im = noise(*size)
    for budget in (256, 580, 2048):
        text = px.text_map(im, budget=budget)
        assert len(text) <= budget and text.isascii()
        header = text.splitlines()[0].split()
        assert header[7] == "APPROX"
        decoded = px.render(text)
        err = np.abs(np.array(im, dtype=int) - np.asarray(decoded))
        assert header[9] == f"mae={err.mean():.3f}"
        assert header[10] == f"max={err.max()}"
        x, y = map(int, header[11][3:].split(","))
        assert err[y, x].max() == err.max()
        with pytest.raises(ValueError):
            px.text_map(im, budget=budget, exact=True)


def test_exact_literal_palette_and_constant():
    im = noise(100, 100)
    text = px.text_map(im, (20, 13, 5, 4), exact=True)
    assert "EXACT RGBA8\nhex" in text
    assert px.render(text).tobytes() == im.crop((20, 13, 25, 17)).tobytes()
    im = Image.new("RGBA", (101, 111), (27, 48, 36, 0))
    assert px.render(px.text_map(im, exact=True)).tobytes() == im.tobytes()
    im.putpixel((6, 6), (245, 245, 0, 255))
    text = px.text_map(im, (0, 0, 10, 10), exact=True)
    assert "0=1b302400 1=f5f500ff" in text
    assert px.render(text).tobytes() == im.crop((0, 0, 10, 10)).tobytes()
    with pytest.raises(ValueError):
        px.render(text[:-1])


def test_bit_order_and_all_planes():
    im = noise(15, 12)
    raw = np.zeros((9, 10, 4), dtype=np.uint8)
    for c, channel in enumerate("RGBA"):
        for bit in range(8):
            s = px.plane(im, (4, 3, 10, 9), channel, bit)
            bits = np.array([list(r) for r in s.splitlines()[1:]], dtype=np.uint8)
            raw[:, :, c] |= bits << bit
    assert raw.tobytes() == im.crop((4, 3, 14, 12)).tobytes()
    with pytest.raises(ValueError):
        px.plane(im, (0, 0, 15, 12), "G", 3, 40)
    with pytest.raises(ValueError):
        px.point(im, -1, 0)


def test_cli_real_jpeg_no_clobber(tmp_path):
    source = tmp_path / "photo.jpg"
    noise(139, 119).convert("RGB").save(source, quality=92)
    original = px.read_image(source)
    packet = tmp_path / "data.fsp"
    out = tmp_path / "out.png"
    assert px.main(["pack", str(source), str(packet), "--text"]) == 0
    assert px.main(["rebuild", str(packet), str(out)]) == 0
    assert px.read_image(out).tobytes() == original.tobytes()
    assert px.main(["pack", str(source), str(source)]) == 2
    assert px.read_image(source).tobytes() == original.tobytes()
    assert px.main(["rebuild", str(source), str(tmp_path/"bad.png")]) == 2
    assert not (tmp_path/"bad.png").exists()


def test_mcp(tmp_path):
    from flowsight_mcp import flowsight_inspect_lossless as inspect
    src = tmp_path / "photo.png"
    im = noise(712, 534)
    im.save(src)
    opts = dict(image_path=str(src), mode="pixels")
    summary = inspect(**opts, max_chars=400)
    assert len(summary) <= 400 and "APPROX" in summary
    assert inspect(**opts, query="point", x=35, y=21) == px.point(im, 35, 21)
    assert inspect(**opts, query="plane", w=4, h=2, channel="B", bit=1) == px.plane(im, (0, 0, 4, 2), "B", 1)
    assert inspect(**opts, query="region", x=711, w=2).startswith("DENY")
    assert inspect(**opts, exact=True).startswith("DENY")
    region = inspect(**opts, query="region", x=5, y=8, w=8, h=8, exact=True)
    assert px.render(region).tobytes() == im.crop((5, 8, 13, 16)).tobytes()


@pytest.mark.parametrize("pattern", ["random", "sparse", "solid"])
def test_16bit_lossless_including_invisible_rgb(tmp_path, pattern):
    import cv2
    a = np.zeros((73, 81, 4), np.uint16)
    if pattern == "random":
        a[:] = np.random.default_rng(44).integers(0, 65536, a.shape, dtype=np.uint16)
    if pattern != "solid":
        a[10, 11] = [65534, 33333, 1, 0]
    source = tmp_path / "deep.png"
    assert cv2.imwrite(str(source), a)
    im = px.read_image(source)
    packet = px.pack(im)
    recovered = px.unpack(packet)
    assert isinstance(recovered, px.Raster16)
    out = cv2.imdecode(np.frombuffer(px.png_bytes(recovered), np.uint8), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(a, out)
    assert px._undeltas(px._deltas(im), *im.size, deep=True).tobytes() == im.tobytes()
    assert px.render(px.text_map(im, (10, 9, 4, 4), exact=True)).tobytes() == im.crop((10, 9, 14, 13)).tobytes()
    for budget in (256, 512, 2048):
        text = px.text_map(im, budget=budget)
        assert len(text) <= budget
        assert px.render(text).size == im.size
    if pattern != "solid":
        assert "#00018235fffe0000" in px.point(im, 11, 10)
        assert px.plane(im, (11, 10, 1, 1), "B", 15).endswith("\n1")


def test_split16_rejects_nested_containers():
    hi = np.asarray(noise(90, 60), dtype=np.uint16)
    packet = px.pack(px.Raster16(hi * 257))
    assert packet[8] == px.SPLIT16
    bad = bytearray(packet)
    bad[px.HEADER.size + 4 + 8] = px.SPLIT16
    with pytest.raises(ValueError):
        px.unpack(bad)
