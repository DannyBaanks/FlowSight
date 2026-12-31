"""Check perceptual relations, orientation, boundaries and the text-only API."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flowsight_relations as rel


def example():
    im = Image.new("RGBA", (800, 401), "#151515")
    im.paste("#ffd000", (96, 120, 160, 315))
    im.paste("#99eeff", (440, 45, 500, 212))
    return im


def test_geometry_colors_and_mirror():
    im = example()
    regions = rel.regions(im)
    assert len(regions) == 2
    a, b = sorted(regions, key=lambda r: r.center[0])
    for r, known in [(a, (96, 120, 64, 195)), (b, (440, 45, 60, 167))]:
        assert rel.iou(r.box, known) > .85
        assert r.axis == "vertical" and r.support >= 2 and r.mirror >= 90
        assert r.outline and all(0 <= x < im.width and 0 <= y < im.height for x, y in r.outline)
    assert a.colors[1] == "ffd000" and b.colors[1] == "99eeff"
    assert rel.link(a, b).startswith("right,above ")
    reflected = sorted(rel.regions(ImageOps.mirror(im)), key=lambda r: r.center[0])
    assert rel.link(reflected[1], reflected[0]).startswith("left,above ")
    assert all(r.axis == "horizontal" for r in rel.regions(im.transpose(Image.Transpose.ROTATE_90)))


def test_touching_and_offset_centers():
    a, b = rel.regions(example())
    a.box, b.box = (0, 0, 10, 10), (13, 14, 8, 5)
    assert rel.link(a, b) == "right,below box-gap=5.0px height-ratio=0.50"
    b.box = (10, 0, 10, 10)
    assert rel.link(a, b) == "right,same-y box-gap=0.0px height-ratio=1.00"


def test_diagonal():
    im = Image.new("RGB", (180, 160))
    ImageDraw.Draw(im).polygon([(20, 35), (35, 20), (145, 120), (130, 135)], "white")
    assert rel.regions(im)[0].axis == "diagonal"


def test_ignores_hidden_rgb_and_handles_deep_samples():
    im = example()
    deep = rel.px.Raster16(np.asarray(im, np.uint16)*257)
    assert rel.relations(deep) == rel.relations(im)
    im.putalpha(0)
    assert rel.regions(im) == []
    assert rel.regions(Image.new("RGB", (3, 10))) == []
    assert rel.regions(Image.new("RGB", (125, 60), "white")) == []


def test_compact_budget():
    im = Image.new("RGB", (440, 440), "black")
    for x in range(20, 410, 100):
        for y in range(20, 410, 100):
            im.paste("white", (x, y, x+45, y+65))
    packet = rel.relations(im, 512, 16)
    assert len(packet.encode("ascii")) <= 512 and packet.endswith("More omitted.")
    assert packet.count("centers:") == packet.count(" | vertical | ")-1
    assert packet == rel.relations(im, 512, 16)
    assert rel.relations(im, 16384, 16).count("centers:") == 15
    for budget in (511, 16385):
        with pytest.raises(ValueError):
            rel.relations(im, budget)
    for limit in (0, 17):
        with pytest.raises(ValueError):
            rel.regions(im, limit)


def test_nested_regions_only_fill_free_slots():
    # A wall with two windows and a door: the outer silhouette alone hides them.
    im = Image.new("RGB", (400, 300), "#a9c6dc")
    draw = ImageDraw.Draw(im)
    draw.rectangle((40, 50, 359, 279), "#e58f7b")
    inside = [(70, 90, 80, 70), (250, 90, 80, 70), (170, 170, 60, 100)]
    for x, y, w, h in inside:
        draw.rectangle((x, y, x+w-1, y+h-1), "#2b3a55")
    seen = lambda items: [any(rel.iou(r.box, box) > .8 for r in items) for box in inside]
    outer = rel.regions(im, 8)
    assert seen(outer) == [False]*3
    full = rel.regions(im, 8, nested=True)
    assert seen(full) == [True]*3
    assert full[:len(outer)] == outer
    assert rel.regions(im, len(outer), nested=True) == outer
    assert rel.regions(Image.new("RGB", (125, 60), "white"), nested=True) == []
    assert rel.relations(im, 2048, 8) == rel.describe(im.size, full)


def test_cli_and_mcp(tmp_path, capsys):
    from flowsight_mcp import flowsight_inspect_lossless as inspect
    path = str(tmp_path/"photo.png")
    example().save(path)
    packet = inspect(path, mode="pixels", query="relations", max_chars=512)
    assert packet.startswith("FSR1") and packet == rel.relations(example(), 512)
    assert inspect(path, query="relations").startswith("DENY")
    assert inspect(path, mode="pixels", query="relations", exact=True).startswith("DENY")
    assert inspect(path, mode="pixels", query="relations", max_chars=511).startswith("DENY")
    assert rel.main([path, "--budget", "512"]) == 0
    assert capsys.readouterr().out.rstrip() == packet
