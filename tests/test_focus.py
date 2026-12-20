"""Adaptive text representation. Decoding must never consult the original or model."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flowsight_focus as fs


def sample(w=240, h=180):
    return Image.fromarray(np.random.default_rng(9).integers(0, 256, (h, w, 4), np.uint8))


@pytest.mark.parametrize("w,h,budget", [(3, 3, 512), (3, 1400, 1024), (8192, 3, 16384),
                                        (233, 181, 2048), (256, 256, 16384)])
def test_packet(w, h, budget, monkeypatch):
    im = sample(w, h)
    plan = fs.Plan(im, budget)
    ids = plan.picks(fs.weights())
    text = plan.encode(ids)
    assert text == fs.focus(im, budget)
    monkeypatch.setattr(fs, "MODEL", Path("absent"))
    assert len(text.encode("ascii")) <= budget
    assert len(plan.encode()) <= budget
    assert text.count("+") <= plan.k
    # Independent reconstruction by expanding *both* candidates, then choosing
    # pixels. Also validates the trainer's additive gain calculation at ties.
    mask = np.zeros_like(plan.base)
    mask.flat[ids] = 1

    def expand(a):
        return np.asarray(fs.px._expand(Image.fromarray(a), w, h))

    expected = np.where(expand(mask)[:, :, None], expand(plan.colors[plan.fine]),
                        expand(plan.colors[plan.base]))
    np.testing.assert_array_equal(fs.render(text), expected)
    np.testing.assert_array_equal(fs.render(plan.encode()), expand(plan.colors[plan.uniform]))


def test_constant_patches_cost_one_symbol():
    plan = fs.Plan(Image.new("RGBA", (240, 180), "purple"))
    assert plan.k > 0
    text = plan.encode(plan.picks(fs.weights()))
    assert "+" not in text
    assert fs.render(text).getcolors() == [(240*180, (128, 0, 128, 255))]


def test_invalid():
    im = sample()
    for budget in [511, 16385]:
        with pytest.raises(ValueError):
            fs.focus(im, budget)
    with pytest.raises(ValueError):
        fs.focus(sample(1, 5))
    text = fs.focus(im)
    for bad in [text[:-1], text+"\n000000000", text.replace("+", "?", 1),
                text.replace("APPROX", "EXACT"), text.replace("FSA1", "FSM1"),
                text.replace("240", "99999", 1), text.replace("0=", "é=", 1),
                "FSA1 1 1 1 1 APPROX RGBA8\n0=01020304\n+\n000000000",
                "a"*16385]:
        with pytest.raises(ValueError):
            fs.render(bad)


def test_deep():
    original = fs.px.Raster16(np.full((6, 6, 4), 0xabcd, dtype=np.uint16))
    assert fs.focus(original) == fs.focus(original.preview())


def test_vector():
    packet = "FSA1 7 5 2 2 APPROX RGBA8\n0=ffffffff 1=ff00ffff\n01\n01"
    drawing = fs.vector(packet)
    assert drawing.count("CLOSE") == 2
    assert "MOVE 0 0\nLINE 3 0\nLINE 3 5" in drawing
    assert "MOVE 3 0\nLINE 7 0\nLINE 7 5" in drawing
    checker = "FSA1 80 80 80 80 APPROX RGBA8\n0=ffffffff 1=ff00ffff\n"
    with pytest.raises(ValueError, match="operation limit"):
        fs.vector(checker + "\n".join(["01"*40, "10"*40]*40))


def test_mcp_and_cli(tmp_path):
    from flowsight_mcp import flowsight_inspect_lossless as inspect
    src, out, png, vec = map(str, (tmp_path / x for x in ("in.png", "out", "out.png", "art")))
    sample().save(src)
    text = inspect(src, mode="pixels", query="focus", max_chars=768)
    assert text.startswith("FSA1") and len(text) <= 768
    assert inspect(src, mode="pixels", query="focus", exact=True).startswith("DENY")
    assert inspect(src, query="focus").startswith("DENY")
    assert inspect(src, mode="pixels", query="landmarks", exact=True).startswith("DENY")
    assert inspect(src, mode="pixels", query="landmarks", max_chars=256) == fs.landmarks(sample(), 256)
    assert fs.main(["map", src, out, "--budget", "768"]) == 0
    assert fs.main(["map", src, out]) == 2
    assert Path(out).read_text() == text
    assert fs.main(["render", out, png]) == 0
    assert fs.px.read_image(png).tobytes() == fs.render(text).tobytes()
    assert fs.main(["vector", out, vec]) == 0
    assert Path(vec).read_text() == fs.vector(text)


def test_landmarks_use_local_colors_and_boundaries():
    im = Image.new("RGBA", (160, 90), "black")
    im.paste("red", (96, 18, 101, 32))
    im.paste("yellow", (5, 5, 20, 9))
    text = fs.landmarks(im, 256)
    assert len(text) <= 256 and "ffff00" in text
    assert "ff0000" in fs.landmarks(im)
    im.putalpha(0)
    assert len(fs.landmarks(im).splitlines()) == 2
    with pytest.raises(ValueError):
        fs.landmarks(im, 255)
