import numpy as np
import pytest
from PIL import Image

import flowsight_edges as edges
import flowsight_memory as visual


def test_moves_stay_inside_and_skip_noops():
    size = (100, 80)
    assert edges.move([10, 10, 40, 40], size, "left", 0.15) == [4, 10, 46, 40]
    assert edges.move([10, 10, 40, 40], size, "right", -0.30) == [10, 10, 28, 40]
    assert edges.move([0, 0, 40, 40], size, "left", 0.60) is None
    assert edges.move([10, 10, 9, 9], size, "top", -0.30) is None
    rows = edges.variants([0, 0, 100, 80], size)
    assert rows and all(step < 0 for _, step, _ in rows)
    for _, _, (x, y, w, h) in edges.variants([30, 20, 40, 30], size):
        assert x >= 0 and y >= 0 and x + w <= 100 and y + h <= 80


def test_combine_one_move_per_side_and_single():
    box, size = [20, 20, 40, 40], (100, 100)
    moves = [
        ("left", 0.15, None),
        ("left", 0.30, None),
        ("bottom", -0.15, None),
        ("top", 0.15, None),
    ]
    logits = np.array([1.0, 2.0, 0.5, -3.0])
    new, used = edges.combine(box, size, moves, logits, 0.0)
    assert used == {"bottom": -0.15, "left": 0.30}
    assert new == [8, 20, 52, 34]
    new, used = edges.combine(box, size, moves, logits, 0.0, single=True)
    assert used == {"left": 0.30} and new == [8, 20, 52, 40]
    assert edges.combine(box, size, moves, logits, 5.0) == (box, {})


def test_heat_regions_and_strips():
    field = ([0, 0, 100, 100], np.array([[1.0, 0.0], [0.0, 0.0]]))
    assert edges.region_heat(field, [0, 0, 50, 50]) == 1.0
    assert edges.region_heat(field, [0, 0, 100, 100]) == 0.25
    assert edges.region_heat(field, [200, 200, 210, 210]) == 0.0
    assert edges.strip([10, 10, 20, 20], [5, 10, 25, 20], "left") == [5, 10, 10, 30]
    assert edges.strip([10, 10, 20, 20], [10, 10, 20, 15], "bottom") == [10, 25, 30, 30]


def test_describe_and_frozen_model():
    im = Image.new("RGB", (64, 48), "white")
    im.paste((0, 0, 0), (16, 12, 48, 36))
    box = [14, 10, 36, 28]
    moves = edges.variants(box, im.size)
    n = len(moves) + 1
    field = ([0, 0, 64, 48], np.ones((4, 4)))
    x = edges.describe(im, box, moves, np.linspace(0.5, 0.6, n), np.zeros(n), field)
    assert x.shape == (len(moves), len(edges.FIELDS))
    assert np.isfinite(edges.scores(x)).all()
    assert edges.expand(x).shape == (len(moves), 2 * len(edges.FIELDS))
    mean, scale, w, threshold = edges.model()
    assert len(w) == 2 * len(edges.FIELDS) and not w.flags.writeable
    assert threshold == -0.5


def test_weight_integrity(tmp_path, monkeypatch):
    path = tmp_path / "edges.json"
    path.write_text("{}")
    edges.model.cache_clear()
    monkeypatch.setattr(edges, "WEIGHTS", path)
    with pytest.raises(ValueError, match="checksum"):
        edges.model()
    edges.model.cache_clear()


def test_refine_without_lessons_keeps_box():
    im = Image.new("RGB", (32, 32))
    rows = [{"label": "gato", "scene": 0, "positive": 1}]
    new, trace = edges.refine(
        im, [4, 4, 20, 20], "ave", rows, np.zeros((1, 1280), np.float32), None, None
    )
    assert new == [4, 4, 20, 20]
    assert trace["reason"] == "unsupported_label" and not trace["changed"]


def test_recall_rejects_edges_with_hints(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGB", (32, 32)).save(path)
    with pytest.raises(ValueError, match="edges requires multiscale"):
        visual.recall(str(path), selector="edges", locator="multiscale", label="gato")
    with pytest.raises(ValueError, match="edges requires multiscale"):
        visual.recall(str(path), selector="edges", locator="grid")
