import numpy as np
import pytest
from PIL import Image

import flowsight_memory as visual
import flowsight_verify as verify


def fake_encode(im, boxes):
    v = np.zeros((len(boxes), 1280), np.float32)
    for i, (x, y, w, h) in enumerate(boxes):
        v[i, i % 1280] = 1.0
    return v


def test_clamp_and_context_stay_inside():
    size = (100, 80)
    assert verify.clamp([-5, -5, 20, 20], size) == [0, 0, 15, 15]
    assert verify.clamp([90, 70, 30, 30], size) == [90, 70, 10, 10]
    assert verify.context([40, 40, 20, 20], size) == [30, 30, 40, 40]
    assert verify.context([0, 0, 100, 80], size) == [0, 0, 100, 80]


def test_embed_shape_and_empty():
    im = Image.new("RGB", (64, 64))
    x = verify.embed(im, [[0, 0, 10, 10], [5, 5, 20, 20]], fake_encode)
    assert x.shape == (2, verify.DIM) and x.dtype == np.float32
    assert verify.embed(im, [], fake_encode).shape == (0, verify.DIM)


def test_frozen_heads_and_unknown_class():
    heads = verify.model()
    assert len(heads) == 8
    w, b = next(iter(heads.values()))
    assert w.shape == (verify.DIM,) and not w.flags.writeable
    assert verify.probability(np.zeros((1, verify.DIM)), "sin ejemplos") is None
    p = verify.probability(np.zeros((2, verify.DIM)), next(iter(heads)))
    assert p.shape == (2,) and ((0 < p) & (p < 1)).all()


def test_weight_integrity(tmp_path, monkeypatch):
    path = tmp_path / "verify.json"
    path.write_text("{}")
    verify.model.cache_clear()
    monkeypatch.setattr(verify, "WEIGHTS", path)
    with pytest.raises(ValueError, match="checksum"):
        verify.model()
    verify.model.cache_clear()


def test_choose_switches_only_past_margin(monkeypatch):
    im = Image.new("RGB", (64, 64))
    w = np.zeros(verify.DIM, np.float32)
    monkeypatch.setattr(verify, "model", lambda: {"gato": (w, 0.0)})
    probs = iter([np.array([0.2, 0.9, 0.5]), np.array([0.5, 0.6, 0.5])])
    monkeypatch.setattr(verify, "probability", lambda x, label, heads=None: next(probs))
    top, pool = [0, 0, 30, 30], [[5, 5, 10, 10], [20, 20, 30, 30]]
    box, trace = verify.choose(im, "gato", top, pool, [0.0, 0.0], fake_encode)
    assert box == pool[0] and trace["changed"] and trace["previous"] == top
    box, trace = verify.choose(im, "gato", top, pool, [0.0, 0.0], fake_encode)
    assert box == top and not trace["changed"]
    box, trace = verify.choose(im, "perro", top, pool, [0.0, 0.0], fake_encode)
    assert box == top and trace["reason"] == "unsupported_label"


def test_recall_rejects_verify_with_hints(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGB", (32, 32)).save(path)
    with pytest.raises(ValueError, match="verify requires multiscale"):
        visual.recall(str(path), selector="verify", locator="multiscale", label="gato")


def test_windows_follow_object_size_and_cap():
    wins = verify.windows([10, 10, 20, 20], (200, 100))
    assert wins and len(wins) <= verify.MAX_WINDOWS * len(verify.SCALES)
    for x, y, w, h in wins:
        assert x >= 0 and y >= 0 and x + w <= 200 and y + h <= 100
    assert verify.windows([0, 0, 5, 5], (100, 100)) == [] or all(min(b[2:]) >= 12 for b in verify.windows([0, 0, 5, 5], (100, 100)))


def test_instances_dedup_and_limits(monkeypatch):
    im = Image.new("RGB", (100, 100))
    w = np.zeros(verify.DIM, np.float32)
    monkeypatch.setattr(verify, "model", lambda: {"gato": (w, 0.0)})
    monkeypatch.setattr(verify, "windows", lambda top, size: [[60, 60, 20, 20], [61, 61, 20, 20], [0, 60, 20, 20]])
    calls = iter([
        np.array([0.99, 0.96, 0.5]),  # pool
        np.array([0.9, 0.8, 0.7]),  # windows
        np.array([0.85, 0.79]),  # refined seeds
    ])
    monkeypatch.setattr(verify, "probability", lambda x, label, heads=None: next(calls))
    top = [0, 0, 30, 30]
    pool = [[2, 2, 28, 28], [40, 0, 20, 20], [70, 0, 20, 20]]
    out, trace = verify.instances(im, "gato", top, pool, fake_encode, lambda b: b)
    boxes = [o["box"] for o in out]
    assert [2, 2, 28, 28] not in boxes  # duplicates the main box
    assert [40, 0, 20, 20] in boxes and [60, 60, 20, 20] in boxes
    assert [0, 60, 20, 20] not in boxes  # refined probability below SEED_MIN
    assert trace["seeds"] == 2 and all(o["probability"] >= 0.8 for o in out)
    out, trace = verify.instances(im, "perro", top, pool, fake_encode, lambda b: b)
    assert out == [] and trace["reason"] == "unsupported_label"


def test_selector_stages():
    assert visual.selector_modes("ranked") == ("ranked", False, False, False)
    assert visual.selector_modes("hypotheses") == ("hypotheses", False, False, False)
    assert visual.selector_modes("edges") == ("ranked", False, True, False)
    assert visual.selector_modes("verify") == ("ranked", True, True, False)
    assert visual.selector_modes("instances") == ("ranked", True, True, True)
    assert visual.selector_modes("context") == (None, False, False, False)


def test_recall_rejects_instances_with_hints(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGB", (32, 32)).save(path)
    with pytest.raises(ValueError, match="instances requires multiscale"):
        visual.recall(str(path), selector="instances", locator="grid")


def test_auto_keeps_old_path_without_fitted_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(tmp_path / "empty"))
    assert visual.verify_ready() is False
    seen = {}

    def fake_locate(im, locator, fit):
        seen["locator"] = locator
        return [], {"locator": locator}, None

    monkeypatch.setattr(visual, "_locate", fake_locate)
    path = tmp_path / "a.png"
    Image.new("RGB", (64, 64)).save(path)
    result = visual.recall(str(path))
    assert seen["locator"] == "auto"
    assert "auto" not in result and result["status"] == "UNKNOWN"


def test_auto_switches_to_verify_when_ready(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(visual, "verify_ready", lambda: True)

    def fake_locate(im, locator, fit):
        seen["locator"] = locator
        return [], {"locator": locator}, None

    monkeypatch.setattr(visual, "_locate", fake_locate)
    monkeypatch.setattr(visual.linked, "read", lambda db, rows: [])
    monkeypatch.setattr(visual.parts, "read", lambda db, rows: [])
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(tmp_path / "empty"))
    path = tmp_path / "a.png"
    Image.new("RGB", (64, 64)).save(path)
    visual.recall(str(path))
    assert seen["locator"] == "multiscale"
    seen.clear()
    visual.recall(str(path), box=[0, 0, 32, 32])
    assert seen == {}  # a supplied box keeps the old path (no locator call)
