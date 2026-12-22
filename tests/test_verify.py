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
