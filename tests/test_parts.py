"""Relational memory must remain optional, reversible and class-independent at proposal time."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import flowsight_mcp as mcp
import flowsight_memory as visual
import flowsight_parts as parts

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from parts_train import occupancy


def example(offset=0):
    grid = np.zeros((1280, 7, 7), np.float32)
    for i, z in enumerate(parts.ZONES):
        grid[int(z) + offset, i // 7, i % 7] = 1
    return grid


def records():
    return [
        (i, str(i), name, parts.encode(example(offset)), bytes([100] * 49))
        for i, (name, offset) in enumerate([("a", 0)] * 3 + [("b", 10)] * 3)
    ]


def test_geometry_and_missing_nodes():
    model = parts.fit(records())
    cells = parts.decode(parts.encode(example()))
    a = parts.match(model, cells)[0]
    b = parts.match(model, cells.reshape(7, 7, -1)[:, ::-1].reshape(49, -1))[0]
    assert a["label"] == b["label"] == "a" and b["mirror"]
    assert len(a["nodes"]) == 9 and len(a["edges"]) == 36
    assert len({c for _, c, _ in a["nodes"]}) == 9
    # Suppress the entire left column of roles, not just their coordinates.
    partial = parts.match(model, cells, parts.XY[:, 0] >= 2)[0]
    assert partial["missing"] == [0, 3, 6] and partial["label"] == "a"
    assert parts.match(model, cells, np.zeros(49, bool)) == []
    assert (
        parts.match(model, cells[np.random.default_rng(9).permutation(49)])[0][
            "coherence"
        ]
        < a["coherence"]
    )
    with pytest.raises(ValueError, match="duplicate"):
        parts.fit(records() * 2)


def test_disjoint_roles_do_not_form_edges():
    data = records()
    for i in range(3):
        mask = np.where(parts.ZONES == (0 if i == 0 else 8), 0, 100)
        data[i] = (*data[i][:4], bytes(mask.astype(np.uint8)))
    freq = parts.fit(data)[0]["a"][1]
    assert freq[0, 8] == 0 and freq[0, 1] == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "bad", [[], [1] * 49, [100] * 48, [101] * 49, [True] * 49, [0.5] * 49]
)
def test_invalid_masks(bad):
    with pytest.raises(ValueError):
        parts.mask_cells(bad)


def test_instance_not_neighbor():
    data = [
        {
            "id": 8,
            "bbox": [32, 0, 64, 64],
            "segmentation": [[32, 0, 64, 0, 64, 64, 32, 64]],
        },
        {
            "id": 3,
            "bbox": [0, 64, 12, 12],
            "segmentation": [[0, 64, 12, 64, 12, 76, 0, 76]],
        },
    ]
    mask, instance = occupancy(data, [32, 0, 64, 64])
    assert instance == 8 and mask[0] == 100 and mask[-1] == 0
    with pytest.raises(ValueError):
        occupancy(data, [100, 100, 65, 65])


def test_mcp_opt_in_and_forget(tmp_path, monkeypatch):
    path = str(tmp_path / "photo.png")
    Image.new("RGB", (96, 96), "red").save(path)
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(tmp_path / "private"))

    def extract(images, size):
        if size == 224:
            return np.stack([example() for _ in images])
        return np.ones((len(images), 1280, 14, 14), np.float32)

    monkeypatch.setattr(visual, "features", extract)
    box = [8, 8, 48, 48]
    mask = [100] * 49
    assert mcp.visual_teach(path, "ave", box, part_mask=mask).startswith("DENY")
    assert mcp.visual_teach(
        path, "ave", confirmed=True, scene=True, part_mask=mask
    ).startswith("DENY")
    assert not visual.folder().exists()
    old = visual.learn(path, "ave", box, confirmed=True)
    base = visual.recall(path, box)
    assert mcp.visual_recall(path, box, selector="parts").startswith("DENY")
    receipt = json.loads(mcp.visual_teach(path, "ave", box, True, part_mask=mask))
    assert receipt["id"] == old["id"] and receipt["status"] == "DUPLICATE"
    assert receipt["parts"] == parts.VERSION
    assert visual.recall(path, box) == base
    assert visual.recall(path, box, selector="parts")["parts"]["reason"] == "same_image"
    assert visual.recall(
        path, locator="grid", selector="parts", propose_only=True
    ) == visual.recall(path, locator="grid", propose_only=True)
    with visual.database(True) as db:
        db.execute("UPDATE part_maps SET cells=X'00'")
    assert mcp.visual_recall(path, box, selector="parts").startswith("DENY")
    assert visual.recall(path, box) == base
    visual.forget(receipt["id"], True)
    with visual.database() as db:
        for table in ("linked_views", "part_maps"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_reviewer_can_only_check_existing_choice():
    previous = {"label": "ave"}
    linked = {"label": "avión", "changed": True}
    strong = {"label": "ave", "margin": 0.04}
    candidate = {
        "label": "avión",
        "margin": 0.03,
        "coherence": 0.4,
        "score": 0.23,
        "nodes": [1] * 5,
    }
    assert parts.decide(previous, linked, candidate, strong) == "protect_object"
    assert parts.decide(previous, linked, strong, None) == "contradiction"
    weak = linked | {"changed": False, "reason": "weak_agreement", "support": 0.79}
    assert parts.decide(previous, weak, candidate, None) == "corroborated"
    assert (
        parts.decide(previous, weak, candidate | {"coherence": 0.01}, None) == "abstain"
    )


def test_stronger_new_crop_is_not_overruled_by_weaker_incumbent():
    previous = {"label": "cat"}
    linked = {"label": "clock", "changed": True}
    proposal = {"label": "clock", "margin": 0.12}
    for margin in (0.02, 0.08, 0.12):
        incumbent = {"label": "cat", "margin": margin}
        assert parts.decide(previous, linked, proposal, incumbent) == "abstain"
    assert (
        parts.decide(previous, linked, proposal, {"label": "cat", "margin": 0.18})
        == "protect_object"
    )
