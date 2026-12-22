"""Local controls for context selection and the snapshot gate. No network or weights."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import flowsight_mcp as mcp
import flowsight_memory as v
import flowsight_selection as selection

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import selection_eval as gate

LEFT = [0, 0, 32, 32]
RIGHT = [32, 0, 32, 32]


def test_activation_overlap_and_guard():
    grid = np.zeros((2, 4, 8))
    grid[0, :, 4:] = 1
    boxes = [LEFT, RIGHT]
    np.testing.assert_allclose(
        selection.activation_overlap(boxes, (64, 32), grid, np.array([1.0, 0.0])),
        [0, 1],
    )
    np.testing.assert_allclose(
        selection.activation_overlap(boxes, (64, 32), grid, np.zeros(2)), [0, 0]
    )
    rows = [
        {"box": json.dumps(b), "label": name, "positive": 1, "scene": 0}
        for b, name in zip(boxes, ["cat", "dog"])
    ]
    scores = np.array([[0.7, 0.9], [0.7, 0.5]])
    candidates = {
        j: {
            "box": b,
            "rank_score": 0.7 - 0.02 * j,
            "similarity": 0.7,
            "against": 0,
            "against_id": None,
        }
        for j, b in enumerate(boxes)
    }

    def pick():
        return selection.choose(
            candidates, (64, 32), grid, rows, np.eye(2), scores, [0]
        )

    # A hot patch alone is insufficient to displace the original box.
    idx, trace = pick()
    assert idx == 0 and trace["challenger"]["box"] == RIGHT and not trace["changed"]
    scores[1, 0] = 0.72
    assert pick()[0] == 1
    # A previous false positive on the alternative should demote it.
    grid[:] = 0
    scores[1, 0] = 0.78
    candidates[1].update(similarity=0.78)
    assert pick()[0] == 1
    candidates[1].update(against_id=8, against=0.73)
    idx, trace = pick()
    assert idx == 0
    assert trace["previous"]["negative_penalty"] == 0


def test_competing_regions_and_shape():
    rows = [
        {"box": json.dumps(LEFT), "label": "a", "positive": 1, "scene": 0},
        {"box": json.dumps(RIGHT), "label": "b", "positive": 1, "scene": 0},
    ]
    boxes = [LEFT, [8, 0, 32, 16]]
    candidates = {
        i: {
            "box": b,
            "rank_score": 0.9 - i * 0.1,
            "similarity": 0.9,
            "against": 0,
            "against_id": None,
        }
        for i, b in enumerate(boxes)
    }
    _, t = selection.choose(
        candidates,
        (64, 32),
        np.zeros((2, 2, 4)),
        rows,
        np.eye(2),
        np.array([[0.9, 0.5], [0.8, 0.95]]),
        [0],
    )
    assert t["previous"]["competition"] > 0
    assert t["previous"]["neighbours"] > 0
    assert t["previous"]["geometry"] == 1


def report():
    def part():
        def delta():
            return {"gain": [], "lost": []}

        return {
            "changes": {
                "both": {"joint": delta(), "name": delta()},
                "attention": {"any10": delta()},
            }
        }

    return {"control": part(), "fresh": part(), "version": selection.VERSION}


@pytest.mark.parametrize(
    "mode,key", [("both", "joint"), ("both", "name"), ("attention", "any10")]
)
def test_one_regression_blocks_even_a_large_net_gain(mode, key):
    r = report()
    assert gate.decision(r)["status"] == "UNCHANGED"
    r["fresh"]["changes"]["both"]["joint"]["gain"] = [1, 2, 3]
    assert gate.decision(r)["status"] == "APPROVED"
    r["control"]["changes"][mode][key]["lost"] = [4]
    assert gate.decision(r)["status"] == "REJECTED"


def test_no_leak_or_duplicate():
    r = {"label": "ave", "id": 1, "sha256": "a", "box": LEFT, "boxes": [LEFT]}
    for change in ({"id": 2}, {"sha256": "b"}):
        with pytest.raises(ValueError):
            gate.partition([r], [r | change])


@pytest.fixture
def setup(tmp_path, monkeypatch):
    home = tmp_path / "memory"
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(home))
    paths = []
    for i in range(4):
        p = tmp_path / f"{i}.png"
        Image.new("RGB", (64, 32), (i, 12, 22)).save(p)
        paths.append(str(p))

    def maps(patches, size):
        a = np.zeros((len(patches), 1280, size // 32, size // 32), np.float32)
        a[:, 0] = 1
        return a

    monkeypatch.setattr(v, "features", maps)
    receipt = v.learn(paths[0], "ave", RIGHT, confirmed=True)
    monkeypatch.setattr(v.attention, "fitted", lambda db: (8, np.ones(40)))
    monkeypatch.setattr(v.attention, "rank", lambda *args: [LEFT, RIGHT])

    # Late window beats the first on cosine only. Enough activation to challenge it.
    def enc(im, boxes):
        a = np.zeros((len(boxes), 1280), np.float32)
        a[:, 0] = [0.7 if b == LEFT else 0.71 if b == RIGHT else 0.2 for b in boxes]
        return a

    monkeypatch.setattr(v, "encode", enc)
    return home, paths, receipt


def test_mcp_blind_and_exact_paths_are_untouched(setup):
    _home, paths, _ = setup

    def ask(**kw):
        return json.loads(mcp.visual_recall(paths[1], **kw))

    assert ask(propose_only=True, selector="context") == ask(
        propose_only=True, selector="legacy"
    )
    assert ask() == ask(selector="legacy")
    trial = ask(selector="context")
    assert trial["regions"] == [LEFT, RIGHT]
    assert trial["selection"]["version"] == selection.VERSION
    assert trial["hits"][0]["label"] == ask()["hits"][0]["label"]
    assert "selection" not in ask(box=LEFT, selector="context")
    assert "selection" not in ask(locator="grid", selector="context")
    assert "selection" not in json.loads(
        mcp.visual_recall(paths[0], selector="context")
    )
    assert mcp.visual_recall(paths[1], selector="unsupported").startswith("DENY")
    assert v.verify(paths[1], "ave")["hits"][0]["box"] == LEFT


def test_snapshot_reversible_and_bound_to_memory(setup, tmp_path, monkeypatch):
    home, paths, lesson = setup
    r = report()
    target = tmp_path / "approved"
    r["candidate_sha256"] = gate.snapshot(home)[0]
    with pytest.raises(ValueError, match="not approved"):
        gate.promote(home, target, r)
    assert not target.exists()
    r["control"]["changes"]["both"]["joint"]["gain"] = [3]
    with pytest.raises(ValueError, match="changed"):
        gate.promote(home, target, r | {"candidate_sha256": "bad"})
    gate.promote(home, target, r)
    assert gate.snapshot(home)[0] == r["candidate_sha256"]
    with pytest.raises(FileExistsError):
        gate.promote(home, target, r)
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(target))
    assert "selection" in v.recall(paths[1])
    assert "selection" not in v.recall(paths[1], selector="legacy")
    v.forget(lesson["id"], confirmed=True)
    with v.database() as db:
        assert selection.policy(db) == "legacy"
    assert v.recall(paths[1])["status"] == "UNKNOWN"
    target2 = tmp_path / "approved2"
    gate.promote(home, target2, r)
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(target2))
    v.learn(paths[2], "ave", LEFT, positive=False, confirmed=True)
    with v.database() as db:
        assert selection.policy(db) == "legacy"


def test_split_excludes_prior_ids_and_content():
    import selection_plan

    rows = [
        {"label": label, "id": i, "sha256": str(i)}
        for i, label in enumerate(selection_plan.LABELS.values())
    ]
    repeats = [rows[0] | {"id": 500}, rows[1] | {"sha256": "repeat"}]
    seen = [{"id": 500, "sha256": "repeat"}]
    assert selection_plan.reserve(repeats + rows, seen, 1) == rows
    with pytest.raises(ValueError, match="categories"):
        selection_plan.reserve(rows[1:], seen, 1)


def test_context_cannot_override_a_rejected_box(setup, monkeypatch):
    _, paths, _ = setup
    v.learn(paths[2], "ave", RIGHT, positive=False, confirmed=True)

    # Explicitly emulate a matching negative on both candidate windows.
    def enc(im, boxes):
        a = np.zeros((len(boxes), 1280), np.float32)
        a[:, 0] = 0.8
        return a

    monkeypatch.setattr(v, "encode", enc)
    with v.database(True) as db:
        db.execute(
            "UPDATE lessons SET vector=(SELECT vector FROM lessons WHERE positive=1 LIMIT 1) WHERE positive=0"
        )
    result = v.recall(paths[1], selector="context")
    assert result["hits"] == [] and "selection" not in result
    assert v.verify(paths[1], "ave")["status"] == "COUNTEREXAMPLE"
