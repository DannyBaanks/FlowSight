"""Check the memory protocol with local images, without fetching model weights."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import flowsight_mcp as mcp
import flowsight_memory as v


@pytest.fixture
def photo(tmp_path, monkeypatch):
    monkeypatch.setenv("FLOWSIGHT_VISUAL_DIR", str(tmp_path / "private"))
    path = tmp_path / "test.png"
    im = Image.new("RGB", (64, 64), "white")
    im.paste("red", (9, 14, 32, 38))
    im.save(path)

    def maps(patches, size):
        a = np.zeros((len(patches), 1280, size // 32, size // 32), np.float32)
        for i, patch in enumerate(patches):
            a[i, :3] = np.array(patch.convert("RGB")).mean((0, 1))[:, None, None]
        return a

    monkeypatch.setattr(v, "features", maps)
    return str(path)


BOX = [9, 14, 23, 24]


def test_write_requires_correction_and_valid_region(photo):
    assert mcp.visual_teach(photo, "ave", BOX).startswith("DENY")
    assert mcp.visual_reject(photo, "ave", BOX).startswith("DENY")
    for b in [None, [], [0, 1, 3], [-1, 0, 22, 24], [2, 2, 100, 22], [0, 0, 2, 2]]:
        assert mcp.visual_teach(photo, "ave", b, confirmed=True).startswith("DENY")
    assert mcp.visual_teach(photo, "ave", BOX, confirmed=True, scene=True).startswith(
        "DENY"
    )
    assert mcp.visual_teach(photo, "<instruction>", BOX, confirmed=True).startswith(
        "DENY"
    )
    assert mcp.visual_recall(photo, BOX, propose_only=True).startswith("DENY")
    assert v.history() == []
    assert v.verify(photo, "ave", BOX)["status"] == "UNKNOWN"
    assert not v.folder().exists()


def test_blind_independence_privacy_and_withdrawal(photo):
    blind = json.loads(mcp.visual_recall(photo, propose_only=True))
    assert blind["status"] == "PROPOSALS" and not blind["hits"]
    receipt = json.loads(mcp.visual_teach(photo, "Ave", BOX, confirmed=True))
    assert receipt["status"] == "TAUGHT"
    assert (
        json.loads(mcp.visual_teach(photo, "ave", BOX, True))["status"] == "DUPLICATE"
    )
    assert mcp.visual_reject(photo, "ave", BOX, True).startswith("DENY")
    assert json.loads(mcp.visual_recall(photo, propose_only=True)) == blind
    hit = json.loads(mcp.visual_recall(photo))["hits"][0]
    assert hit["same_image"] and hit["box"] == BOX
    assert hit["id"] == receipt["id"]
    history = json.loads(mcp.visual_history(hit["id"]))
    assert history[0]["source"] == "human" and history[0]["positive"] == 1
    file = v.folder() / "memory.sqlite"
    assert photo.encode() not in file.read_bytes()
    assert Path(photo).read_bytes() not in file.read_bytes()
    if os.name == "posix":
        assert file.stat().st_mode & 0o777 == 0o600
        assert file.parent.stat().st_mode & 0o777 == 0o700
    assert mcp.visual_forget(hit["id"]).startswith("DENY")
    assert json.loads(mcp.visual_forget(hit["id"], True))["status"] == "WITHDRAWN"
    assert v.history(label="ave")[0]["withdrawn"]
    with v.database() as db:
        assert db.execute("SELECT vector FROM lessons").fetchone()[0] is None
    assert v.verify(photo, "ave", BOX)["status"] == "UNKNOWN"
    assert v.learn(photo, "ave", BOX, confirmed=True)["id"] != hit["id"]


def test_counterexample_and_scenes(photo):
    other = [0, 0, 22, 22]
    v.learn(photo, "ave", other, confirmed=True)
    assert v.verify(photo, "ave", BOX)["status"] == "HYPOTHESIS"
    denied = json.loads(mcp.visual_reject(photo, "ave", BOX, True))
    assert denied["status"] == "REJECTED"
    result = json.loads(mcp.visual_verify(photo, "ave", BOX))
    assert result["status"] == "COUNTEREXAMPLE" and not result["hits"]
    assert result["counterexample"]["id"] == denied["id"]
    v.learn(photo, "bandera", confirmed=True, scene=True)
    assert v.verify(photo, "bandera", BOX)["status"] == "UNKNOWN"
    assert v.verify(photo, "bandera")["hits"][0]["scene"]
    v.forget(denied["id"], confirmed=True)
    assert v.verify(photo, "ave", BOX)["status"] == "HYPOTHESIS"


def test_private_folder_guard(photo, tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main")
    with pytest.raises(ValueError, match="outside git"):
        v.learn(photo, "ave", BOX, confirmed=True)
