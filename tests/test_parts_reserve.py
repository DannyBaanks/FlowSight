"""Offline checks for the predeclared reserve panel and occlusion intervention."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import parts_reserve as reserve


def test_split_by_source_and_category():
    rows = []
    for cat in reserve.LABELS:
        for i in range(20):
            rows.append(
                {
                    "image_id": cat * 1000 + i,
                    "width": 500,
                    "height": 360,
                    "objects": {
                        "category": [cat],
                        "bbox": [[7, 8, 32, 36] if i % 2 else [12, 13, 230, 210]],
                    },
                }
            )
    seen = {rows[0]["image_id"]}
    panel = reserve.select(rows, seen)
    assert len(panel) == 100 and not seen.intersection(panel)
    assert panel == reserve.select(rows[::-1], seen)
    assert {x["label"] for x in panel.values()} == set(reserve.LABELS.values())
    assert all(x["box"] in ([7, 8, 25, 28], [12, 13, 218, 197]) for x in panel.values())
    with pytest.raises(ValueError, match="not enough"):
        reserve.select(rows[:10], seen)
    rows[0]["objects"]["bbox"] = [[10, 10, 5, 5]]
    with pytest.raises(ValueError, match="XYXY"):
        reserve.select(rows, set())


def test_mask_is_applied_before_extraction(monkeypatch):
    seen = []

    def extract(images, size):
        seen.extend(images)
        return np.zeros((2, 1280, 7, 7), np.float32)

    monkeypatch.setattr(reserve.visual, "features", extract)
    image = Image.new("RGBA", (50, 50), "green")
    results = reserve.occlusion(
        ({}, np.zeros(1280), np.zeros(1280)), image, [10, 10, 30, 27]
    )
    assert seen[0].size == (30, 27)
    assert seen[0].getpixel((9, 12)) == image.getpixel((19, 22))
    assert seen[1].getpixel((9, 12)) == (128, 128, 128, 255)
    assert seen[1].getpixel((10, 12)) == seen[0].getpixel((10, 12))
    assert results["covered"]["graph"] is None


def test_shard_hash_before_read(tmp_path):
    path = tmp_path / "bad.parquet"
    path.write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="incorrect source"), reserve.verified(path):
        pytest.fail("unverified shard")
