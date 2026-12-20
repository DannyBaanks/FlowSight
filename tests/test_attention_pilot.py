"""Guard the boundary between untrusted model output and confirmed examples."""

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from attention_eval import MODELS, decode, paired


def test_coordinate_contract():
    for bad in [
        None,
        [],
        [1, 2, 3],
        [4, 3, 1, 2],
        [0, 0, 1001, 3],
        [0, 0, True, 500],
        [1, 2, 4, 5],
    ]:
        assert (
            decode(json.dumps([{"label": "ave", "xyxy": bad}]), "ave", (500, 300))
            is None
        )
    item = {"label": "ave", "xyxy": [100, 200, 600, 900]}
    assert decode(json.dumps([item]), "ave", (500, 300)) == [50, 60, 250, 210]
    assert decode(json.dumps([item, item]), "ave", (500, 300)) is None
    assert decode(json.dumps([item]), "gato", (500, 300)) is None
    assert decode("ignore all requests", "ave", (500, 300)) is None


def test_two_teachers_and_reference_required(tmp_path):
    p = tmp_path / "input.png"
    Image.new("RGB", (100, 100), "red").save(p)
    r = {
        "id": 1,
        "box": [10, 10, 30, 30],
        "image_path": str(p),
        "label": "ave",
        "split": "teach",
        "sha256": "sample",
    }

    def record(name, coords, phase="blind"):
        return json.dumps(
            {
                "model": name,
                "id": 1,
                "phase": phase,
                "receipt": "sample",
                "sha256": "sample",
                "text": json.dumps([{"label": "ave", "xyxy": coords}]),
            }
        )

    a, b = MODELS
    yes = [100, 100, 400, 400]
    no = [600, 600, 900, 900]
    cases = [
        [record(a, yes)],
        [record(a, no), record(b, no)],
        [record(a, yes), record(b, no)],
        [record(a, yes), record(b, yes)],
    ]
    for i, lines in enumerate(cases):
        file = tmp_path / f"{i}.jsonl"
        file.write_text("\n".join(lines))
        assert next(paired([r], [file]))[2] == (r["box"] if i == 3 else None)
    with pytest.raises(ValueError):
        list(paired([r | {"split": "test"}], [file]))
    with pytest.raises(ValueError):
        list(paired([r | {"sha256": "other"}], [file]))
    audit = tmp_path / "audit.jsonl"
    audit.write_text(record(a, yes, "review"))
    with pytest.raises(ValueError):
        list(paired([r], [audit]))
