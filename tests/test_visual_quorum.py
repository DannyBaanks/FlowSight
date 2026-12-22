import pytest

from bench.visual_quorum import Review, Source, adjudicate, claim_key, inspect

CLAIM = claim_key("ab" * 32, "ave", [0, 0, 10, 10])
SOURCE = {
    "a": Source(frozenset({"A"}), "annotation"),
    "b": Source(frozenset({"A", "B"}), "manual"),
    "c": Source(frozenset({"C"}), "annotation"),
    "d": Source(frozenset({"D"}), "manual"),
}


def test_distinct_provenance_and_method_required():
    a = Review(CLAIM, "a", True)
    for name in ("a", "b", "c", "unknown"):
        reviews = [a] * 9 + [Review(CLAIM, name, True)]
        assert adjudicate(CLAIM, reviews, SOURCE)["state"] == "PENDING"
    good = [a, Review(CLAIM, "d", True)]
    assert adjudicate(CLAIM, good, SOURCE)["state"] == "CORROBORATED"
    assert (
        adjudicate(CLAIM, good + [Review(CLAIM, "c", False)], SOURCE)["state"]
        == "CONFLICT"
    )


def test_no_transfer_to_other_photo_label_or_box():
    good = [Review(CLAIM, name, True) for name in ("a", "d")]
    for key in (
        claim_key("ac" * 32, "ave", [0, 0, 10, 10]),
        claim_key("ab" * 32, "gato", [0, 0, 10, 10]),
        claim_key("ab" * 32, "ave", [0, 1, 10, 10]),
    ):
        assert adjudicate(key, good, SOURCE)["state"] == "PENDING"
    with pytest.raises(ValueError):
        claim_key("ab" * 32, "ave", [0, 0, 10, 0])


def test_missing_annotation_is_not_an_explicit_contradiction():
    row = {
        "photo": {"label": "ave", "boxes": [[0, 0, 10, 10]]},
        "decoded": "ab" * 32,
        "result": {"hits": [{"label": "gato", "scene": False, "box": [0, 0, 10, 10]}]},
        "metrics": {"after": False},
    }
    assert inspect(row)["state"] == "PENDING" and not inspect(row)["opposing"]
    row["result"]["hits"][0]["label"] = "ave"
    row["metrics"]["after"] = True
    assert inspect(row)["copied_control"] and inspect(row)["state"] == "PENDING"
