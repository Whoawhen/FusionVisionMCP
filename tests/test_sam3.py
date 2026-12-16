"""SAM 3's post-processing, without weights: the steps the sprint R gates replayed."""

import pytest

pytest.importorskip("transformers", minversion="5")
from fusion_vision_mcp.sam3 import Sam3Detector

post = Sam3Detector.postprocess


def test_score_floor_drops_low_boxes() -> None:
    r = post([[0, 0, 10, 10], [50, 50, 60, 60]], [0.9, 0.1], "mug", 0.125)
    assert r["bboxes"] == [[0, 0, 10, 10]]
    assert r["scores"] == [0.9]
    assert r["count"] == 1


def test_nms_keeps_the_higher_scoring_of_two_overlapping_boxes() -> None:
    r = post([[0, 0, 10, 10], [0, 0, 10, 11], [40, 40, 50, 50]], [0.9, 0.8, 0.7], "mug", 0.125)
    assert r["bboxes"] == [[0, 0, 10, 10], [40, 40, 50, 50]]
    assert r["scores"] == [0.9, 0.7]


def test_envelope_box_around_the_instances_is_dropped() -> None:
    inst = [[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]]
    r = post([[0, 0, 50, 10], *inst], [0.95, 0.9, 0.9, 0.9], "mug", 0.125)
    assert r["group_boxes_dropped"] == 1
    assert sorted(r["bboxes"]) == inst
    assert r["points"] == [[(x1 + x2) / 2, (y1 + y2) / 2] for x1, y1, x2, y2 in r["bboxes"]]


def test_nothing_above_the_floor_is_an_empty_answer() -> None:
    r = post([[0, 0, 10, 10]], [0.05], "unicorn", 0.125)
    assert r == {"count": 0, "bboxes": [], "points": [], "labels": [], "scores": [], "group_boxes_dropped": 0}


class _FakeModel:
    def __init__(self) -> None:
        self.encodes = 0

    def get_vision_features(self, pixel_values):
        self.encodes += 1
        return ("feats", float(pixel_values.sum()))


def _cached_detector() -> tuple[Sam3Detector, _FakeModel]:
    import threading

    d = Sam3Detector.__new__(Sam3Detector)
    d.model = _FakeModel()  # type: ignore[assignment]
    d._cache_lock = threading.Lock()
    d._cached = None
    import torch

    d.dtype = torch.float32
    return d, d.model  # type: ignore[return-value]


def test_vision_features_are_encoded_once_per_image() -> None:
    import torch

    d, m = _cached_detector()
    a = torch.zeros(1, 3, 4, 4)
    first = d._vision(a)
    assert d._vision(a.clone()) is first  # same pixels: reused
    assert m.encodes == 1
    b = a.clone()
    b[0, 0, 0, 0] = 1.0  # one pixel differs: encoded again
    assert d._vision(b) != first
    assert m.encodes == 2
    d._vision(a)  # only the last image is kept
    assert m.encodes == 3
