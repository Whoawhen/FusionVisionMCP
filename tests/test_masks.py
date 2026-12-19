"""Mask export (Track N 1a), without models: the COCO RLE encoder against pycocotools' own strings, and the
`masks=true` options on `detect_objects` and `spatial_relations`."""

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from fusion_vision_mcp.masks import MASK_FORMAT, rle_decode, rle_encode
from fusion_vision_mcp.tools import detection

# pycocotools 2.x `mask.encode(np.asfortranarray(m.astype(np.uint8)))`, recorded 2026-12-19.
_RANDOM_BITS = [29, 144, 149, 37, 54, 49, 170, 66, 150, 129, 2, 133, 82, 149, 224]


def _rect() -> np.ndarray:
    m = np.zeros((7, 9), bool)
    m[2:5, 3:8] = True
    return m


def _random() -> np.ndarray:
    return np.unpackbits(np.array(_RANDOM_BITS, dtype=np.uint8))[:120].reshape(12, 10).astype(bool)


@pytest.mark.parametrize(
    ("mask", "size", "counts"),
    [
        (_rect(), [7, 9], "g03400000005"),
        (np.ones((4, 5), bool), [4, 5], "0d0"),
        (np.zeros((4, 5), bool), [4, 5], "d0"),
        (_random(), [12, 10], "5110422NM3NOON0030M11OO121ON30N12ON0O30NOO111O11O0N00"),
    ],
)
def test_rle_matches_pycocotools(mask: np.ndarray, size: list[int], counts: str) -> None:
    assert rle_encode(mask) == {"size": size, "counts": counts}
    assert np.array_equal(rle_decode({"size": size, "counts": counts}), mask)


def test_rle_round_trips_a_large_mask_with_a_hole() -> None:
    m = np.zeros((300, 400), bool)
    m[10:290, 20:380] = True
    m[100:200, 100:300] = False
    assert np.array_equal(rle_decode(rle_encode(m)), m)


def _sam3(n: int = 4) -> list[dict[str, Any]]:
    boxes = [[i * 10.0, 0.0, i * 10.0 + 8, 8.0] for i in range(n)]
    return [
        {
            "detector": "sam3",
            "count": n,
            "bboxes": [list(b) for b in boxes],
            "points": [[b[0] + 4, 4] for b in boxes],
            "labels": ["apple"] * n,
            "scores": [round(0.9 - 0.1 * i, 2) for i in range(n)],
        }
    ]


class _BoxSegmenter:
    """SAM2 stand-in: each box filled in, on the image's grid."""

    def __init__(self) -> None:
        self.asked: list[list[list[int]]] = []

    def segment(self, image: Image.Image, boxes: list[list[int]]) -> list[np.ndarray]:
        self.asked.append(boxes)
        out = []
        for x1, y1, x2, y2 in boxes:
            m = np.zeros((image.height, image.width), bool)
            m[y1:y2, x1:x2] = True
            out.append(m)
        return out


def _detect_tool(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, result: Any, app: Any) -> Any:
    monkeypatch.setattr(detection, "execute_detection", lambda a, images, name, **k: result())
    tools: dict[str, Any] = {}

    class _Mcp:
        def tool(self, *a: Any, **k: Any) -> Any:
            return lambda fn: tools.setdefault(fn.__name__, fn)

    detection.register(_Mcp())  # type: ignore[arg-type]
    path = tmp_path / "x.png"
    Image.new("RGB", (50, 20)).save(path)
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=app))
    return lambda **kw: tools["detect_objects"](ctx, str(path), **kw)


def test_detect_default_adds_no_mask_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    seg = _BoxSegmenter()
    [out] = _detect_tool(monkeypatch, tmp_path, _sam3, SimpleNamespace(segmenter=seg))(object_name="apple")
    assert "masks" not in out and "mask_format" not in out and seg.asked == []


def test_detect_masks_are_sam2_on_the_boxes(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    seg = _BoxSegmenter()
    [out] = _detect_tool(monkeypatch, tmp_path, _sam3, SimpleNamespace(segmenter=seg))(object_name="apple", masks=True)
    assert out["mask_format"] == MASK_FORMAT and len(out["masks"]) == len(out["bboxes"]) == 4
    assert seg.asked == [[[int(v) for v in b] for b in out["bboxes"]]]
    m0 = rle_decode(out["masks"][0])
    assert m0.shape == (20, 50) and m0[0:8, 0:8].all() and m0.sum() == 64


def test_detect_max_boxes_cuts_the_masks_too(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    tool = _detect_tool(monkeypatch, tmp_path, _sam3, SimpleNamespace(segmenter=_BoxSegmenter()))
    [full] = tool(object_name="apple", masks=True)
    [out] = tool(object_name="apple", masks=True, max_boxes=2)
    assert out["masks"] == full["masks"][:2]


def test_detect_no_box_means_no_mask(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    def empty() -> list[dict[str, Any]]:
        return [{"detector": "sam3", "count": 0, "bboxes": [], "points": [], "labels": [], "scores": []}]

    seg = _BoxSegmenter()
    [out] = _detect_tool(monkeypatch, tmp_path, empty, SimpleNamespace(segmenter=seg))(
        object_name="unicorn", masks=True
    )
    assert out["masks"] == [] and seg.asked == []


class _Counter:
    def detect_objects(self, images: list, name: str, **kwargs: Any) -> list[dict[str, Any]]:
        box = {"cup": [5, 5, 20, 20], "plate": [40, 5, 60, 20]}[name]
        return [{"count": 1, "bboxes": [box], "points": [[0, 0]], "labels": [name], "scores": [0.9]}]


class _Segmenter:
    def __init__(self) -> None:
        self.calls = 0

    def segment(self, image: Image.Image, boxes: list[list[int]]) -> list[np.ndarray]:
        self.calls += 1
        out = []
        for x1, y1, x2, y2 in boxes:
            m = np.zeros((image.height, image.width), dtype=bool)
            m[y1:y2, x1:x2] = True
            out.append(m)
        return out


def _spatial(tmp_path: Any, **kw: Any) -> tuple[dict[str, Any], _Segmenter]:
    tools: dict[str, Any] = {}

    class _Mcp:
        def tool(self, *a: Any, **k: Any) -> Any:
            return lambda fn: tools.setdefault(fn.__name__, fn)

    detection.register(_Mcp())  # type: ignore[arg-type]
    path = tmp_path / "x.png"
    Image.new("RGB", (100, 60), "white").save(path)
    seg = _Segmenter()
    app = SimpleNamespace(counter=_Counter(), segmenter=seg)
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=app))
    return tools["spatial_relations"](ctx, str(path), ["cup", "plate"], **kw), seg


def test_spatial_default_is_unchanged(tmp_path: Any) -> None:
    out, _ = _spatial(tmp_path)
    assert set(out) == {"image_size", "mask_resolution", "objects", "relations"}
    assert all("mask" not in o for o in out["objects"])


def test_spatial_masks_are_the_measured_ones(tmp_path: Any) -> None:
    plain, _ = _spatial(tmp_path)
    out, seg = _spatial(tmp_path, masks=True)
    assert out["mask_format"] == MASK_FORMAT and seg.calls == 1
    cup = rle_decode(out["objects"][0]["mask"])
    assert cup.shape == (60, 100) and cup[5:20, 5:20].all() and cup.sum() == 225
    stripped = [{k: v for k, v in o.items() if k != "mask"} for o in out["objects"]]
    # json, not ==: the measurements hold NaN, which never equals itself.
    assert json.dumps(stripped, sort_keys=True) == json.dumps(plain["objects"], sort_keys=True)
    assert json.dumps(out["relations"], sort_keys=True) == json.dumps(plain["relations"], sort_keys=True)
