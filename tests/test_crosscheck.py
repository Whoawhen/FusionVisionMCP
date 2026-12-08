"""Unit tests for the query_image cross-check execution (no models).

The routing decision (classify + names_for) is covered by test_question.py; these
pin the execution -- `_vqa_cross_check` / `_spatial_measurement` -- against stub
app objects and synthetic masks, so no model has to download to run them.
"""

from typing import Any

import numpy as np
import pytest
from PIL import Image

from fusion_vision_mcp.analysis import _dispatch, _vqa_cross_check, ocr_pages


class _StubCounter:
    def __init__(self, result: dict) -> None:
        self.result = result

    def detect_objects(self, images: list, object_name: str, **kwargs: Any) -> list[dict]:
        return [dict(self.result)]


class _StubSegmenter:
    def __init__(self, masks: list) -> None:
        self.masks = masks

    def segment(self, image, boxes: list) -> list:
        return self.masks


class _StubOcrSpecialist:
    """Stands in for the OCR engine, which backs every OCR path including this one.

    The cross-check used to call `app.florence2.ocr`; it goes through
    `analysis.ocr_pages` now so that the `ocr` tool, `batch_analyze_images` and this
    route cannot return different text for the same image.
    """

    def __init__(self, text: str) -> None:
        self._text = text

    def readtext(self, image) -> list[dict]:
        if not self._text:
            return []
        return [{"text": self._text, "confidence": 0.99, "box": [0, 0, 10, 10]}]


class _StubApp:
    def __init__(self, counter, segmenter=None, florence2=None, ocr_text="") -> None:
        self.counter = counter
        self.answerer = None
        self.segmenter = segmenter
        self.florence2 = florence2
        self.ocr_engine = _StubOcrSpecialist(ocr_text)


def _image() -> Image.Image:
    return Image.new("RGB", (20, 20))


def _raw(count: int, boxes: list, scores: list, detector: str, candidates: list | None = None) -> dict:
    raw = {
        "count": count,
        "bboxes": boxes,
        "points": [[0, 0]] * len(boxes),
        "labels": ["dog"] * len(boxes),
        "scores": scores,
        "detector": detector,
    }
    if candidates is not None:
        raw["candidates_below"] = candidates
    return raw


def _count_objects_tool(app) -> Any:
    from types import SimpleNamespace

    from fusion_vision_mcp.tools import detection

    tools: dict[str, Any] = {}

    class _Mcp:
        def tool(self, *a: Any, **k: Any) -> Any:
            return lambda fn: tools.setdefault(fn.__name__, fn)

    detection.register(_Mcp())  # type: ignore[arg-type]
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=app))
    return lambda src, name: tools["count_objects"](ctx, src, name, verify_silhouette=False)


class TestVqaCrossCheckCount:
    def test_count_route_returns_count_and_separable(self, monkeypatch) -> None:
        from fusion_vision_mcp import analysis

        raw = _raw(3, [[1, 1, 5, 5], [10, 10, 15, 15], [20, 20, 25, 25]], [0.9, 0.8, 0.7], "grounding_dino", [])
        monkeypatch.setattr(analysis, "execute_detection", lambda *a, **k: [dict(raw, candidates_below=[])])
        cross = _vqa_cross_check(_StubApp(counter=None), _image(), "How many dogs are in this image?")
        assert cross is not None
        assert cross["tool"] == "count_objects"
        assert cross["object"] == "dogs"
        assert cross["count"] == 3
        assert cross["separable"] == "yes"  # count > 1 -> yes

    @pytest.mark.parametrize(
        "raw",
        [
            # A nested box (a part of the first) is dropped by both.
            _raw(2, [[0, 0, 100, 100], [10, 10, 40, 40]], [0.9, 0.8], "grounding_dino", []),
            _raw(2, [[0, 0, 10, 10], [50, 50, 60, 60]], [0.9, 0.8], "grounding_dino", []),
            # Flat image: Florence-2, no scores, no candidates.
            _raw(2, [[0, 0, 100, 100], [10, 10, 40, 40]], [], "florence2"),
            _raw(0, [], [], "florence2"),
        ],
    )
    def test_cross_check_count_equals_count_objects(self, monkeypatch, tmp_path, raw) -> None:
        import copy

        from fusion_vision_mcp import analysis
        from fusion_vision_mcp.tools import detection

        def fake(*a, **k):
            return [copy.deepcopy(raw)]

        monkeypatch.setattr(analysis, "execute_detection", fake)
        monkeypatch.setattr(detection, "execute_detection", fake)
        app = _StubApp(counter=None)
        path = tmp_path / "dogs.png"
        _image().save(path)
        expected = _count_objects_tool(app)(str(path), "dog")
        cross = _vqa_cross_check(app, _image(), "How many dogs are in this image?")
        assert cross is not None and cross["count"] == expected[0]["count"]
        assert cross["separable"] == analysis._separability(expected[0])


class TestVqaCrossCheckOcr:
    def test_ocr_route_returns_transcription(self) -> None:
        app = _StubApp(counter=_StubCounter({}), ocr_text="Hello")
        cross = _vqa_cross_check(app, _image(), "What does the watermark say, exactly?")
        assert cross == {"tool": "ocr", "text": "Hello"}


class TestOcrPathsAgree:
    """Every OCR path must go through `ocr_pages`, or they return different text.

    They genuinely did: the `ocr` tool was switched to EasyOCR in the
    Granite-Docling swap, but `batch_analyze_images` and the VQA cross-check kept
    calling Florence-2's `<OCR>` head. Nothing covered either, so the divergence
    was invisible -- including the part that matters most, which is that the
    Florence-2 head invents text for a text-free image where EasyOCR returns none.
    """

    def test_batch_ocr_operation_matches_the_ocr_tool(self) -> None:
        app = _StubApp(counter=_StubCounter({}), ocr_text="Hello")
        assert _dispatch(app, "ocr", [_image()], question="", object_name="") == [
            page["text"] for page in ocr_pages(app, [_image()])
        ]

    def test_a_text_free_image_stays_empty_on_every_path(self) -> None:
        app = _StubApp(counter=_StubCounter({}), ocr_text="")
        assert _dispatch(app, "ocr", [_image()], question="", object_name="") == [""]
        assert ocr_pages(app, [_image()])[0]["text_regions"] == []


class TestVqaCrossCheckSpatial:
    def test_spatial_route_returns_relation(self) -> None:
        # Two overlapping 20x20 masks: a square on the left and one shifted right.
        a = np.zeros((20, 20), dtype=bool)
        a[2:10, 2:10] = True
        b = np.zeros((20, 20), dtype=bool)
        b[6:14, 6:14] = True  # overlaps a
        app = _StubApp(
            counter=_StubCounter({"bboxes": [[1, 1, 12, 12]], "scores": [0.9]}),
            segmenter=_StubSegmenter([a, b]),
        )
        cross = _vqa_cross_check(app, _image(), "Does the hand touch the shield?")
        assert cross is not None
        assert cross["tool"] == "spatial_relations"
        assert cross["objects"] == ["hand", "shield"]
        assert "relation" in cross

    def test_spatial_one_object_missing_returns_none(self) -> None:
        """Negative control: only one object located -> omit (need two)."""
        app = _StubApp(
            counter=_StubCounter({"bboxes": [], "scores": []}),  # nothing detected
            segmenter=_StubSegmenter([]),
        )
        cross = _vqa_cross_check(app, _image(), "Does the hand touch the shield?")
        assert cross is None


class TestVqaCrossCheckNoCategory:
    def test_open_ended_question_returns_none(self) -> None:
        """Negative control: a judgment question with no measurable fallback."""
        app = _StubApp(counter=_StubCounter({}))
        assert _vqa_cross_check(app, _image(), "Describe the mood of this image.") is None

    def test_count_question_without_a_noun_returns_none(self) -> None:
        app = _StubApp(counter=_StubCounter({}))
        assert _vqa_cross_check(app, _image(), "How many are there?") is None


class _RecordingCounter:
    """Grounding DINO stand-in that records the settings it was called with."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def detect_objects(self, images: list, object_name: str, **kwargs) -> list[dict]:
        self.calls.append(kwargs)
        return [{"count": 1, "bboxes": [[1, 1, 5, 5]], "points": [[3, 3]], "labels": [object_name], "scores": [0.9]}]


class TestBatchDetectMatchesTheTool:
    """Batch `detect` called Florence-2 directly while the tool had moved on."""

    def test_photo_batch_detect_uses_the_tools_detector_and_floor(self) -> None:
        from fusion_vision_mcp.constants import DETECT_BOX_THRESHOLD

        counter = _RecordingCounter()
        app = _StubApp(counter=counter)
        photo = Image.fromarray(np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8))
        result = _dispatch(app, "detect", [photo], question="", object_name="dog")
        assert result[0]["detector"] == "grounding_dino"
        assert counter.calls == [{"threshold": DETECT_BOX_THRESHOLD, "adaptive_threshold": False}]
