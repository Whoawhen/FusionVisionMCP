"""`batch_analyze_images` runs the named tools' shipped pipelines (Wave 0A, 2026-12-02), without loading a model."""

from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from fusion_vision_mcp import analysis
from fusion_vision_mcp.constants import COUNT_BOX_THRESHOLD, COUNT_PRESENCE_NOTE, COUNT_RANGE_FLOOR

IMG = Image.new("RGB", (8, 8))


class _NoFlorence:
    def caption(self, *a: Any, **k: Any) -> Any:
        raise AssertionError("batch caption must not fall back to Florence-2 while LFM is available")


class _Captioner:
    def caption(self, images: list[Any]) -> list[str]:
        return ["A shop window."] * len(images)


def test_caption_matches_the_caption_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analysis, "ocr_pages", lambda app, images, **k: [{"text": "SALE"} for _ in images])
    monkeypatch.setattr(analysis, "image_type_picks", lambda app, images: [("photograph", 0.9)] * len(images))
    app: Any = SimpleNamespace(captioner=_Captioner(), deep_captioner=None, florence2=_NoFlorence())
    out = analysis._dispatch(app, "caption", [IMG], question="", object_name="")
    assert out == ['Image type: photograph. A shop window. Visible text: "SALE".']
    assert out == [analysis.caption_with_text(*p) for p in zip(*analysis.caption_parts(app, [IMG]), strict=True)]


def test_count_runs_the_count_objects_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def detect(app: Any, images: list[Any], name: str, **kw: Any) -> list[dict[str, Any]]:
        seen["detect"] = kw
        return [{"detector": "grounding_dino", "count": 2, "bboxes": [[0, 0, 2, 2], [4, 4, 6, 6]]}]

    def finish(app: Any, image: Any, name: str, result: dict[str, Any], **kw: Any) -> None:
        seen["finish"] = kw

    monkeypatch.setattr(analysis, "execute_detection", detect)
    monkeypatch.setattr(analysis, "finish_count", finish)
    out = analysis._dispatch(SimpleNamespace(box_counter=object()), "count", [IMG], question="", object_name="cup")  # type: ignore[arg-type]
    assert seen["detect"] == {
        "backend_preference": "auto",
        "threshold": COUNT_BOX_THRESHOLD,
        "adaptive_threshold": True,
        "candidates_floor": COUNT_RANGE_FLOOR,
        "drop_group_box": True,
        "flat_detector": False,  # LFM3 counts flat images, so Florence-2 is left out
    }
    assert seen["finish"]["agreement"] is True and seen["finish"]["box_count"] is True
    assert seen["finish"]["lfm_check"] is True
    assert out[0]["presence_note"] == COUNT_PRESENCE_NOTE
    assert out[0]["count_reliability"] is not None
    assert "separable" not in out[0]
    assert "silhouette" not in out[0]


def test_detect_adds_trust(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        analysis,
        "execute_detection",
        lambda *a, **k: [{"detector": "sam3", "bboxes": [[0, 0, 4, 4], [1, 1, 3, 3]], "scores": [0.9, 0.3]}],
    )
    out = analysis._dispatch(object(), "detect", [IMG], question="", object_name="cat")  # type: ignore[arg-type]
    assert out[0]["trust"] == ["top", "candidate"]
    assert "top_box_reliability" in out[0]


def test_detect_and_count_add_image_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        analysis, "execute_detection", lambda *a, **k: [{"detector": "sam3", "bboxes": [[0, 0, 4, 8]], "scores": [0.9]}]
    )
    monkeypatch.setattr(analysis, "finish_count", lambda *a, **k: None)
    for operation in ("detect", "count"):
        out = analysis._dispatch(object(), operation, [IMG], question="", object_name="cat")  # type: ignore[arg-type]
        assert out[0]["image_size"] == [8, 8]
        assert out[0]["bboxes_norm"] == [[0, 0, 500, 1000]]


def test_query_matches_the_query_image_default(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Answerer:
        def answer(self, images: list[Any], prompts: list[str], **k: Any) -> list[str]:
            return ["Yes."] * len(images)

        def answer_with_probs(self, images: list[Any], prompts: list[str], **k: Any) -> list[tuple[str, list[float]]]:
            return [("Yes.", [0.9, 0.8])] * len(images)

    app: Any = SimpleNamespace(answerer=_Answerer(), vqa=None)
    out = analysis._dispatch(app, "query", [IMG, IMG], question="Is there a dog?", object_name="")
    expected = {"answer": "Yes.", **analysis.answer_reliability("Is there a dog?", "Yes.")}
    confidence = [r.pop("answer_confidence") for r in out]
    assert confidence[0] == confidence[1] and set(confidence[0]) == {"probability", "status", "basis"}
    assert out == [expected, expected]
    assert out[0]["kind"] == "yes_no" and "kind_reliability" in out[0]


def test_query_on_moondream_fallback_drops_lfm_figures(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Failing:
        def answer(self, *a: Any, **k: Any) -> list[str]:
            raise MemoryError("no room")

    class _Moondream:
        def query(self, images: list[Any], question: str) -> list[str]:
            return ["No."] * len(images)

    app: Any = SimpleNamespace(answerer=_Failing(), vqa=_Moondream())
    out = analysis._dispatch(app, "query", [IMG], question="Is there a dog?", object_name="")
    assert out == [
        {
            "answer": "No.",
            "kind": "yes_no",
            "model": "Moondream2",
            "fallback": True,
            "note": analysis.VQA_MOONDREAM_NOTE,
        }
    ]


def test_dense_caption_adds_points_and_image_size() -> None:
    class _Florence:
        def dense_region_caption(self, images: list[Any]) -> list[dict[str, Any]]:
            return [{"bboxes": [[0, 0, 4, 2]], "labels": ["a cup"]} for _ in images]

    app: Any = SimpleNamespace(florence2=_Florence())
    out = analysis._dispatch(app, "dense_caption", [IMG], question="", object_name="")
    assert out == [{"bboxes": [[0, 0, 4, 2]], "labels": ["a cup"], "points": [[2.0, 1.0]], "image_size": [8, 8]}]
