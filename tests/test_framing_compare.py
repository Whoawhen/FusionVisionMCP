"""`measure_framing`'s subject provenance and relative mode (Output_And_Ingestion_Plan step 13), without models."""

from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from fusion_vision_mcp import analysis
from fusion_vision_mcp.analysis import framing_diff
from fusion_vision_mcp.tools import aesthetics


class _Florence:
    """Boxes `dog` on any image whose width is 200; nothing else. Dense regions: one centred region."""

    def __init__(self) -> None:
        self.asked: list[tuple[int, str]] = []

    def detect_objects(self, images: list[Image.Image], name: str) -> list[dict[str, Any]]:
        self.asked.append((images[0].width, name))
        if name == "dog" and images[0].width == 200:
            return [{"bboxes": [[20, 20, 80, 80]]}]
        if name == "a cat":
            return [{"bboxes": [[0, 0, images[0].width, images[0].height]]}]  # whole frame
        return [{"bboxes": []}]

    def dense_region_caption(self, images: list[Image.Image]) -> list[dict[str, Any]]:
        w, h = images[0].size
        return [{"bboxes": [[w * 0.4, h * 0.4, w * 0.6, h * 0.6]], "labels": ["thing"]}]


class _Aesthetic:
    def score(self, images: list[Any]) -> list[dict[str, Any]]:
        return [{"score": 6.0, "rating": "good"} for _ in images]


class _Vqa:
    def __init__(self) -> None:
        self.asked = 0

    def query(self, images: list[Any], question: str) -> list[str]:
        self.asked += 1
        return ["a cat"]


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(analysis, "_enrich_aesthetics", lambda *a, **k: None)
    monkeypatch.setattr(aesthetics, "_enrich_aesthetics", lambda *a, **k: None, raising=False)
    return SimpleNamespace(florence2=_Florence(), aesthetic=_Aesthetic(), vqa=_Vqa())


def _tool(app: Any) -> Any:
    tools: dict[str, Any] = {}

    class _Mcp:
        def tool(self, *a: Any, **k: Any) -> Any:
            return lambda fn: tools.setdefault(fn.__name__, fn)

    aesthetics.register(_Mcp())  # type: ignore[arg-type]
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=app))
    return lambda src, **kw: tools["measure_framing"](ctx, src, **kw)


def _save(tmp_path: Any, name: str, size: tuple[int, int]) -> str:
    path = tmp_path / name
    Image.new("RGB", size, "white").save(path)
    return str(path)


def test_the_callers_subject_is_looked_for_on_both_sides(app: Any, tmp_path: Any) -> None:
    a, b = _save(tmp_path, "a.png", (200, 100)), _save(tmp_path, "b.png", (200, 120))
    out = _tool(app)(a, target_subject="dog", compare_with=b)
    assert app.florence2.asked == [(200, "dog"), (200, "dog")] and app.vqa.asked == 0
    assert out["image"]["subject_source"] == out["reference"]["subject_source"] == "caller"
    assert out["image"]["subject_box_norm"] == [100, 200, 400, 800]
    diff = out["framing_diff"]
    assert diff["area_share_delta"] == pytest.approx(0.18 - 0.15, abs=1e-4)
    assert diff["placement_changed"] == {"horizontal": False, "vertical": False, "size": False}


def test_a_reference_without_the_subject_auto_picks_and_says_so(app: Any, tmp_path: Any) -> None:
    a, b = _save(tmp_path, "a.png", (200, 100)), _save(tmp_path, "b.png", (150, 100))
    out = _tool(app)(a, target_subject="dog", compare_with=b)
    ref = out["reference"]
    assert ref["target_subject_not_found"] == "dog"
    assert ref["subject_source"] == "dense_region_fallback" and ref["subject"] is None
    assert "framing_diff" in out


def test_a_whole_frame_named_box_is_reported_as_the_region_fallback(app: Any, tmp_path: Any) -> None:
    out = _tool(app)(_save(tmp_path, "c.png", (150, 100)))
    assert out["subject_source"] == "dense_region_fallback" and out["subject"] is None


def test_an_unlocated_caller_subject_is_named_in_the_note(app: Any, tmp_path: Any) -> None:
    out = _tool(app)(_save(tmp_path, "d.png", (150, 100)), target_subject="giraffe")
    assert out["target_subject"] == "giraffe" and "subject_box" not in out


def test_framing_diff_needs_both_subjects() -> None:
    assert framing_diff({"framing": {"area_share": 0.2}}, {"note": "no subject"}) is None
