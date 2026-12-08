"""`caption`'s metadata (Output_And_Ingestion_Plan step 11), checked without models: the default stays a string,
`structured=true` says which model captioned, CLIP's type probability, the text line's word counts and a region's
crop box, and `verify_objects` keeps the boxes SAM 3 already returned."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from fusion_vision_mcp import analysis
from fusion_vision_mcp.analysis import CAPTION_MODEL_FLORENCE, CAPTION_MODEL_LFM, visible_text_info
from fusion_vision_mcp.constants import CAPTION_IMAGE_TYPES
from fusion_vision_mcp.tools import text


class _Captioner:
    def __init__(self, fail: Exception | None = None) -> None:
        self.fail = fail

    def caption(self, images: list[Any]) -> list[str]:
        if self.fail:
            raise self.fail
        return ["A dog on a sofa."] * len(images)


class _Florence:
    def caption(self, images: list[Any], level: Any) -> list[str]:
        return ["A dog."] * len(images)


class _Clip:
    def zero_shot(self, images: list[Any], prompts: list[str]) -> list[list[float]]:
        return [[0.62] + [0.38 / (len(prompts) - 1)] * (len(prompts) - 1) for _ in images]


class _Locator:
    def detect_objects(self, images: list[Any], name: str, threshold: float) -> list[dict[str, Any]]:
        if name == "dog":
            return [{"count": 2, "bboxes": [[10, 20, 50, 60], [0, 0, 5, 5]], "scores": [0.91234, 0.2]}]
        return [{"count": 0, "bboxes": [], "scores": []}]


def _app(captioner: _Captioner | None = None) -> Any:
    return SimpleNamespace(
        captioner=captioner or _Captioner(),
        deep_captioner=None,
        florence2=_Florence(),
        aesthetic=_Clip(),
        locator=_Locator(),
    )


@pytest.fixture(autouse=True)
def _ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        analysis,
        "ocr_pages",
        lambda app, images, **k: [{"text": "OPEN 24 HOURS", "text_regions": []} for _ in images],
    )


def _caption_tool(app: Any) -> Any:
    tools: dict[str, Any] = {}

    class _Mcp:
        def tool(self, *a: Any, **k: Any) -> Any:
            return lambda fn: tools.setdefault(fn.__name__, fn)

    text.register(_Mcp())  # type: ignore[arg-type]
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=app))
    return lambda src, **kw: tools["caption"](ctx, src, **kw)


@pytest.fixture
def photo(tmp_path: Any) -> str:
    """Noise, so the router's pixel test calls it a photo."""
    path = tmp_path / "photo.png"
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (120, 200, 3), dtype=np.uint8)).save(path)
    return str(path)


def test_the_default_is_still_a_string(photo: str) -> None:
    out = _caption_tool(_app())(photo)
    assert out == [f'Image type: {CAPTION_IMAGE_TYPES[0]}. A dog on a sofa. Visible text: "OPEN 24 HOURS".']


def test_structured_reports_model_type_probability_and_text_counts(photo: str) -> None:
    caption = _caption_tool(_app())
    [out] = caption(photo, structured=True)
    assert out["caption"] == caption(photo)[0]
    assert out["caption_model"] == CAPTION_MODEL_LFM
    assert out["image_type_detail"] == {"label": CAPTION_IMAGE_TYPES[0], "probability": 0.62}
    assert out["visible_text_info"] == {"words_shown": 3, "words_omitted": 0}
    assert "crop_box" not in out


def test_structured_names_the_florence_fallback(photo: str) -> None:
    [out] = _caption_tool(_app(_Captioner(fail=OSError("no onnx"))))(photo, structured=True)
    assert out["caption_model"] == CAPTION_MODEL_FLORENCE
    assert "image_type_detail" not in out  # the type line is not measured on Florence-2, so it is not added


def test_structured_region_reports_the_box_captioned(photo: str) -> None:
    [out] = _caption_tool(_app())(photo, structured=True, region=[100, 50, 110, 60])
    # 10 px box: 15% pad, then widened to 32 px about its centre (105, 55), clipped to the 200x120 image.
    assert out["crop_box"] == [89, 39, 121, 71] and out["image_size"] == [200, 120]


def test_visible_text_info_counts_the_cut() -> None:
    long = "\n".join(f"line{i} word" for i in range(300))
    assert visible_text_info(long) == {"words_shown": 400 - 133, "words_omitted": 600 - 267}
    assert visible_text_info("") is None


def test_verify_objects_keeps_sam3s_boxes(photo: str) -> None:
    analysis_caption = "A dog next to a cat."
    app = _app()
    out = analysis.verify_objects(app, Image.open(photo), analysis_caption)
    assert out["verified_objects"] == ["dog"] and out["unverified_objects"] == ["cat"]
    assert out["verified_object_boxes"] == {
        "dog": {
            "top_box": [10.0, 20.0, 50.0, 60.0],
            "top_box_norm": [50, 167, 250, 500],
            "top_score": 0.9123,
            "candidate_count": 2,
        }
    }
    assert out["image_size"] == [200, 120]


def test_verify_objects_on_a_region_reports_page_coordinates(photo: str) -> None:
    [out] = _caption_tool(_app())(photo, verify_objects=True, region=[100, 50, 160, 110])
    crop_x, crop_y = out["crop_box"][:2]
    assert out["verified_object_boxes"]["dog"]["top_box"] == [
        10.0 + crop_x,
        20.0 + crop_y,
        50.0 + crop_x,
        60.0 + crop_y,
    ]
    assert out["image_size"] == [200, 120]
