"""When a model cannot load, for lack of memory as much as of access, the tool falls back as documented."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from fusion_vision_mcp import analysis, tables
from fusion_vision_mcp.detection_policy import execute_detection
from fusion_vision_mcp.memory import ModelMemoryError

ERRORS = [ModelMemoryError("no room"), OSError("gated"), ImportError("missing")]


class Unavailable:
    """A model whose every method fails to load it."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    def __getattr__(self, name: str) -> Any:
        def fail(*_: Any, **__: Any) -> Any:
            raise self._error

        return fail


class Detector:
    def __init__(self) -> None:
        self.sizes: list[tuple[int, int]] = []

    def detect_objects(self, images: list[Image.Image], name: str, **_: Any) -> list[dict[str, Any]]:
        self.sizes += [i.size for i in images]
        return [{"count": 0, "bboxes": [], "points": [], "labels": [], "scores": []} for _ in images]


def photo(side: int = 64) -> Image.Image:
    return Image.fromarray(np.random.default_rng(0).integers(0, 255, (side, side, 3), np.uint8))


def flat(side: int = 64) -> Image.Image:
    return Image.new("RGB", (side, side), "white")


@pytest.mark.parametrize("error", ERRORS)
@pytest.mark.parametrize(("image", "fallback"), [(photo(), "grounding_dino"), (flat(), "florence2")])
def test_detect_falls_back_without_sam3(error: Exception, image: Image.Image, fallback: str) -> None:
    app: Any = SimpleNamespace(locator=Unavailable(error), counter=Detector(), florence2=Detector())
    result = execute_detection(app, [image], "dog", backend_preference="auto", locate=True)[0]
    assert result["detector"] == fallback


@pytest.mark.parametrize("error", ERRORS)
def test_a_count_survives_without_sam3(error: Exception) -> None:
    app: Any = SimpleNamespace(locator=Unavailable(error))
    assert analysis.crowd_range(app, photo(), "dog", 9) is None


@pytest.mark.parametrize("error", ERRORS)
def test_verify_objects_says_it_was_not_checked(error: Exception) -> None:
    app: Any = SimpleNamespace(locator=Unavailable(error))
    out = analysis.verify_objects(app, photo(), "A dog on a couch.")
    assert out["objects_checked"] == [] and "Not checked" in out["verify_objects_note"]


@pytest.mark.parametrize("error", ERRORS)
def test_caption_falls_back_to_florence_and_drops_the_type_line(error: Exception) -> None:
    florence = SimpleNamespace(caption=lambda images, level: ["A dog."] * len(images))
    app: Any = SimpleNamespace(
        captioner=Unavailable(error), deep_captioner=None, florence2=florence, aesthetic=Unavailable(error)
    )
    captions, _, types, _ = analysis.caption_parts_with_regions(app, [photo()], deep=False, read_text=False)
    assert captions == ["A dog."] and types == [""]
    app.captioner = florence_like = SimpleNamespace(caption=lambda images: ["A cat."] * len(images))
    assert florence_like and analysis.caption_parts_with_regions(app, [photo()], deep=False, read_text=False)[2] == [""]


@pytest.mark.parametrize("error", ERRORS)
def test_a_caption_survives_without_ocr_and_says_so(error: Exception) -> None:
    captioner = SimpleNamespace(caption=lambda images: ["A dog."] * len(images))
    app: Any = SimpleNamespace(
        captioner=captioner, deep_captioner=None, ocr_engine=Unavailable(error), aesthetic=Unavailable(error)
    )
    captions, lines, _ = analysis.caption_parts(app, [photo(), photo()])
    assert captions == ["A dog."] * 2 and lines == [analysis.CAPTION_TEXT_UNREAD] * 2
    assert analysis.caption_parts(app, [photo()], read_text=False)[1] == [""]
    with pytest.raises(type(error)):  # verify_text: no quote can be checked without the reading
        analysis.caption_parts_with_regions(app, [photo()], regions=True)


@pytest.mark.parametrize("error", ERRORS)
@pytest.mark.parametrize("mode", ["agree", "aggressive"])
def test_ocr_keeps_its_text_without_the_table_models(
    error: Exception, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tables, "img2table_tables", lambda image: [{"bbox": [0, 0, 9, 9], "rows": [[[0, 0, 9, 9]]]}])
    engine = SimpleNamespace(sharpened_pass=True)
    app = SimpleNamespace(table_finder=Unavailable(error), layout_finder=Unavailable(error), ocr_engine=engine)
    out = tables.read_tables(app, photo(), mode)
    assert out["tables"] == [] and "unavailable" in out["tables_note"]


@pytest.mark.parametrize("error", ERRORS)
def test_the_crop_check_is_skipped_without_clip(error: Exception) -> None:
    counter = SimpleNamespace(crop_check_reply=lambda crop, name: {"answer": "NO: cat"})
    app: Any = SimpleNamespace(box_counter=counter, aesthetic=Unavailable(error))
    result: dict[str, Any] = {
        "detector": "grounding_dino",
        "count": 1,
        "bboxes": [[5, 5, 50, 50]],
        "count_agreement": {"agree": False},
    }
    analysis.crop_check(app, photo(), "dog", result)
    assert result["count"] == 1 and "CLIP unavailable" in result["crop_check"]["skipped"]


def test_each_page_is_routed_by_its_own_pixels() -> None:
    grounding, florence = Detector(), Detector()
    app: Any = SimpleNamespace(locator=None, counter=grounding, florence2=florence)
    pages = [flat(40), photo(50), flat(60), photo(70)]
    results = execute_detection(app, pages, "dog", backend_preference="auto")
    assert [r["detector"] for r in results] == ["florence2", "grounding_dino"] * 2
    assert florence.sizes == [(40, 40), (60, 60)] and grounding.sizes == [(50, 50), (70, 70)]
