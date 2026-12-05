"""`caption(verify_objects=true)`'s noun matcher and decision, without loading SAM 3 (Wave 1 CAP-3)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from fusion_vision_mcp import routing
from fusion_vision_mcp.analysis import verify_objects
from fusion_vision_mcp.caption_objects import mentioned
from fusion_vision_mcp.constants import (
    VERIFY_OBJECTS_FLAT_NOTE,
    VERIFY_OBJECTS_NOTE,
    VERIFY_OBJECTS_UNAVAILABLE_NOTE,
)


def test_mentioned_finds_coco_categories_and_skips_non_objects() -> None:
    caption = "Two men sit at a dining table near a bus stop; an orange slice and a ball lie by the sofa."
    assert mentioned(caption) == {"person", "dining table", "orange", "sports ball", "couch"}
    # "bus stop" names a place, not a bus; "an orange shirt" is a colour.
    assert "bus" not in mentioned("A bus stop at night.")
    assert mentioned("A man in an orange shirt.") == {"person"}


class _Locator:
    def __init__(self, boxed: set[str]) -> None:
        self.boxed, self.asked = boxed, []

    def detect_objects(self, images: list[Any], name: str, threshold: float) -> list[dict[str, Any]]:
        self.asked.append((name, threshold))
        return [{"count": int(name in self.boxed)}]


@pytest.fixture
def photo(monkeypatch: pytest.MonkeyPatch) -> Image.Image:
    monkeypatch.setattr(routing, "choose_count_backend", lambda img: SimpleNamespace(backend="grounding_dino"))
    return Image.new("RGB", (64, 64))


def test_verify_objects_splits_named_objects_by_sam3_box(photo: Image.Image) -> None:
    loc = _Locator({"dog"})
    out = verify_objects(SimpleNamespace(locator=loc), photo, "A dog chases a frisbee.")
    assert out["verified_objects"] == ["dog"]
    assert out["unverified_objects"] == ["frisbee"]
    assert out["objects_checked"] == ["dog", "frisbee"]
    assert out["verify_objects_note"] == VERIFY_OBJECTS_NOTE
    assert {t for _, t in loc.asked} == {0.125}


def test_verify_objects_skips_flat_images(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(routing, "choose_count_backend", lambda img: SimpleNamespace(backend="florence2"))
    loc = _Locator(set())
    out = verify_objects(SimpleNamespace(locator=loc), Image.new("RGB", (64, 64)), "A dog.")
    assert out["objects_checked"] == [] and out["verify_objects_note"] == VERIFY_OBJECTS_FLAT_NOTE
    assert loc.asked == []


def test_verify_objects_without_sam3_says_unavailable(photo: Image.Image) -> None:
    class _Gated:
        def detect_objects(self, *a: Any, **k: Any) -> list[dict[str, Any]]:
            raise OSError("gated")

    out = verify_objects(SimpleNamespace(locator=_Gated()), photo, "A dog.")
    assert out["verified_objects"] == [] and out["unverified_objects"] == []
    assert out["verify_objects_note"] == VERIFY_OBJECTS_UNAVAILABLE_NOTE
