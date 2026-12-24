"""`spatial_relations`' output fields (Output_And_Ingestion_Plan step 10), checked without models: the shared locating
step (`analysis.locate_related`), the names it did not report, each object's score and normalised box, the gap as a
share of the diagonal, and the page a multi-page PDF was measured on."""

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from fusion_vision_mcp import analysis
from fusion_vision_mcp.analysis import locate_related
from fusion_vision_mcp.tools import detection
from fusion_vision_mcp.tools.detection import _with_diagonal_shares


class _Counter:
    """Grounding DINO stand-in: a box for each name in `found`, nothing otherwise."""

    def __init__(self, found: dict[str, list[tuple[list[float], float]]]) -> None:
        self.found = found
        self.asked: list[str] = []

    def detect_objects(self, images: list, name: str, **kwargs: Any) -> list[dict[str, Any]]:
        self.asked.append(name)
        hits = self.found.get(name, [])
        return [
            {
                "count": len(hits),
                "bboxes": [b for b, _ in hits],
                "points": [[0, 0]] * len(hits),
                "labels": [name] * len(hits),
                "scores": [s for _, s in hits],
            }
        ]


class _Segmenter:
    def segment(self, image: Image.Image, boxes: list[list[int]]) -> list[np.ndarray]:
        masks = []
        for x1, y1, x2, y2 in boxes:
            m = np.zeros((image.height, image.width), dtype=bool)
            m[y1:y2, x1:x2] = True
            masks.append(m)
        return masks


def test_locate_related_reports_scores_boxes_and_misses() -> None:
    counter = _Counter({"cup": [([10, 10, 30, 30], 0.4), ([50, 0, 100, 50], 0.81234)]})
    app: Any = SimpleNamespace(counter=counter)
    out = locate_related(app, Image.new("RGB", (100, 50)), ["cup", "nonexistent"])
    assert out["not_found"] == ["nonexistent"] and out["truncated"] == []
    [cup] = out["located"]
    assert cup == {
        "id": "cup#0",
        "label": "cup",
        "box": [50, 0, 100, 50],
        "box_norm": [500, 0, 1000, 1000],
        "score": 0.8123,
    }


def test_locate_related_names_what_the_ceiling_cut() -> None:
    names = [f"thing{i}" for i in range(14)]
    app: Any = SimpleNamespace(counter=_Counter({n: [([0, 0, 5, 5], 0.5)] for n in names}))
    out = locate_related(app, Image.new("RGB", (10, 10)), names)
    assert len(out["located"]) == 12 and out["truncated"] == ["thing12", "thing13"]
    assert app.counter.asked == names[:12]


def test_gap_share_is_scale_free() -> None:
    def gap_share(scale: int) -> float:
        a = np.zeros((40 * scale, 100 * scale), dtype=bool)
        b = np.zeros_like(a)
        a[10 * scale : 30 * scale, 5 * scale : 25 * scale] = True
        b[10 * scale : 30 * scale, 60 * scale : 80 * scale] = True
        from fusion_vision_mcp import geometry

        rel = _with_diagonal_shares(geometry.relation(a, b), float(np.hypot(100 * scale, 40 * scale)))
        assert rel["gap"] > 0
        return float(rel["gap_diagonal_share"])

    assert gap_share(1) == pytest.approx(gap_share(2), abs=0.01)


def test_a_nan_gap_stays_unmeasured() -> None:
    rel = _with_diagonal_shares({"gap": float("nan"), "embed_depth": 0.0}, 100.0)
    assert np.isnan(rel["gap_diagonal_share"]) and rel["embed_depth_diagonal_share"] == 0.0


def _spatial_tool(app: Any) -> Any:
    tools: dict[str, Any] = {}

    class _Mcp:
        def tool(self, *a: Any, **k: Any) -> Any:
            return lambda fn: tools.setdefault(fn.__name__, fn)

    detection.register(_Mcp())  # type: ignore[arg-type]
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=app))
    return lambda src, objects, **kw: tools["spatial_relations"](ctx, src, objects, **kw)


def test_the_tool_reports_misses_and_the_pdf_page(tmp_path: Any) -> None:
    pdf = tmp_path / "two.pdf"
    page = Image.new("RGB", (100, 60), "white")
    page.save(pdf, format="PDF", save_all=True, append_images=[page])
    app: Any = SimpleNamespace(
        counter=_Counter({"cup": [([5, 5, 20, 20], 0.9)], "plate": [([40, 5, 60, 20], 0.7)]}), segmenter=_Segmenter()
    )
    out = _spatial_tool(app)(str(pdf), ["cup", "plate", "fork"], pages=[2])
    assert out["not_found"] == ["fork"] and "truncated_objects" not in out
    assert out["assessed_page"] == 2 and out["assessed_page_count"] == 2
    assert [o["score"] for o in out["objects"]] == [0.9, 0.7]
    assert "gap_diagonal_share" in out["relations"][0]


def test_a_single_image_with_everything_found_has_no_new_top_level_keys(tmp_path: Any) -> None:
    path = tmp_path / "x.png"
    Image.new("RGB", (100, 60), "white").save(path)
    app: Any = SimpleNamespace(
        counter=_Counter({"cup": [([5, 5, 20, 20], 0.9)], "plate": [([40, 5, 60, 20], 0.7)]}), segmenter=_Segmenter()
    )
    out = _spatial_tool(app)(str(path), ["cup", "plate"])
    assert set(out) == {"image_size", "mask_resolution", "objects", "relations"}


def test_nothing_found_still_names_the_misses(tmp_path: Any) -> None:
    path = tmp_path / "x.png"
    Image.new("RGB", (100, 60), "white").save(path)
    app: Any = SimpleNamespace(counter=_Counter({}), segmenter=_Segmenter())
    out = _spatial_tool(app)(str(path), ["cup"])
    assert out["objects"] == [] and out["not_found"] == ["cup"]


def _two_cups(tmp_path: Any) -> tuple[str, Any]:
    path = tmp_path / "cups.png"
    Image.new("RGB", (100, 60), "white").save(path)
    counter = _Counter({"cup": [([5, 5, 20, 20], 0.9)], "plate": [([40, 5, 60, 20], 0.7)]})
    return str(path), SimpleNamespace(counter=counter, segmenter=_Segmenter())


def test_caller_boxes_replace_locating(tmp_path: Any) -> None:
    src, app = _two_cups(tmp_path)
    out = _spatial_tool(app)(src, ["cup", "cup"], boxes=[[60.4, 5, 80.2, 20], [80, 5, 140, 20]])
    assert app.counter.asked == []
    assert [o["id"] for o in out["objects"]] == ["cup#0", "cup#1"]
    # Grown to whole pixels, clipped at the image's edge.
    assert [o["box"] for o in out["objects"]] == [[60, 5, 81, 20], [80, 5, 100, 20]]
    assert all(o["score"] is None and o["box_source"] == "caller" for o in out["objects"])
    assert out["relations"][0]["state"] == "overlapping"


def test_a_null_box_is_located_as_usual(tmp_path: Any) -> None:
    src, app = _two_cups(tmp_path)
    out = _spatial_tool(app)(src, ["cup", "plate", "fork"], boxes=[[60, 5, 80, 20], None, None])
    cup, plate = out["objects"]
    assert app.counter.asked == ["plate", "fork"] and out["not_found"] == ["fork"]
    assert cup["box_source"] == "caller" and cup["box"] == [60, 5, 80, 20]
    assert "box_source" not in plate and plate["score"] == 0.7


def test_all_null_boxes_change_nothing(tmp_path: Any) -> None:
    src, app = _two_cups(tmp_path)
    tool = _spatial_tool(app)
    # Serialised, because an unmeasurable field is NaN, which never equals itself.
    given, omitted = tool(src, ["cup", "plate"], boxes=[None, None]), tool(src, ["cup", "plate"])
    assert json.dumps(given) == json.dumps(omitted)


@pytest.mark.parametrize(
    ("boxes", "message"),
    [
        ([[0, 0, 5, 5]], "align"),
        ([[0, 0, 5], None], "x2 > x1"),
        ([[9, 0, 5, 5], None], "x2 > x1"),
        ([[0, 5, 5, 5], None], "x2 > x1"),
        ([[0, 0, float("inf"), 5], None], "x2 > x1"),
        ([None, [100, 0, 120, 5]], "outside"),
        ([None, [-9, 0, 0, 5]], "outside"),
    ],
)
def test_bad_caller_boxes_are_refused(tmp_path: Any, boxes: Any, message: str) -> None:
    src, app = _two_cups(tmp_path)
    with pytest.raises(ValueError, match=message):
        _spatial_tool(app)(src, ["cup", "plate"], boxes=boxes)
    assert app.counter.asked == []


def test_the_cross_check_locates_as_the_tool_does(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_locate(app: Any, image: Any, names: Any) -> dict[str, Any]:
        seen.extend(names)
        return {"located": [], "not_found": list(names), "truncated": []}

    monkeypatch.setattr(analysis, "locate_related", fake_locate)
    assert analysis._spatial_measurement(SimpleNamespace(), Image.new("RGB", (8, 8)), ["hand", "shield"]) is None
    assert seen == ["hand", "shield"]
