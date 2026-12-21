"""RGBA cutouts (Track N 1b), without models: the gate's trimap and crop, the ViTMatte step with a stand-in matter,
every raw-mask fallback, and `detect_objects(cutouts=true)`."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from fusion_vision_mcp import annotator
from fusion_vision_mcp.constants import CUTOUT_BAND_PX, CUTOUT_MAX, CUTOUT_SIDE
from fusion_vision_mcp.cutouts import CUTOUT_FORMAT, crop_box, cutout_alpha, matte_alpha, rgba_cutout, trimap
from fusion_vision_mcp.tools import detection


class _HalfMatter:
    """ViTMatte stand-in: alpha 0.5 everywhere; records each crop's size."""

    def __init__(self) -> None:
        self.sizes: list[tuple[int, int]] = []

    def alpha(self, image: Image.Image, tri: np.ndarray) -> np.ndarray:
        assert (image.height, image.width) == tri.shape
        self.sizes.append(image.size)
        return np.full(tri.shape, 0.5)


class _BrokenMatter:
    def alpha(self, image: Image.Image, tri: np.ndarray) -> np.ndarray:
        raise RuntimeError("boom")


def _square(h: int = 200, w: int = 300, box: tuple[int, int, int, int] = (100, 50, 200, 150)) -> np.ndarray:
    m = np.zeros((h, w), bool)
    x1, y1, x2, y2 = box
    m[y1:y2, x1:x2] = True
    return m


def test_trimap_band_is_k_each_side() -> None:
    t = trimap(_square())
    k = CUTOUT_BAND_PX
    assert t[100, 150] == 1.0 and t[0, 0] == 0.0
    assert t[100, 100] == 0.5 and t[100, 100 - k] == 0.5 and t[100, 100 - k - 1] == 0.0
    assert t[100, 100 + k - 1] == 0.5 and t[100, 100 + k] == 1.0


def test_crop_box_pads_by_three_k_and_clips() -> None:
    k = CUTOUT_BAND_PX
    assert crop_box(_square()) == (100 - 3 * k, 50 - 3 * k, 200 + 3 * k, 150 + 3 * k)
    assert crop_box(_square(box=(0, 0, 10, 10))) == (0, 0, 10 + 3 * k, 10 + 3 * k)
    assert crop_box(np.zeros((5, 5), bool)) is None


def test_matte_decides_only_the_unknown_band() -> None:
    mask = _square()
    a, reason = matte_alpha(Image.new("RGB", (300, 200)), mask, _HalfMatter())
    t = trimap(mask)
    assert reason is None
    assert (a[t == 0.5] == 0.5).all() and (a[t == 1.0] == 1.0).all() and (a[t == 0.0] == 0.0).all()


@pytest.mark.parametrize(
    ("mask", "reason"),
    [
        (np.zeros((200, 300), bool), "empty mask"),
        (_square(box=(100, 50, 110, 150)), "mask thinner than the matting band"),
        (np.ones((200, 300), bool), "mask fills its crop"),
    ],
)
def test_unmattable_masks_fall_back(mask: np.ndarray, reason: str) -> None:
    a, source, why = cutout_alpha(Image.new("RGB", (CUTOUT_SIDE, 200)), mask, _HalfMatter())
    assert source == "raw_mask" and why == reason and np.array_equal(a, mask.astype(float))


def test_no_matter_or_a_failing_one_falls_back() -> None:
    mask = _square()
    img = Image.new("RGB", (300, 200))
    assert cutout_alpha(img, mask, None)[1:] == ("raw_mask", "ViTMatte unavailable")
    a, source, why = cutout_alpha(img, mask, _BrokenMatter())
    assert (source, why) == ("raw_mask", "ViTMatte failed: RuntimeError") and np.array_equal(a, mask.astype(float))


def test_matting_runs_at_the_gate_scale_and_comes_back_full_size() -> None:
    """A 300x200 image is matted at 1024 wide (the gate's scale, upscaling too) and returned at 300x200."""
    matter = _HalfMatter()
    a, source, why = cutout_alpha(Image.new("RGB", (300, 200)), _square(), matter)
    assert (source, why) == ("vitmatte", None) and a.shape == (200, 300)
    s = CUTOUT_SIDE / 300
    k = CUTOUT_BAND_PX
    [(cw, ch)] = matter.sizes
    assert abs(cw - (round(100 * s) + 6 * k)) <= 2 and abs(ch - (round(100 * s) + 6 * k)) <= 2
    assert a[100, 150] == 1.0 and a[0, 0] == 0.0 and 0 < a[100, 100] < 1


def test_rgba_cutout_crops_to_the_alpha() -> None:
    alpha = np.zeros((20, 30))
    alpha[5:10, 8:20] = 1.0
    alpha[4, 8] = 0.5
    img = Image.new("RGB", (30, 20), (200, 10, 10))
    rgba, box = rgba_cutout(img, alpha)  # type: ignore[misc]
    assert box == [8, 4, 20, 10] and rgba.mode == "RGBA" and rgba.size == (12, 6)
    assert rgba.getpixel((0, 0)) == (200, 10, 10, 128) and rgba.getpixel((1, 0))[3] == 0
    assert rgba_cutout(img, np.zeros((20, 30))) is None


def _sam3(n: int, w: int) -> Any:
    step = w // max(n, 1)
    boxes = [[i * step + 2.0, 10.0, i * step + step - 2.0, 190.0] for i in range(n)]
    return lambda: [
        {
            "detector": "sam3",
            "count": n,
            "bboxes": [list(b) for b in boxes],
            "points": [[(b[0] + b[2]) / 2, 100] for b in boxes],
            "labels": ["cat"] * n,
            "scores": [round(0.9 - 0.01 * i, 2) for i in range(n)],
        }
    ]


class _BoxSegmenter:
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


def _tool(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, result: Any, app: Any, w: int = 1200) -> Any:
    monkeypatch.setattr(detection, "execute_detection", lambda a, images, name, **k: result())
    monkeypatch.setattr(annotator, "_temp_dir", lambda: str(tmp_path / "cut"))
    tools: dict[str, Any] = {}

    class _Mcp:
        def tool(self, *a: Any, **k: Any) -> Any:
            return lambda fn: tools.setdefault(fn.__name__, fn)

    detection.register(_Mcp())  # type: ignore[arg-type]
    path = tmp_path / "x.png"
    Image.new("RGB", (w, 200), (0, 120, 0)).save(path)
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=app))
    return lambda **kw: tools["detect_objects"](ctx, str(path), **kw)


def test_detect_default_adds_no_cutout_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    app = SimpleNamespace(segmenter=_BoxSegmenter(), matter=_HalfMatter())
    [out] = _tool(monkeypatch, tmp_path, _sam3(3, 1200), app)(object_name="cat")
    assert "cutouts" not in out and "cutout_format" not in out and app.segmenter.asked == [] and not app.matter.sizes


def test_detect_cutouts_are_index_aligned_pngs(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    app = SimpleNamespace(segmenter=_BoxSegmenter(), matter=_HalfMatter())
    [out] = _tool(monkeypatch, tmp_path, _sam3(3, 1200), app)(object_name="cat", cutouts=True)
    assert out["cutout_format"] == CUTOUT_FORMAT and len(out["cutouts"]) == len(out["bboxes"]) == 3
    assert "masks" not in out
    for c, b in zip(out["cutouts"], out["bboxes"], strict=True):
        assert c["alpha"] == "vitmatte" and "fallback_reason" not in c
        x1, y1, x2, y2 = c["box"]
        # The stand-in's 0.5 alpha fills the whole unknown band, which reaches about k px (at 1024) outside the mask.
        assert abs(x1 - b[0]) <= 2 * CUTOUT_BAND_PX and abs(y1 - b[1]) <= 2 * CUTOUT_BAND_PX and x2 > x1 and y2 > y1
        with Image.open(c["path"]) as im:
            assert im.mode == "RGBA" and im.size == (x2 - x1, y2 - y1)


def test_detect_cutouts_reuse_the_masks_and_follow_max_boxes(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    app = SimpleNamespace(segmenter=_BoxSegmenter(), matter=_HalfMatter())
    [out] = _tool(monkeypatch, tmp_path, _sam3(4, 1200), app)(object_name="cat", masks=True, cutouts=True, max_boxes=2)
    assert len(app.segmenter.asked) == 1 and len(out["masks"]) == len(out["cutouts"]) == 2


def test_detect_cutouts_stop_at_the_cap(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    n = CUTOUT_MAX + 2
    app = SimpleNamespace(segmenter=_BoxSegmenter(), matter=_HalfMatter())
    [out] = _tool(monkeypatch, tmp_path, _sam3(n, 2400), app, w=2400)(object_name="cat", cutouts=True)
    assert len(out["cutouts"]) == n and all(out["cutouts"][:CUTOUT_MAX]) and out["cutouts"][CUTOUT_MAX:] == [None, None]
    assert len(app.segmenter.asked[0]) == CUTOUT_MAX


def test_detect_cutouts_without_vitmatte_use_the_mask(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    app = SimpleNamespace(segmenter=_BoxSegmenter(), matter=None)
    [out] = _tool(monkeypatch, tmp_path, _sam3(1, 1200), app)(object_name="cat", cutouts=True)
    [c] = out["cutouts"]
    assert (c["alpha"], c["fallback_reason"]) == ("raw_mask", "ViTMatte unavailable")
    with Image.open(c["path"]) as im:
        assert set(np.asarray(im)[..., 3].ravel()) == {255}


def test_detect_no_box_means_no_cutout(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    app = SimpleNamespace(segmenter=_BoxSegmenter(), matter=_HalfMatter())
    [out] = _tool(monkeypatch, tmp_path, _sam3(0, 1200), app)(object_name="unicorn", cutouts=True)
    assert out["cutouts"] == [] and app.segmenter.asked == []


def test_prune_keeps_recent_cutouts_and_drops_old_ones(tmp_path: Any) -> None:
    old, new, other = tmp_path / "cutout_a.png", tmp_path / "cutout_b.png", tmp_path / "keep.png"
    for p in (old, new, other):
        p.write_bytes(b"x")
    import os

    os.utime(old, (0, 0))
    assert annotator.prune_annotated(str(tmp_path)) == 1
    assert not old.exists() and new.exists() and other.exists()


# ---- `segment`: prompted SAM2 with no name ----


class _PromptSegmenter:
    """SAM2 stand-in for `segment_prompt`: the box filled in, or a 20 px square around the first click."""

    def __init__(self) -> None:
        self.asked: list[dict[str, Any]] = []

    def segment_prompt(self, image: Image.Image, points=None, labels=None, box=None) -> tuple[np.ndarray, float]:  # type: ignore[no-untyped-def]
        self.asked.append({"points": points, "box": box})
        m = np.zeros((image.height, image.width), bool)
        if box is not None:
            x1, y1, x2, y2 = box
            m[y1:y2, x1:x2] = True
        else:
            x, y = (int(v) for v in points[0])
            m[max(0, y - 10) : y + 10, max(0, x - 10) : x + 10] = True
        return m, 0.9


def _segment_tool(tmp_path: Any, app: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(annotator, "_temp_dir", lambda: str(tmp_path / "cut"))
    tools: dict[str, Any] = {}

    class _Mcp:
        def tool(self, *a: Any, **k: Any) -> Any:
            return lambda fn: tools.setdefault(fn.__name__, fn)

    detection.register(_Mcp())  # type: ignore[arg-type]
    path = tmp_path / "s.png"
    Image.new("RGB", (300, 200), (0, 120, 0)).save(path)
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=app))
    return lambda **kw: tools["segment"](ctx, str(path), **kw)


def test_segment_box_clips_and_reports(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    from fusion_vision_mcp.constants import SEGMENT_RELIABILITY
    from fusion_vision_mcp.masks import rle_decode

    seg = _PromptSegmenter()
    [out] = _segment_tool(tmp_path, SimpleNamespace(segmenter=seg, matter=None), monkeypatch)(
        box=[-5.5, 10.2, 120.4, 400]
    )
    assert seg.asked == [{"points": None, "box": [0, 10, 121, 200]}]
    assert out["prompt"] == "box" and out["reliability"]["mean_iou"] == SEGMENT_RELIABILITY["box"]
    assert out["mask_box"] == [0, 10, 121, 200] and out["image_size"] == [300, 200] and out["predicted_iou"] == 0.9
    assert rle_decode(out["mask"]).sum() == 121 * 190 and "cutout" not in out


def test_segment_points_need_three_without_a_box(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    tool = _segment_tool(tmp_path, SimpleNamespace(segmenter=_PromptSegmenter(), matter=None), monkeypatch)
    with pytest.raises(ValueError, match="at least 3"):
        tool(points=[[50, 50], [60, 60]])
    [out] = tool(points=[[50, 50], [60, 60], [70, 70]])
    assert out["prompt"] == "points"
    [both] = tool(box=[10, 10, 100, 100], points=[[50, 50]])
    assert both["prompt"] == "box_and_points"


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({}, "give a box"),
        ({"box": [10, 10, 5, 50]}, "x2 > x1"),
        ({"box": [400, 10, 500, 50]}, "outside the image"),
        ({"points": [[1, 1], [2, 2], [300, 5]]}, "inside the image"),
        ({"points": [[1, 1, 1], [2, 2], [3, 3]]}, r"\[x, y\]"),
    ],
)
def test_segment_rejects_bad_prompts(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, kw: dict, match: str) -> None:
    tool = _segment_tool(tmp_path, SimpleNamespace(segmenter=_PromptSegmenter(), matter=None), monkeypatch)
    with pytest.raises(ValueError, match=match):
        tool(**kw)


def test_segment_cutout(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    app = SimpleNamespace(segmenter=_PromptSegmenter(), matter=_HalfMatter())
    [out] = _segment_tool(tmp_path, app, monkeypatch)(box=[50, 40, 250, 180], cutout=True)
    assert out["cutout_format"] == CUTOUT_FORMAT and out["cutout"]["alpha"] == "vitmatte"
    with Image.open(out["cutout"]["path"]) as im:
        assert im.mode == "RGBA"
