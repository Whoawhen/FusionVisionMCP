"""`estimate_depth` (Track N item 4), without models: closeness scaling, box and point ranks, the depth map file, and
prompt validation, with a stand-in for DPT-Hybrid."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from fusion_vision_mcp import annotator
from fusion_vision_mcp.analysis import closeness_map
from fusion_vision_mcp.constants import DEPTH_NOTE, DEPTH_RELIABILITY
from fusion_vision_mcp.tools import detection


class _Ramp:
    """DPT stand-in: inverse depth rising left to right (the right edge nearest)."""

    def inverse_depth(self, image: Image.Image) -> np.ndarray:
        return np.tile(np.linspace(0, 10, image.width, dtype=np.float32), (image.height, 1))


def _tool(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, depth: Any = None) -> Any:
    monkeypatch.setattr(annotator, "_temp_dir", lambda: str(tmp_path / "out"))
    tools: dict[str, Any] = {}

    class _Mcp:
        def tool(self, *a: Any, **k: Any) -> Any:
            return lambda fn: tools.setdefault(fn.__name__, fn)

    detection.register(_Mcp())  # type: ignore[arg-type]
    path = tmp_path / "d.png"
    Image.new("RGB", (200, 100)).save(path)
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=SimpleNamespace(depth=depth)))
    return lambda **kw: tools["estimate_depth"](ctx, str(path), **kw)


def test_closeness_is_percentile_scaled_and_clipped() -> None:
    c = closeness_map(np.linspace(0, 100, 101, dtype=np.float32)[None])
    assert c[0, 0] == 0 and c[0, -1] == 1 and c[0, 50] == pytest.approx(0.5)
    assert (closeness_map(np.ones((3, 3), np.float32)) == 0).all()


def test_boxes_and_points_get_closeness_and_ranks(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    [out] = _tool(tmp_path, monkeypatch, _Ramp())(
        boxes=[[0, 0, 40, 100], [160, 0, 200, 100], [80, 0, 120, 100]], points=[[190, 50], [10, 50]]
    )
    assert [b["rank"] for b in out["boxes"]] == [3, 1, 2]
    assert out["boxes"][1]["closeness"] > out["boxes"][2]["closeness"] > out["boxes"][0]["closeness"]
    assert [p["rank"] for p in out["points"]] == [1, 2] and out["points"][0]["closeness"] > 0.9
    assert out["reliability"] == DEPTH_RELIABILITY and out["note"] == DEPTH_NOTE and out["image_size"] == [200, 100]
    with Image.open(out["depth_map_path"]) as im:
        a = np.asarray(im)
        assert im.mode == "L" and im.size == (200, 100) and a[50, -1] == 255 and a[50, 0] == 0


def test_depth_map_can_be_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    [out] = _tool(tmp_path, monkeypatch, _Ramp())(points=[[5, 5]], depth_map=False)
    assert "depth_map_path" not in out and "boxes" not in out


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"depth_map": False}, "nothing to return"),
        ({"boxes": [[10, 10, 5, 50]]}, "x2 > x1"),
        ({"boxes": [[300, 0, 400, 50]]}, "outside the image"),
        ({"points": [[200, 5]]}, "inside the image"),
        ({"points": [[1, 2, 3]]}, r"\[x, y\]"),
    ],
)
def test_bad_prompts_are_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, kw: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _tool(tmp_path, monkeypatch, _Ramp())(**kw)


def test_no_model_is_an_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    with pytest.raises(ValueError, match="unavailable"):
        _tool(tmp_path, monkeypatch, None)()
