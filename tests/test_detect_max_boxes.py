"""`detect_objects(max_boxes=N)` (Output_And_Ingestion_Plan step 15), without models."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.server.mcpserver import MCPServer
from PIL import Image

from fusion_vision_mcp.tools import detection


def _sam3(images: list[Any], n: int = 6) -> list[dict[str, Any]]:
    boxes = [[i, i, i + 10, i + 10] for i in range(n)]
    return [
        {
            "detector": "sam3",
            "count": n,
            "bboxes": [list(b) for b in boxes],
            "points": [[b[0] + 5, b[1] + 5] for b in boxes],
            "labels": ["apple"] * n,
            "scores": [round(0.9 - 0.1 * i, 2) for i in range(n)],
        }
        for _ in images
    ]


@pytest.fixture
def tool(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    monkeypatch.setattr(detection, "execute_detection", lambda app, images, name, **k: _sam3(images))
    tools: dict[str, Any] = {}

    class _Mcp:
        def tool(self, *a: Any, **k: Any) -> Any:
            return lambda fn: tools.setdefault(fn.__name__, fn)

    detection.register(_Mcp())  # type: ignore[arg-type]
    path = tmp_path / "x.png"
    Image.new("RGB", (100, 100)).save(path)
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=SimpleNamespace()))
    return lambda **kw: tools["detect_objects"](ctx, str(path), **kw)


def test_default_keeps_every_box_and_adds_nothing(tool: Any) -> None:
    [out] = tool(object_name="apple")
    assert len(out["bboxes"]) == 6 and "total_candidates" not in out and "boxes_truncated" not in out


def test_max_boxes_cuts_every_per_box_field_together(tool: Any) -> None:
    [full] = tool(object_name="apple")
    [out] = tool(object_name="apple", max_boxes=3)
    for key in detection._PER_BOX_FIELDS:
        if key == "masks":  # only with masks=true (tests/test_masks.py)
            assert key not in out and key not in full
            continue
        assert out[key] == full[key][:3], key
    assert out["trust"] == ["top", "candidate", "candidate"]
    assert out["total_candidates"] == 6 and out["boxes_truncated"] is True
    assert out["image_size"] == full["image_size"]


def test_max_boxes_above_the_count_says_nothing_was_cut(tool: Any) -> None:
    [out] = tool(object_name="apple", max_boxes=50)
    assert len(out["bboxes"]) == 6 and out["total_candidates"] == 6 and out["boxes_truncated"] is False


def test_max_boxes_applies_to_each_name(tool: Any) -> None:
    out = tool(object_names=["apple", "pear"], max_boxes=2)
    assert all(len(v[0]["bboxes"]) == 2 and v[0]["total_candidates"] == 6 for v in out.values())


def test_max_boxes_below_one_is_refused() -> None:
    mcp = MCPServer("test")
    detection.register(mcp)
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="max_boxes"):
        asyncio.run(mcp.call_tool("detect_objects", {"src": "x.png", "object_name": "a", "max_boxes": 0}))
