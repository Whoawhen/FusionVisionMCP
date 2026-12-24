"""What leaves a tool: diagnostics dropped, `skipped` reasons kept, numbers rounded, text compact."""

import asyncio
import json
import math
from typing import Any

from mcp.server.mcpserver import MCPServer

from fusion_vision_mcp.analysis import same_box
from fusion_vision_mcp.present import compact_text, presentable
from fusion_vision_mcp.tools import _PresentableResults


def _count() -> dict[str, Any]:
    return {
        "count": 1,
        "detector": "grounding_dino",
        "_routing": {"backend": "grounding_dino", "unique_colors_per_1k_px": 80.0},
        "adaptive_threshold": {"used": True},
        "bboxes": [[1.23456, 2.0, 3.98765, 4.0]],
        "scores": [0.123456789],
        "count_check": {"replies": ["yes"]},
        "box_check": {"reply": "[...]", "parse_ok": True, "skipped": "LFM3 could not load"},
        "count_agreement": {"agree": True, "lfm_count": 1, "lfm_reply": "1"},
    }


def test_diagnostics_go_and_reasons_stay() -> None:
    out = presentable(_count())
    assert "_routing" not in out and "adaptive_threshold" not in out
    assert "count_check" not in out  # nothing left in it that a caller can use
    assert out["box_check"] == {"skipped": "LFM3 could not load"}
    assert out["count_agreement"] == {"agree": True, "lfm_count": 1}
    assert out["count"] == 1 and out["detector"] == "grounding_dino"


def test_numbers_are_rounded_and_never_nan() -> None:
    out = presentable({**_count(), "gap": math.nan})
    assert out["bboxes"] == [[1.2, 2.0, 4.0, 4.0]]
    assert out["scores"] == [0.1235]
    assert out["gap"] is None


def test_the_input_is_not_changed() -> None:
    value = _count()
    presentable(value)
    assert value == _count()


def test_text_blocks_are_compact_and_strings_stay_verbatim() -> None:
    assert compact_text([{"a": 1, "b": [1, 2]}]) == ['{"a":1,"b":[1,2]}']
    assert compact_text(["Caf\u00e9, 5 \u20ac"]) == ["Caf\u00e9, 5 \u20ac"]


def test_text_and_structured_content_agree() -> None:
    mcp = MCPServer("test")

    @_PresentableResults(mcp).tool()
    def toy() -> list[dict[str, Any]]:
        """Two results."""
        return [_count(), {"count": 0}]

    res = asyncio.run(mcp.call_tool("toy", {}))
    assert [json.loads(c.text) for c in res.content] == res.structured_content["result"]


def test_same_box_flags_two_names_on_one_region() -> None:
    assert same_box([0, 0, 100, 100], [1, 0, 100, 100])
    assert not same_box([0, 0, 100, 100], [0, 0, 100, 60])
