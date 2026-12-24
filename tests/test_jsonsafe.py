"""Tool results are valid JSON: no bare NaN / Infinity (Output_And_Ingestion_Plan step 8)."""

import asyncio
import json
import math
from typing import Any

import numpy as np
from mcp.server.mcpserver import MCPServer

from fusion_vision_mcp import geometry
from fusion_vision_mcp.jsonsafe import finite_json
from fusion_vision_mcp.tools import _PresentableResults, aesthetics, detection, register_all, status, text, vqa


def _strict(value: Any) -> str:
    return json.dumps(value, allow_nan=False)


def _no_constants(name: str) -> Any:
    raise AssertionError(f"non-JSON constant {name} in a tool result")


def test_finite_json_replaces_non_finite_floats_only() -> None:
    value = {"a": math.nan, "b": [1.5, math.inf, -math.inf], "c": (0.0, math.nan), "d": "nan", "e": 3, "f": None}
    assert finite_json(value) == {"a": None, "b": [1.5, None, None], "c": (0.0, None), "d": "nan", "e": 3, "f": None}


def test_finite_json_keeps_key_order_and_numpy_floats() -> None:
    value = {"z": 1.0, "a": np.float64(math.nan), "m": np.float64(2.5)}
    out = finite_json(value)
    assert list(out) == ["z", "a", "m"]
    assert out["a"] is None and out["m"] == 2.5


def test_finite_json_leaves_finite_results_equal() -> None:
    value = {"count": 2, "bboxes": [[1.0, 2.0, 3.0, 4.0]], "scores": [0.5, 0.25], "labels": ["a", "b"]}
    assert finite_json(value) == value
    assert _strict(finite_json(value)) == _strict(value)


def test_geometry_unmeasurable_values_become_json_null() -> None:
    empty = np.zeros((64, 64), dtype=bool)
    tiny = np.zeros((64, 64), dtype=bool)
    tiny[30:33, 30:33] = True
    disc = np.zeros((128, 128), dtype=bool)
    yy, xx = np.ogrid[:128, :128]
    disc[(yy - 64) ** 2 + (xx - 64) ** 2 < 40**2] = True
    rod = np.zeros((128, 128), dtype=bool)
    rod[60:68, 10:118] = True
    results = [
        geometry.relation(empty, empty),
        geometry.describe(tiny),
        geometry.count_lobes(disc),
        geometry.count_lobes(rod),
        geometry.count_lobes(tiny),
        geometry.rule_of_thirds([0, 0, 0, 0], (0, 0)),
    ]
    assert any(isinstance(v, float) and math.isnan(v) for r in results for v in r.values())
    for result in results:
        _strict(finite_json(result))


def test_registered_tool_returns_null_not_nan() -> None:
    mcp = MCPServer("test")
    wrapped = _PresentableResults(mcp)

    @wrapped.tool()
    def toy() -> dict[str, Any]:
        """A tool that returns unmeasurable values."""
        return {"gap": math.nan, "values": [1.0, math.inf], "note": "x"}

    result = asyncio.run(mcp.call_tool("toy", {}))
    payload = json.loads(result.content[0].text, parse_constant=_no_constants)
    assert payload == {"gap": None, "values": [1.0, None], "note": "x"}


def test_wrapping_leaves_the_tool_listing_unchanged() -> None:
    """The wrapper must not change any name, description or schema a client sees."""
    plain = MCPServer("test")
    for module in (text, detection, vqa, aesthetics, status):
        module.register(plain)
    wrapped = MCPServer("test")
    register_all(wrapped)

    def listing(server: MCPServer) -> list[dict[str, Any]]:
        return [t.model_dump(mode="json") for t in asyncio.run(server.list_tools())]

    assert listing(wrapped) == listing(plain)
