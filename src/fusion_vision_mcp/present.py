"""What a tool result looks like when it leaves the server: valid JSON, rounded, and without internal diagnostics.

The analysis helpers keep everything they measured (raw model replies, router statistics, full-precision floats),
because tests and the benchmark scripts read them. A calling model needs the measurement and how far to trust it, so
`tools.register_all` passes every result through `presentable` once, on the way out. Torch-free: on the eager path.
"""

from typing import Any, Final

import pydantic_core

from fusion_vision_mcp.jsonsafe import finite_json

#: Detector internals: which router branch fired and how the score floor was picked. `detector` still names the model.
_DIAGNOSTIC_KEYS: Final[frozenset[str]] = frozenset({"_routing", "adaptive_threshold"})

#: What is kept of each checking step's record. A step that could not run says so in `skipped`.
_CHECK_KEYS: Final[dict[str, frozenset[str]]] = {
    "count_check": frozenset({"skipped"}),
    "box_check": frozenset({"skipped", "note"}),
    "crop_check": frozenset({"skipped", "trigger", "count_before", "boxes_dropped", "count_reliability", "boxes"}),
}
#: Per box of `crop_check`: what the checking model called it instead (`other`) and whether it was dropped.
_CROP_BOX_KEYS: Final[frozenset[str]] = frozenset({"box", "other", "dropped", "note"})

#: Keys whose lists hold pixel coordinates; a tenth of a pixel is finer than any detector here.
_PIXEL_KEYS: Final[frozenset[str]] = frozenset(
    {
        "bbox",
        "bboxes",
        "box",
        "cell_boxes",
        "centroid",
        "crop_box",
        "mask_box",
        "nearest_gridpoint",
        "point",
        "points",
        "subject_box",
        "top_box",
    }
)
_PIXEL_DECIMALS: Final[int] = 1
_DECIMALS: Final[int] = 4


def _rounded(value: Any, decimals: int = _DECIMALS) -> Any:
    if isinstance(value, float):
        return round(float(value), decimals)
    if isinstance(value, dict):
        # A dict starts over at the general precision: `{"box": [...], "closeness": 0.684}` under `boxes`.
        return {k: _rounded(v, _PIXEL_DECIMALS if k in _PIXEL_KEYS else _DECIMALS) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v, decimals) for v in value]
    return value


def _trimmed(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_trimmed(v) for v in value]
    if not isinstance(value, dict):
        return value
    out: dict[str, Any] = {}
    for key, item in value.items():
        if key in _DIAGNOSTIC_KEYS:
            continue
        if key in _CHECK_KEYS and isinstance(item, dict):
            item = {k: v for k, v in item.items() if k in _CHECK_KEYS[key]}
            if isinstance(item.get("boxes"), list):
                item["boxes"] = [{k: v for k, v in b.items() if k in _CROP_BOX_KEYS} for b in item["boxes"]]
            if not item:
                continue
        elif key == "count_agreement" and isinstance(item, dict):
            item = {k: v for k, v in item.items() if k != "lfm_reply"}
        out[key] = _trimmed(item)
    return out


def presentable(value: Any) -> Any:
    """`value` as a caller should see it: diagnostics dropped, floats rounded, NaN and infinity as `null`."""
    return _rounded(finite_json(_trimmed(value)))


def compact_text(value: Any) -> list[str]:
    """The text blocks for a result: one per list item, as the SDK splits them, but JSON without indentation (the SDK
    indents by 2, which puts every coordinate on its own line and about doubles a table)."""
    items = value if isinstance(value, list) else [value]
    return [v if isinstance(v, str) else pydantic_core.to_json(v, fallback=str).decode() for v in items]


__all__ = ["compact_text", "presentable"]
