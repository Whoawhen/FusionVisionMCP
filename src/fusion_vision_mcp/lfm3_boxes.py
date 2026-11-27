"""Reading LFM3-VL-2B's box reply, and C1's fusion rule, for `count_objects` (Counting_Improvement_Plan_2 step C1).

Ported verbatim from VisionBench at `d2a30f4`: `extract_json_array` and `parse_norm_boxes` from
`benchmarks/plan_c0_controls.py`, `fuse_count` (arm `gate_shipped0_lfm3_boxes` only) from
`benchmarks/plan_c1_gated_fusion.py`. Pure Python + `geometry`, so torch-free and on the eager import path. The gates
measured exactly this code: change it and the figures in `constants` no longer describe it.
"""

from __future__ import annotations

import json
import re
from typing import Any

from fusion_vision_mcp.geometry import envelope_indices, nested_indices


def extract_json_array(raw_text: str) -> tuple[list[Any] | None, bool]:
    """Extract first JSON array from raw text; handles ```json code fences."""
    s = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", s, re.DOTALL | re.IGNORECASE)
    if fence:
        s = fence.group(1).strip()
    start = s.find("[")
    end = s.rfind("]")
    if start == -1 or end == -1 or end < start:
        return None, False
    candidate = s[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None, False
    if not isinstance(parsed, list):
        return None, False
    return parsed, True


def parse_norm_boxes(
    raw_text: str,
    width: int,
    height: int,
    *,
    coord_order: str = "xyxy",
) -> dict[str, Any]:
    """Parse normalized [0, 1000] JSON boxes -> pixel boxes + post-geometry filtered boxes."""
    arr, ok = extract_json_array(raw_text)
    if not ok or arr is None:
        return {
            "parse_ok": False,
            "raw_count": 0,
            "filtered_count": 0,
            "raw_bboxes": [],
            "filtered_bboxes": [],
            "labels": [],
            "envelope_dropped": 0,
            "nested_dropped": 0,
        }

    raw_bboxes: list[list[int]] = []
    labels: list[str] = []
    for item in arr:
        coords: list[Any] | None = None
        label = ""
        if isinstance(item, dict):
            val = item.get("bbox_2d") or item.get("box_2d") or item.get("bbox") or item.get("box")
            if isinstance(val, list) and len(val) == 4:
                coords = val
            label = str(item.get("label", ""))
        elif isinstance(item, list) and len(item) == 4:
            coords = item
        if coords is None:
            continue
        try:
            a, b, c, d = (float(v) for v in coords)
        except (TypeError, ValueError):
            continue
        if coord_order == "yxyx":
            y1n, x1n, y2n, x2n = a, b, c, d
        else:
            x1n, y1n, x2n, y2n = a, b, c, d
        px1 = max(0, min(width, int(round(x1n / 1000.0 * width))))  # noqa: RUF046 (verbatim port)
        py1 = max(0, min(height, int(round(y1n / 1000.0 * height))))  # noqa: RUF046 (verbatim port)
        px2 = max(0, min(width, int(round(x2n / 1000.0 * width))))  # noqa: RUF046 (verbatim port)
        py2 = max(0, min(height, int(round(y2n / 1000.0 * height))))  # noqa: RUF046 (verbatim port)
        if px2 <= px1 or py2 <= py1:
            continue
        raw_bboxes.append([px1, py1, px2, py2])
        labels.append(label)

    env = envelope_indices(raw_bboxes)
    kept_after_env = [b for i, b in enumerate(raw_bboxes) if i not in env]
    nest = nested_indices(kept_after_env, scores=None)
    filtered = [b for i, b in enumerate(kept_after_env) if i not in nest]
    return {
        "parse_ok": True,
        "raw_count": len(raw_bboxes),
        "filtered_count": len(filtered),
        "raw_bboxes": raw_bboxes,
        "filtered_bboxes": filtered,
        "labels": labels,
        "envelope_dropped": len(env),
        "nested_dropped": len(nest),
    }


def fuse_count(shipped: int, box_count: int | None) -> int:
    """C1's `gate_shipped0_lfm3_boxes`: 0 stays 0; otherwise LFM3's filtered box count, or `shipped` if unparsed."""
    b = shipped if box_count is None else int(box_count)
    return 0 if shipped == 0 else b
