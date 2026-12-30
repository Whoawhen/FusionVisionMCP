"""Reading LFM3-VL-2B's box reply, and C1's fusion rule, for `count_objects` (Counting_Improvement_Plan_2 step C1).

`extract_json_array`, the box parsing and `fuse_count` (arm `gate_shipped0_lfm3_boxes`) are ported from VisionBench at
`d2a30f4` (`benchmarks/plan_c0_controls.py`, `benchmarks/plan_c1_gated_fusion.py`). The filter on the parsed boxes is
this project's own since 2026-12-27 (`_same_label_duplicates`; VisionBench `benchmarks/lfm3_same_label_gate.py`): the
port used the envelope and nested-box filters built for Grounding DINO and Florence-2, which turned the 7 lines of a
chart into 1. Pure Python + `geometry`, so torch-free and on the eager import path. The gates measured exactly this
code: change it and the figures in `constants` no longer describe it.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from fusion_vision_mcp.geometry import box_iou

#: Two boxes with the same label and this IoU or more are one object listed twice.
_DUPLICATE_IOU = 0.90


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


def _lone_object(raw_text: str) -> dict[str, Any] | None:
    """The reply when it is one box entry without the outer brackets and nothing else.

    Strict on purpose: replies that reason in prose also hold a lone list of four numbers, and those are not a count.
    """
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _same_label_duplicates(bboxes: list[list[int]], labels: list[str]) -> set[int]:
    """Indices of boxes that repeat an earlier kept box: same label (trimmed, lower-case) and IoU >= `_DUPLICATE_IOU`.

    LFM3 names each line of a chart by its legend and gives them all the same plot-sized box, so the label has to
    match too. Such boxes count the lines without locating them.
    """
    names = [label.strip().lower() for label in labels]
    kept: list[int] = []
    for i, box in enumerate(bboxes):
        if not any(names[i] == names[k] and box_iou(box, bboxes[k]) >= _DUPLICATE_IOU for k in kept):
            kept.append(i)
    return set(range(len(bboxes))) - set(kept)


def _says_none(item: Any) -> bool:
    """Whether a reply entry is the all-zero box LFM3 gives for "there is none"."""
    if isinstance(item, dict):
        item = item.get("bbox_2d") or item.get("box_2d") or item.get("bbox") or item.get("box")
    return bool(item == [0, 0, 0, 0])


def parse_norm_boxes(
    raw_text: str,
    width: int,
    height: int,
    *,
    coord_order: str = "xyxy",
) -> dict[str, Any]:
    """Parse normalized [0, 1000] JSON boxes -> pixel boxes, and those left without same-label duplicates.

    A list whose entries are all unusable (two coordinates, no width) is not a count of 0: `parse_ok` is False, as for a
    reply without a list. An empty list or an all-zero box is LFM3 saying there is none, and stays 0.
    """
    unreadable = {
        "parse_ok": False,
        "raw_count": 0,
        "filtered_count": 0,
        "raw_bboxes": [],
        "filtered_bboxes": [],
        "labels": [],
        "duplicates_dropped": 0,
    }
    arr, ok = extract_json_array(raw_text)
    if not ok or arr is None:
        return unreadable
    if (alone := _lone_object(raw_text)) is not None:
        arr = [alone]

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
        if not all(map(math.isfinite, (a, b, c, d))):  # `json` reads NaN and Infinity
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

    if not raw_bboxes and arr and arr != [0, 0, 0, 0] and not any(_says_none(item) for item in arr):
        return unreadable

    duplicates = _same_label_duplicates(raw_bboxes, labels)
    filtered = [b for i, b in enumerate(raw_bboxes) if i not in duplicates]
    return {
        "parse_ok": True,
        "raw_count": len(raw_bboxes),
        "filtered_count": len(filtered),
        "raw_bboxes": raw_bboxes,
        "filtered_bboxes": filtered,
        "labels": labels,
        "duplicates_dropped": len(duplicates),
    }


def fuse_count(shipped: int, box_count: int | None) -> int:
    """C1's `gate_shipped0_lfm3_boxes`: 0 stays 0; otherwise LFM3's filtered box count, or `shipped` if unparsed."""
    b = shipped if box_count is None else int(box_count)
    return 0 if shipped == 0 else b
