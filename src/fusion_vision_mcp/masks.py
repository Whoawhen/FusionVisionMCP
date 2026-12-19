"""Mask export: COCO run-length encoding of the masks the tools already compute (Track N 1a).

`detect_objects(masks=true)` returns a SAM2 mask for each box (prompted with the box), and `spatial_relations(masks=true)`
the SAM2 mask each measurement was made from. VisionBench `masks_export_gate.py` (2026-12-19, 281 COCO photos): against
COCO's outlines the top box's mask scored 0.81 IoU on `detect_objects` and 0.80 on `spatial_relations`, where the box
filled in scored 0.61 / 0.60; 98% / 99.6% of masks lie at least 90% inside their box. SAM 3's own masks scored 0.82 but
spilled outside their candidate boxes (84% inside), so SAM2 ships for both on the user's decision. Both are encoded as COCO compressed RLE (`{"size": [height, width],
"counts": "..."}`), the format `pycocotools.mask.decode` reads: column-major run lengths starting with the zeros run,
written with pycocotools' `rleToString` scheme. The encoder is VisionBench `masks_export_gate.py`'s verbatim, which
matched pycocotools byte for byte on 300 random masks and round-tripped every mask the gate returned.

Pure numpy, on the eager import path: no torch.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

#: Named in every result that carries masks, so a caller knows how to decode them.
MASK_FORMAT: Final = "coco_rle"


def _counts_to_string(counts: list[int]) -> str:
    out = []
    for i, x in enumerate(counts):
        x = int(x)
        if i > 2:
            x -= int(counts[i - 2])
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            out.append(chr(c + 48))
    return "".join(out)


def _string_to_counts(s: str) -> list[int]:
    counts: list[int] = []
    p = 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def rle_encode(mask: NDArray[Any]) -> dict[str, Any]:
    """A boolean (height, width) mask as COCO compressed RLE."""
    h, w = mask.shape
    flat = np.asarray(mask, dtype=np.uint8).flatten(order="F")
    if flat.size == 0:
        return {"size": [h, w], "counts": ""}
    change = np.flatnonzero(np.diff(flat)) + 1
    runs = np.diff(np.concatenate([[0], change, [flat.size]])).tolist()
    if flat[0] == 1:
        runs = [0, *runs]
    return {"size": [h, w], "counts": _counts_to_string(runs)}


def rle_decode(rle: dict[str, Any]) -> NDArray[np.bool_]:
    """The boolean (height, width) mask a COCO compressed RLE describes."""
    h, w = rle["size"]
    flat = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for n in _string_to_counts(rle["counts"]):
        flat[pos : pos + n] = val
        pos += n
        val ^= 1
    return flat.reshape((w, h)).T.astype(bool)
