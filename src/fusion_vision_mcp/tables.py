"""`ocr(tables=true)`: tables returned only where img2table and Table Transformer agree (arm C, tables round 44).

Ported from VisionBench at `c000d65`, each piece verbatim from the script the gate ran:

- img2table 2.0.0 (`wave_b_img2table_runner.py`, argument `rot`): `detect_rotation=True`, ruled tables only, no OCR,
  with the affine matrix img2table rotates by recorded so cell boxes map back onto the page as given
  (`wave_b_img2table_waiver._back`).
- Table Transformer (`tatr_stage0.py`): detection and structure checkpoints at fixed revisions, longest side 800 and
  1000, ImageNet normalisation, score floor 0.5, rows and columns deduplicated at > 50% 1-D overlap, cells = row y-range
  x column x-range.
- The agreement (`tables_round44_gate._arms`, arm C): an img2table table is kept when some Table Transformer table has
  the same rows x columns and a box IoU >= 0.5. Nothing else is returned.
- Cell text (`wave_b_img2table_screen._cell_text`): the spans of one whole-page `ocr_engine.readtext` call whose centre
  lies in the cell, in reading order.

Round 44 (`tables_round44_gate.py` rules `685eca1`, result `c499487`, 2026-12-17): returned tables right (shape and
90% of cells read exactly) 89.8% on 96 rendered screens and PDFs, 5 of 6 on 50 real Commons tables, and no table on
any of 110 no-table pages (the user's review of 13 disputed labels, `35e6099`). But it found only 12% of the real
tables and no partly ruled one: an empty list is not "no table here". With `OCR_ASCII_MAP` on the cell spans (the
`ocr` tool's, 2026-12-23), fresh tables round 49: 59 of 59 rendered right (52 before). Changing any step means a
fresh round.

`tables="aggressive"` (shipped 2026-12-18 on the user's decision, tables round 45's arm H1, rules `a6aef58`): IBM's
Heron layout model at a pinned revision, detections from 0.25 (`post_process_object_detection`), every `table` scoring
>= 0.65 structured by the same Table Transformer structure step, in Heron's order (VisionBench `tables_heron.py`
`Heron.detect` and `arm_h1`, verbatim). Round 45: found 63.0% of real tables, 48.3% of those returned right (51.7%
with the line classifier off); rendered
85.4% right (91 of 93, 97.8%, on fresh round 49 with `OCR_ASCII_MAP`); a table on 1 of 108 no-table pages. It failed the round's 80% bar and ships as a separate, labelled mode.

Torch-free at import: torch, transformers, cv2 and img2table are imported inside the functions that use them.
"""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL.Image import Image

from .constants import (
    HERON_FLOOR,
    HERON_MODEL,
    HERON_REVISION,
    HERON_TABLE_THRESHOLD,
    OCR_ASCII_MAP,
    TABLE_AGREE_IOU,
    TABLES_AGGRESSIVE_NOTE,
    TABLES_ENGINE_NOTE,
    TABLES_NOTE,
    TABLES_UNAVAILABLE_NOTE,
    TATR_DET_MODEL,
    TATR_DET_REVISION,
    TATR_DET_SIZE,
    TATR_MEAN,
    TATR_PAD,
    TATR_STD,
    TATR_STR_MODEL,
    TATR_STR_REVISION,
    TATR_STR_SIZE,
    TATR_THRESHOLD,
)
from .memory import MODEL_UNAVAILABLE

# img2table's rotation helper is patched for the duration of one extraction, so the matrix it rotated by can be read
# back; the lock keeps two extractions from sharing the patch or the matrix list.
_I2T_LOCK = threading.Lock()


def img2table_tables(image: Image) -> list[dict[str, Any]]:
    """img2table's ruled tables on `image` as `{bbox, rows: [[cell box]]}`, in the page's own pixels."""
    import cv2
    import img2table.document.rotation as rot
    from img2table.document import Image as I2TImage

    mats: list[list[list[float]]] = []
    orig = rot.rotate_img_with_border

    def recording_rotate(img: Any, angle: Any, background_color: Any = (255, 255, 255)) -> Any:
        height, width = img.shape[:2]
        image_center = (width // 2, height // 2)
        m = cv2.getRotationMatrix2D(image_center, angle, 1.0)
        bound_w = int(height * abs(m[0, 1]) + width * abs(m[0, 0]))
        bound_h = int(height * abs(m[0, 0]) + width * abs(m[0, 1]))
        m[0, 2] += bound_w / 2 - image_center[0]
        m[1, 2] += bound_h / 2 - image_center[1]
        mats.append(m.tolist())
        return orig(img=img, angle=angle, background_color=background_color)

    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    with _I2T_LOCK:
        rot.rotate_img_with_border = recording_rotate
        try:
            found = I2TImage(buf.getvalue(), detect_rotation=True).extract_tables(
                ocr=None, implicit_rows=False, implicit_columns=False, borderless_tables=False
            )
        finally:
            rot.rotate_img_with_border = orig
    tables = [
        {
            "bbox": [tb.bbox.x1, tb.bbox.y1, tb.bbox.x2, tb.bbox.y2],
            "rows": [[[c.bbox.x1, c.bbox.y1, c.bbox.x2, c.bbox.y2] for c in row] for row in tb.content.values()],
        }
        for tb in found
    ]
    if mats:
        minv = np.linalg.inv(np.vstack([np.array(mats[-1]), [0.0, 0.0, 1.0]]))[:2]
        for t in tables:
            t["bbox"] = _back(t["bbox"], minv)
            t["rows"] = [[_back(b, minv) for b in row] for row in t["rows"]]
    return tables


def _back(box: list[float], minv: np.ndarray) -> list[float]:
    """A box on img2table's rotated page, as the axis-aligned box of its corners on the page as given."""
    pts = [
        minv @ np.array([x, y, 1.0])
        for x, y in ((box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3]))
    ]
    xs, ys = [float(p[0]) for p in pts], [float(p[1]) for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


class TableTransformer:
    """Microsoft's Table Transformer: table detection, then row/column structure of each table found."""

    def __init__(self) -> None:
        self._det = _load(TATR_DET_MODEL, TATR_DET_REVISION)
        self._str = _load(TATR_STR_MODEL, TATR_STR_REVISION)

    def tables(self, image: Image) -> list[dict[str, Any]]:
        """Each table found on the page, with its structure."""
        page = image.convert("RGB")
        out = []
        for lab, sc, b in _predict(self._det, page, TATR_DET_SIZE):
            if lab in ("table", "table rotated") and sc >= TATR_THRESHOLD:
                tb = _structure(self._str, page, b)
                if tb:
                    out.append(tb)
        return out

    def structure(self, image: Image, bbox: list[float]) -> dict[str, Any] | None:
        """Rows x columns of the table at `bbox`, by the structure model alone (the aggressive mode's second step)."""
        return _structure(self._str, image.convert("RGB"), bbox)


class HeronLayout:
    """IBM's Heron layout model (RT-DETRv2, 17 layout classes): the aggressive mode's table finder."""

    def __init__(self) -> None:
        from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection

        self.proc = AutoImageProcessor.from_pretrained(HERON_MODEL, revision=HERON_REVISION)
        self.model = RTDetrV2ForObjectDetection.from_pretrained(HERON_MODEL, revision=HERON_REVISION).eval()

    def detect(self, page: Image) -> list[dict[str, Any]]:
        """Every layout detection >= `HERON_FLOOR` as {label, score, bbox}, in page pixels."""
        import torch

        inputs = self.proc(images=page, return_tensors="pt")
        with torch.inference_mode():
            outputs = self.model(**inputs)
        res = self.proc.post_process_object_detection(
            outputs, target_sizes=torch.tensor([page.size[::-1]]), threshold=HERON_FLOOR
        )[0]
        return [
            {"label": self.model.config.id2label[int(lbl)], "score": float(sc), "bbox": [float(v) for v in box]}
            for sc, lbl, box in zip(res["scores"], res["labels"], res["boxes"], strict=True)
        ]

    def table_boxes(self, image: Image) -> list[list[float]]:
        """Boxes of the `table` detections scoring >= `HERON_TABLE_THRESHOLD`, in Heron's order."""
        page = image.convert("RGB")
        return [d["bbox"] for d in self.detect(page) if d["label"] == "table" and d["score"] >= HERON_TABLE_THRESHOLD]


def _load(repo: str, rev: str) -> Any:
    """Load a checkpoint; transformers 5 rejects the 4.x configs' nulls, which 4.x read as False."""
    from huggingface_hub import hf_hub_download
    from transformers import TableTransformerConfig, TableTransformerForObjectDetection

    d = json.loads(Path(hf_hub_download(repo, "config.json", revision=rev)).read_text(encoding="utf-8"))
    for k in ("dilation", "use_pretrained_backbone"):
        if d.get(k) is None:
            d[k] = False
    cfg = TableTransformerConfig(**d)
    return TableTransformerForObjectDetection.from_pretrained(repo, revision=rev, config=cfg).eval()


def _pixels(im: Image, longest: int) -> tuple[Any, float]:
    import torch

    s = longest / max(im.size)
    r = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))))
    a = (np.asarray(r, dtype=np.float32) / 255.0 - np.array(TATR_MEAN)) / np.array(TATR_STD)
    return torch.from_numpy(a.transpose(2, 0, 1).astype(np.float32))[None], s


def _predict(model: Any, im: Image, longest: int) -> list[tuple[str, float, list[float]]]:
    import torch

    px, s = _pixels(im, longest)
    with torch.inference_mode():
        out = model(pixel_values=px, pixel_mask=torch.ones(px.shape[0], px.shape[2], px.shape[3], dtype=torch.long))
    prob = out.logits.softmax(-1)[0, :, :-1]
    score, lab = prob.max(-1)
    h, w = px.shape[2], px.shape[3]
    res = []
    for sc, lb, (cx, cy, bw, bh) in zip(score.tolist(), lab.tolist(), out.pred_boxes[0].tolist(), strict=True):
        box = [(cx - bw / 2) * w / s, (cy - bh / 2) * h / s, (cx + bw / 2) * w / s, (cy + bh / 2) * h / s]
        res.append((model.config.id2label[lb], sc, box))
    return res


def _dedupe(boxes: list[list[float]], lo: int) -> list[list[float]]:
    hi = lo + 2
    kept: list[list[float]] = []
    for b in sorted(boxes, key=lambda b: (b[lo] + b[hi]) / 2):
        ok = True
        for k in kept:
            ov = min(b[hi], k[hi]) - max(b[lo], k[lo])
            if ov > 0.5 * min(b[hi] - b[lo], k[hi] - k[lo]):
                ok = False
                break
        if ok:
            kept.append(b)
    return kept


def _structure(model: Any, page: Image, tb: list[float]) -> dict[str, Any] | None:
    x0, y0 = max(0, tb[0] - TATR_PAD), max(0, tb[1] - TATR_PAD)
    x1, y1 = min(page.width, tb[2] + TATR_PAD), min(page.height, tb[3] + TATR_PAD)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = page.crop((round(x0), round(y0), round(x1), round(y1)))
    preds = _predict(model, crop, TATR_STR_SIZE)
    rows = _dedupe([b for lab, sc, b in preds if lab == "table row" and sc >= TATR_THRESHOLD], 1)
    cols = _dedupe([b for lab, sc, b in preds if lab == "table column" and sc >= TATR_THRESHOLD], 0)
    if not rows or not cols:
        return None
    grid = [[[c[0] + x0, r[1] + y0, c[2] + x0, r[3] + y0] for c in cols] for r in rows]
    bbox = [grid[0][0][0], grid[0][0][1], grid[-1][-1][2], grid[-1][-1][3]]
    return {"bbox": bbox, "rows": grid}


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _shape(t: dict[str, Any]) -> tuple[int, int]:
    return len(t["rows"]), len(t["rows"][0])


def agreed(i2t: list[dict[str, Any]], tatr: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """img2table's tables that some Table Transformer table matches: same rows x columns and box IoU >= 0.5."""
    return [
        a for a in i2t if any(_shape(a) == _shape(b) and iou(a["bbox"], b["bbox"]) >= TABLE_AGREE_IOU for b in tatr)
    ]


def cell_text(box: list[float], spans: list[dict[str, Any]]) -> str:
    """The spans whose centre lies in `box`, joined in reading order (12 px line bands, then left to right)."""
    inside = []
    for s in spans:
        b = s["box"]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
            inside.append(s)
    inside.sort(key=lambda s: (round(((s["box"][1] + s["box"][3]) / 2) / 12), s["box"][0]))
    return " ".join(s["text"] for s in inside)


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def table_report(table: dict[str, Any], spans: list[dict[str, Any]]) -> dict[str, Any]:
    """One returned table: its box, shape, cell text grid, cell boxes and a Markdown rendering (first row as header)."""
    cells = [[cell_text(b, spans) for b in row] for row in table["rows"]]
    rows, cols = _shape(table)
    lines = ["| " + " | ".join(_md_cell(t) for t in cells[0]) + " |", "|" + " --- |" * cols]
    lines += ["| " + " | ".join(_md_cell(t) for t in row) + " |" for row in cells[1:]]
    r = lambda v: round(float(v), 1)
    return {
        "bbox": [r(v) for v in table["bbox"]],
        "rows": rows,
        "cols": cols,
        "cells": cells,
        "cell_boxes": [[[r(v) for v in b] for b in row] for row in table["rows"]],
        "markdown": "\n".join(lines),
    }


def aggressive_tables(app: Any, image: Image) -> list[dict[str, Any]]:
    """Heron's tables (>= 0.65), each structured by Table Transformer; a box it finds no rows or columns in is dropped."""
    out = []
    for box in app.layout_finder.table_boxes(image):
        tb = app.table_finder.structure(image, box)
        if tb:
            out.append(tb)
    return out


def _page_spans(app: Any, image: Image, ascii_map: bool) -> list[dict[str, Any]]:
    spans = app.ocr_engine.readtext(image.convert("RGB"))
    return [{**sp, "text": sp["text"].translate(OCR_ASCII_MAP)} for sp in spans] if ascii_map else spans


def read_tables(app: Any, image: Image, mode: str = "agree", ascii_map: bool = False) -> dict[str, Any]:
    """`ocr(tables=...)`'s per-page block: `tables` (each `table_report`) and `tables_note`.

    `mode` "agree" (`tables=true`) is arm C below; "aggressive" is `aggressive_tables`.

    img2table runs first, and Table Transformer only when it found a table (arm C keeps nothing else), so a page
    without a ruled table never loads the model. The cell text comes from one whole-page `ocr_engine.readtext`, the
    call the gate scored, made only when a table is returned. `ascii_map=True` (the `ocr` tool) passes those spans
    through `OCR_ASCII_MAP` first (VisionBench `ocr_ascii_map_gate.py`).
    """
    aggressive = mode == "aggressive"
    if app.table_finder is None or (aggressive and getattr(app, "layout_finder", None) is None):
        return {"tables": [], "tables_note": TABLES_UNAVAILABLE_NOTE}
    if not getattr(app.ocr_engine, "sharpened_pass", False):
        return {"tables": [], "tables_note": TABLES_ENGINE_NOTE}
    if aggressive:
        try:
            kept = aggressive_tables(app, image)
        except MODEL_UNAVAILABLE:
            return {"tables": [], "tables_note": TABLES_UNAVAILABLE_NOTE}
        spans = _page_spans(app, image, ascii_map) if kept else []
        return {"tables": [table_report(t, spans) for t in kept], "tables_note": TABLES_AGGRESSIVE_NOTE}
    try:
        i2t = img2table_tables(image)
        kept = agreed(i2t, app.table_finder.tables(image)) if i2t else []
    except MODEL_UNAVAILABLE:
        return {"tables": [], "tables_note": TABLES_UNAVAILABLE_NOTE}
    spans = _page_spans(app, image, ascii_map) if kept else []
    return {"tables": [table_report(t, spans) for t in kept], "tables_note": TABLES_NOTE}
