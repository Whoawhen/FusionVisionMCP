"""`ocr(tables=true)`'s pieces (`fusion_vision_mcp.tables`), without loading Table Transformer.

The agreement rule replays tables round 44's gate on its own raw outputs (`tables_replay.json`: every page img2table
found a table on, 86, of which 65 kept a table). VisionBench `tables_ship_parity.py` checked the whole pipeline live on
all 258 pages (0 misses).
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from fusion_vision_mcp import tables
from fusion_vision_mcp.constants import (
    HERON_TABLE_THRESHOLD,
    TABLES_AGGRESSIVE_NOTE,
    TABLES_ENGINE_NOTE,
    TABLES_NOTE,
    TABLES_UNAVAILABLE_NOTE,
)

HERE = Path(__file__).parent
GRID = HERE / "table_ruled_grid.png"  # tables round 44's s12_grid_basic: 11 rows x 4 columns, fully ruled


def _table(bbox: list[float], shape: list[int]) -> dict[str, Any]:
    return {"bbox": bbox, "rows": [[[0.0, 0.0, 1.0, 1.0]] * shape[1] for _ in range(shape[0])]}


def test_agreement_replays_round_44() -> None:
    rows = json.loads((HERE / "tables_replay.json").read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 86
    for r in rows:
        i2t = [_table(t["bbox"], t["shape"]) for t in r["i2t"]]
        tatr = [_table(t["bbox"], t["shape"]) for t in r["tatr"]]
        got = tables.agreed(i2t, tatr)
        assert [i2t.index(t) for t in got] == r["agreed"], r["uid"]


def test_agreement_needs_shape_and_overlap() -> None:
    a = _table([0, 0, 100, 100], [3, 4])
    assert tables.agreed([a], [_table([0, 0, 100, 100], [3, 4])]) == [a]
    assert tables.agreed([a], [_table([0, 0, 100, 100], [3, 5])]) == []
    assert tables.agreed([a], [_table([60, 0, 160, 100], [3, 4])]) == []  # IoU 0.25
    assert tables.agreed([a], []) == []


def test_cell_text_reads_spans_by_centre_in_reading_order() -> None:
    spans = [
        {"text": "world", "box": [50, 10, 90, 20]},
        {"text": "hello", "box": [10, 11, 45, 21]},
        {"text": "next", "box": [10, 40, 40, 50]},
        {"text": "outside", "box": [200, 10, 260, 20]},
    ]
    assert tables.cell_text([0, 0, 100, 60], spans) == "hello world next"


def test_table_report_markdown_and_boxes() -> None:
    t = {"bbox": [0, 0, 20, 20], "rows": [[[0, 0, 10, 10], [10, 0, 20, 10]], [[0, 10, 10, 20], [10, 10, 20, 20]]]}
    spans = [{"text": "a|b", "box": [1, 1, 9, 9]}, {"text": "2", "box": [11, 11, 19, 19]}]
    r = tables.table_report(t, spans)
    assert (r["rows"], r["cols"]) == (2, 2)
    assert r["cells"] == [["a|b", ""], ["", "2"]]
    assert r["markdown"] == "| a\\|b |  |\n| --- | --- |\n|  | 2 |"
    assert r["cell_boxes"][1][1] == [10.0, 10.0, 20.0, 20.0]


class _Finder:
    def __init__(self, found: list[dict[str, Any]]) -> None:
        self.found, self.calls = found, 0

    def tables(self, image: Image.Image) -> list[dict[str, Any]]:
        self.calls += 1
        return self.found


class _Engine:
    sharpened_pass = True

    def __init__(self) -> None:
        self.calls = 0

    def readtext(self, image: Image.Image) -> list[dict[str, Any]]:
        self.calls += 1
        return []


def test_read_tables_unavailable_and_other_engine() -> None:
    page = Image.new("RGB", (50, 50), "white")
    assert tables.read_tables(SimpleNamespace(table_finder=None, ocr_engine=_Engine()), page) == {
        "tables": [],
        "tables_note": TABLES_UNAVAILABLE_NOTE,
    }
    easy = SimpleNamespace(readtext=lambda im: [])
    assert tables.read_tables(SimpleNamespace(table_finder=_Finder([]), ocr_engine=easy), page)["tables_note"] == (
        TABLES_ENGINE_NOTE
    )


def test_read_tables_skips_table_transformer_without_an_img2table_table() -> None:
    finder, engine = _Finder([_table([0, 0, 50, 50], [2, 2])]), _Engine()
    out = tables.read_tables(
        SimpleNamespace(table_finder=finder, ocr_engine=engine), Image.new("RGB", (200, 200), "white")
    )
    assert out == {"tables": [], "tables_note": TABLES_NOTE}
    assert (finder.calls, engine.calls) == (0, 0)


def test_img2table_finds_the_ruled_fixture_and_restores_its_patch() -> None:
    pytest.importorskip("img2table")
    import img2table.document.rotation as rot

    before = rot.rotate_img_with_border
    with Image.open(GRID) as im:
        found = tables.img2table_tables(im.convert("RGB"))
    assert rot.rotate_img_with_border is before
    assert [(len(t["rows"]), len(t["rows"][0])) for t in found] == [(11, 4)]


def test_read_tables_keeps_an_agreed_table_and_reads_its_cells() -> None:
    pytest.importorskip("img2table")
    with Image.open(GRID) as im:
        page = im.convert("RGB")
    i2t = tables.img2table_tables(page)
    words = [
        {
            "text": "Category",
            "box": [c + 2 for c in i2t[0]["rows"][0][0][:2]] + [c - 2 for c in i2t[0]["rows"][0][0][2:]],
        }
    ]
    engine = SimpleNamespace(sharpened_pass=True, readtext=lambda im: words)
    app = SimpleNamespace(
        table_finder=_Finder([{"bbox": list(i2t[0]["bbox"]), "rows": i2t[0]["rows"]}]), ocr_engine=engine
    )
    out = tables.read_tables(app, page)
    assert out["tables_note"] == TABLES_NOTE
    [t] = out["tables"]
    assert (t["rows"], t["cols"]) == (11, 4)
    assert t["cells"][0][0] == "Category"
    assert t["markdown"].startswith("| Category |")


class _Layout:
    def __init__(self, boxes: list[list[float]]) -> None:
        self.boxes, self.calls = boxes, 0

    def table_boxes(self, image: Image.Image) -> list[list[float]]:
        self.calls += 1
        return self.boxes


class _Structurer:
    """Structures the first box it is given as a 2 x 2 table and finds nothing in any other."""

    def __init__(self) -> None:
        self.seen: list[list[float]] = []

    def structure(self, image: Image.Image, bbox: list[float]) -> dict[str, Any] | None:
        self.seen.append(bbox)
        if len(self.seen) > 1:
            return None
        x0, y0, x1, y1 = bbox
        xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        return {"bbox": bbox, "rows": [[[x0, y0, xm, ym], [xm, y0, x1, ym]], [[x0, ym, xm, y1], [xm, ym, x1, y1]]]}


def test_aggressive_structures_each_heron_box_and_skips_img2table(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_img2table(image: Image.Image) -> list[dict[str, Any]]:
        raise AssertionError("the aggressive mode must not run img2table")

    monkeypatch.setattr(tables, "img2table_tables", no_img2table)
    words = [{"text": "42", "box": [12, 12, 18, 18]}]
    engine = SimpleNamespace(sharpened_pass=True, readtext=lambda im: words)
    structurer = _Structurer()
    app = SimpleNamespace(
        table_finder=structurer, layout_finder=_Layout([[10, 10, 50, 50], [60, 60, 90, 90]]), ocr_engine=engine
    )
    out = tables.read_tables(app, Image.new("RGB", (100, 100), "white"), "aggressive")
    assert out["tables_note"] == TABLES_AGGRESSIVE_NOTE
    [t] = out["tables"]
    assert (t["rows"], t["cols"]) == (2, 2) and t["cells"][0][0] == "42"
    assert structurer.seen == [[10, 10, 50, 50], [60, 60, 90, 90]]


def test_aggressive_without_heron_or_tables_reads_no_text() -> None:
    page = Image.new("RGB", (50, 50), "white")
    engine = _Engine()
    assert tables.read_tables(
        SimpleNamespace(table_finder=_Structurer(), layout_finder=None, ocr_engine=engine), page, "aggressive"
    ) == {"tables": [], "tables_note": TABLES_UNAVAILABLE_NOTE}
    out = tables.read_tables(
        SimpleNamespace(table_finder=_Structurer(), layout_finder=_Layout([]), ocr_engine=engine), page, "aggressive"
    )
    assert out == {"tables": [], "tables_note": TABLES_AGGRESSIVE_NOTE}
    assert engine.calls == 0


def test_heron_keeps_only_confident_tables_in_its_order() -> None:
    heron = object.__new__(tables.HeronLayout)
    dets = [
        {"label": "table", "score": 0.9, "bbox": [0.0, 0.0, 1.0, 1.0]},
        {"label": "form", "score": 0.95, "bbox": [2.0, 2.0, 3.0, 3.0]},
        {"label": "table", "score": HERON_TABLE_THRESHOLD, "bbox": [4.0, 4.0, 5.0, 5.0]},
        {"label": "table", "score": HERON_TABLE_THRESHOLD - 0.01, "bbox": [6.0, 6.0, 7.0, 7.0]},
    ]
    heron.detect = lambda page: dets  # type: ignore[method-assign]
    assert heron.table_boxes(Image.new("RGB", (10, 10))) == [[0.0, 0.0, 1.0, 1.0], [4.0, 4.0, 5.0, 5.0]]
