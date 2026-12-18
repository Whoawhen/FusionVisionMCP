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
from fusion_vision_mcp.constants import TABLES_ENGINE_NOTE, TABLES_NOTE, TABLES_UNAVAILABLE_NOTE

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
