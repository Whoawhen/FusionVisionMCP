"""The `ocr` tool's ASCII-artifact map (VisionBench `ocr_ascii_map_gate.py`, 2026-12-23).

No model is loaded: the engine and answerer are fakes. VisionBench `ocr_ascii_map_ship_parity.py` checks the shipped map
against the gate's on every code point and the shipped output against the gate's recorded pages.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from PIL import Image

from fusion_vision_mcp import analysis, tables
from fusion_vision_mcp.constants import OCR_ASCII_MAP

PAGE = Image.new("RGB", (64, 64), "white")


class _Engine:
    def __init__(self, texts: list[str], sharpened_pass: bool = True) -> None:
        self.texts, self.sharpened_pass, self.calls = texts, sharpened_pass, 0

    def readtext(self, image: object) -> list[dict[str, Any]]:
        self.calls += 1
        return [{"text": t, "confidence": 0.9, "box": [0, 10 * i, 50, 10 * i + 8]} for i, t in enumerate(self.texts)]


class _Answerer:
    def __init__(self, reply: str) -> None:
        self.reply, self.calls = reply, 0

    def answer(self, images: list, prompts: list[str], *, max_new_tokens: int = 128) -> list[str]:
        self.calls += 1
        return [self.reply] * len(images)


def test_map_changes_only_its_code_points() -> None:
    assert len(OCR_ASCII_MAP) == 104
    assert analysis.ascii_map_text("24℃ 70℉ ＡＢＣ（１）：　ﬁle ﬂow ﬃ ﬆ") == "24°C 70°F ABC(1): file flow ffi st"
    kept = "CO₂ $40¹ m² ½ ™ 1ª nº … ① 漢字 ， déjà"
    assert analysis.ascii_map_text(kept) == kept.replace("，", ",")


def test_ocr_pages_maps_both_readings_and_the_lfm_reply() -> None:
    engine = _Engine(["24℃", "ＥＸＩＴ ﬁre"])
    app: Any = SimpleNamespace(ocr_engine=engine, answerer=_Answerer("24°C\nＯＰＥＮ"))
    page = analysis.ocr_pages(app, [PAGE], ascii_map=True)[0]
    # The LFM line "24°C" is now a repeat of the mapped first reading; "ＯＰＥＮ" maps to a new line, "OPEN".
    assert page["text"] == "24°C\nEXIT fire\nOPEN"
    assert [r["source"] for r in page["text_regions"]] == ["ocr", "ocr", "lfm"]


def test_ocr_pages_default_is_unmapped() -> None:
    app: Any = SimpleNamespace(ocr_engine=_Engine(["24℃"]), answerer=None)
    assert analysis.ocr_pages(app, [PAGE])[0]["text"] == "24℃"
    assert analysis.ocr_pages(app, [PAGE], sharpened=False, lfm_read=False)[0]["text"] == "24℃"


def test_text_free_page_stays_empty_and_lfm_is_not_asked() -> None:
    lfm = _Answerer("24°C")
    app: Any = SimpleNamespace(ocr_engine=_Engine([]), answerer=lfm)
    page = analysis.ocr_pages(app, [PAGE], ascii_map=True)[0]
    assert page["text"] == "" and page["text_regions"] == []
    assert lfm.calls == 0


def test_engine_without_sharpened_pass_is_not_mapped() -> None:
    """EasyOCR and the M-N6 multilingual PP-OCRv6 engine set `sharpened_pass` False: the gate measured English only."""
    app: Any = SimpleNamespace(ocr_engine=_Engine(["２４℃"], sharpened_pass=False), answerer=None)
    assert analysis.ocr_pages(app, [PAGE], ascii_map=True)[0]["text"] == "２４℃"


def test_mapped_app_passes_other_attributes_through() -> None:
    app: Any = SimpleNamespace(ocr_engine=_Engine(["x"]), answerer=None, florence2="f2")
    mapped = analysis._AsciiMappedApp(app)
    assert mapped.florence2 == "f2" and mapped.answerer is None and mapped.ocr_engine.sharpened_pass is True


def test_table_cell_spans_are_mapped_only_when_asked() -> None:
    app: Any = SimpleNamespace(ocr_engine=_Engine(["24℃"]))
    assert tables._page_spans(app, PAGE, ascii_map=True)[0]["text"] == "24°C"
    assert tables._page_spans(app, PAGE, ascii_map=False)[0]["text"] == "24℃"
