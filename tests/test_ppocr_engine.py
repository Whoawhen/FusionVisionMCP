"""PP-OCRv6 span conversion, engine routing and the sharpened second reading."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from fusion_vision_mcp import app_lifespan
from fusion_vision_mcp.constants import OCR_MIN_CONFIDENCE
from fusion_vision_mcp.ppocr_engine import spans

QUAD = [[10.0, 20.0], [110.0, 22.0], [109.0, 40.0], [9.0, 38.0]]


def test_quad_becomes_an_axis_aligned_box() -> None:
    assert spans([QUAD], ["Hello"], [0.98], OCR_MIN_CONFIDENCE) == [
        {"text": "Hello", "confidence": 0.98, "box": [9, 20, 110, 40]}
    ]


def test_no_text_is_an_empty_list() -> None:
    assert spans(None, None, None, OCR_MIN_CONFIDENCE) == []


@pytest.mark.parametrize(
    ("text", "score"),
    [("S", 0.521), ("0", 0.565), ("chee   o  ee s    s ns s eg ge.", 0.70)],
)
def test_measured_garbage_is_below_the_floor(text: str, score: float) -> None:
    """The spans PP-OCRv6 invented on text-free fixtures, and its one garbled line."""
    assert spans([QUAD], [text], [score], OCR_MIN_CONFIDENCE) == []


def test_real_text_survives_the_floor() -> None:
    kept = spans([QUAD, QUAD], ["Invoice #4471", "S"], [0.99, 0.52], OCR_MIN_CONFIDENCE)
    assert [s["text"] for s in kept] == ["Invoice #4471"]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("languages", "on_easyocr", "english_pipeline"),
    [
        (("en",), False, True),
        (("en", "en"), False, True),
        (("en", "de"), False, False),
        (("ja",), False, False),
        (("ch_sim", "en"), False, False),
        (("en", "ko"), True, None),
        (("ru",), True, None),
    ],
)
async def test_ocr_reads_with_ppocr_in_every_language_it_covers(
    languages: tuple[str, ...], on_easyocr: bool, english_pipeline: bool | None
) -> None:
    """NEXT_GEN M-N6: PP-OCRv6's multilingual recognizer reads the languages it covers (83.7% vs EasyOCR's 61.2%);
    a set with any other language keeps EasyOCR. Off English the English-only second passes stay off."""
    async with app_lifespan(
        None,  # type: ignore[arg-type]
        model_id="unused",
        moondream_model_id="unused",
        moondream_revision="unused",
        ocr_languages=languages,
    ) as app:
        assert (app.ocr_engine is app.ocr_specialist) is on_easyocr
        if english_pipeline is not None:
            assert app.ocr_engine.sharpened_pass is english_pipeline  # type: ignore[attr-defined]
        # The medium models read for `ocr` in English only.
        assert (app.ocr_large_engine is not None) is bool(english_pipeline)
        if app.ocr_large_engine is not None:
            assert app.ocr_large_engine.large and not app.ocr_engine.large  # type: ignore[attr-defined]


def test_ppocr_languages_match_both_libraries() -> None:
    """`PPOCR_V6_LANGUAGES` is EasyOCR's codes whose rapidocr name is in `PP_OCRV6_LANGS`."""
    model_resolver = pytest.importorskip("rapidocr.utils.model_resolver")
    easyocr_config = pytest.importorskip("easyocr.config")
    from fusion_vision_mcp.constants import PPOCR_V6_LANGUAGES

    spelled = {"ch_sim": "ch", "ch_tra": "chinese_cht", "ja": "japan"}
    expected = {
        code
        for code in easyocr_config.all_lang_list
        if spelled.get(code, model_resolver.COMMON_LANG_ALIASES.get(code, code)) in model_resolver.PP_OCRV6_LANGS
    }
    assert expected == PPOCR_V6_LANGUAGES


def test_detector_uses_the_photo_tuned_box_threshold() -> None:
    # 0.5 (RapidOCR's default) read 55.0% of TextVQA answers; 0.4 read 58.5% with the
    # rendered-page and text-free controls unchanged.
    from fusion_vision_mcp.ppocr_engine import engine_params

    params = engine_params("en", "v6", "size")
    assert params["Det.box_thresh"] == 0.4
    assert params["Rec.lang_type"] == "en" and params["Rec.ocr_version"] == "v6"


def test_both_models_are_the_size_asked_for() -> None:
    from fusion_vision_mcp.ppocr_engine import engine_params

    params = engine_params("en", "v6", "size")
    assert params["Det.model_type"] == params["Rec.model_type"] == "size"


def _line(text: str) -> dict[str, Any]:
    return {"text": text, "confidence": 0.9, "box": [0, 0, 9, 9]}


@pytest.mark.parametrize(
    ("read", "kept"),
    [
        (["A"], []),
        (["7", "-", "x."], []),
        (["\u56de"], []),  # one lone CJK character
        (["Exit", "\u56de", "A"], ["Exit", "A"]),
        (["\u51fa\u53e3", "\u4e94"], ["\u51fa\u53e3", "\u4e94"]),  # a page that is in Chinese keeps all of it
        (["\u0412\u0445\u043e\u0434"], ["\u0412\u0445\u043e\u0434"]),
        (["42"], ["42"]),
    ],
)
def test_stray_characters_are_dropped_and_real_text_is_not(read: list[str], kept: list[str]) -> None:
    from fusion_vision_mcp.analysis import _drop_stray

    assert [r["text"] for r in _drop_stray([_line(t) for t in read])] == kept


class _Reader:
    sharpened_pass = True

    def __init__(self, *texts: str, error: Exception | None = None) -> None:
        self.texts, self.error, self.calls = texts, error, 0

    def readtext(self, image: object) -> list[dict[str, Any]]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return [_line(t) for t in self.texts]


@pytest.mark.parametrize(
    ("small", "large", "text"),
    [
        (["Exit"], ["EXIT ONLY"], "Exit"),  # the small models found text: the large ones never run
        (["\u51fa\u53e3"], ["x1"], "\u51fa\u53e3"),
        ([], ["Exit"], "Exit"),
        (["A"], ["Exit"], "Exit"),  # a stray character is not text
        (["A"], ["7"], ""),
    ],
)
def test_the_large_engine_reads_only_a_page_without_text(small: list[str], large: list[str], text: str) -> None:
    from fusion_vision_mcp.analysis import ocr_pages

    first, second = _Reader(*small), _Reader(*large)
    app: Any = SimpleNamespace(ocr_engine=first, ocr_large_engine=second, answerer=None)
    assert ocr_pages(app, [Image.new("RGB", (64, 64))], ascii_map=True)[0]["text"] == text
    assert (second.calls == 0) is (text != "" and text == "\n".join(small))


def test_caption_and_vqa_never_use_the_large_engine() -> None:
    """Their figures were measured with the small models alone."""
    from fusion_vision_mcp.analysis import ocr_pages

    app: Any = SimpleNamespace(ocr_engine=_Reader(), ocr_large_engine=_Reader("Exit"), answerer=None)
    assert ocr_pages(app, [Image.new("RGB", (64, 64))], sharpened=False, lfm_read=False)[0]["text"] == ""


def test_a_large_engine_that_cannot_load_leaves_the_small_reading() -> None:
    from fusion_vision_mcp.analysis import ocr_pages

    app: Any = SimpleNamespace(
        ocr_engine=_Reader("A"), ocr_large_engine=_Reader(error=OSError("no network")), answerer=None
    )
    assert ocr_pages(app, [Image.new("RGB", (64, 64))], ascii_map=True)[0]["text"] == "A"


def test_line_classifier_is_off() -> None:
    # The 180-degree line classifier flipped upright lines ("1996" -> "9661"); turning it off
    # gained 40 table cells for 1 lost on fresh sets (VisionBench ocr_cls_confirm.py, 2026-12-18).
    from fusion_vision_mcp.ppocr_engine import engine_params

    assert engine_params("en", "v6", "size")["Global.use_cls"] is False


def test_sliver_crop_reads_as_no_text() -> None:
    """A 2048x11 zone rounds to a 0-high detector input; RapidOCR raised instead of reading nothing."""
    from PIL import Image

    from fusion_vision_mcp.ppocr_engine import PPOCREngine

    assert PPOCREngine().readtext(Image.new("RGB", (2048, 11), "white")) == []


class _RecordingDetector:
    """RapidOCR's detector, reduced to the limit it would enlarge an image to."""

    def __init__(self) -> None:
        self.limit_side_len = 736
        self.limits: list[int] = []

    def __call__(self, img: Any) -> None:
        self.limits.append(self.limit_side_len)


@pytest.mark.parametrize(
    ("page_size", "strip", "limit"),
    [
        ((1280, 1600), (1280, 370), 370),  # the page is not enlarged, so neither is the strip
        ((1280, 1600), (1280, 100), 256),  # the floor
        ((400, 1000), (400, 200), 368),  # the page would be enlarged 1.84x
        ((400, 1000), (400, 900), 736),  # never past RapidOCR's own limit
        ((1000, 4000), (1000, 400), 588),  # RapidOCR first shrinks the page to 2000 px: 500 -> 736 is 1.472x
    ],
)
def test_a_strip_is_enlarged_no_more_than_its_page(
    page_size: tuple[int, int], strip: tuple[int, int], limit: int
) -> None:
    from fusion_vision_mcp.ppocr_engine import _at_page_scale

    detector = _RecordingDetector()
    engine = SimpleNamespace(max_side_len=2000, text_det=detector)
    scaled = _at_page_scale(engine, page_size)
    scaled.text_det(np.zeros((strip[1], strip[0], 3), np.uint8))
    assert detector.limits == [limit]
    # Other reads, including one running at the same time, keep the shipped limit.
    assert engine.text_det is detector and detector.limit_side_len == 736


def test_a_strip_too_thin_for_text_is_not_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 1207x3 strip was enlarged to 36 megapixels and took 5 GB (VisionBench ocr_sliver_skip_3px.py)."""
    from fusion_vision_mcp.ppocr_engine import PPOCREngine

    engine = PPOCREngine()
    reads: list[tuple[int, ...]] = []

    def fake(img: Any) -> Any:
        reads.append(img.shape[:2])
        return SimpleNamespace(boxes=None, txts=None, scores=None)

    monkeypatch.setattr(engine, "_load", lambda: fake)
    monkeypatch.setattr("fusion_vision_mcp.ppocr_engine._at_page_scale", lambda loaded, page_size: loaded)
    page = (1207, 720)
    assert engine.readtext(Image.new("RGB", (1207, 3)), page_size=page) == []
    assert engine.readtext(Image.new("RGB", (3, 720)), page_size=page) == []
    assert reads == []
    engine.readtext(Image.new("RGB", (1207, 4)), page_size=page)
    engine.readtext(Image.new("RGB", (1207, 3)))  # an image read on its own is not a strip
    assert reads == [(4, 1207), (3, 1207)]


def test_only_strips_of_a_split_page_are_read_at_page_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    from fusion_vision_mcp import analysis

    asked: list[Any] = []

    class _Engine:
        def readtext(self, image: Image.Image, page_size: tuple[int, int] | None = None) -> list[dict[str, Any]]:
            asked.append(page_size)
            return [{"text": "\u2103", "confidence": 0.9, "box": [1, 2, 3, 4]}]

    page = Image.new("RGB", (100, 80))
    app: Any = SimpleNamespace(ocr_engine=analysis._AsciiMappedEngine(_Engine()))
    analysis._read_page(app, page)
    assert asked == [None]
    halves = [(page.crop((0, 0, 100, 40)), 0, 0), (page.crop((0, 40, 100, 80)), 0, 40)]
    monkeypatch.setattr(analysis.layout, "reading_blocks", lambda image: halves)
    regions = analysis._read_page(app, page)
    assert asked == [None, (100, 80), (100, 80)]
    assert [r["box"] for r in regions] == [[1, 2, 3, 4], [1, 42, 3, 44]] and regions[0]["text"] == "\u00b0C"


class _BoxDetector(_RecordingDetector):
    """Finds one box covering all it is shown."""

    def __init__(self) -> None:
        super().__init__()
        self.shapes: list[tuple[int, int]] = []

    def __call__(self, img: Any) -> Any:
        super().__call__(img)
        self.shapes.append(img.shape[:2])
        h, w = img.shape[:2]
        return SimpleNamespace(img=img, boxes=np.array([[[0, 0], [w, 0], [w, h], [0, h]]], np.float32))


@pytest.mark.parametrize(
    "size",
    [
        (1600, 1200),
        (2000, 2000),
        (2000, 250),  # the most an ordinary page is enlarged: 5888x736
        (9600, 2400),  # a 1920x6 strip, as RapidOCR pads it
        (30, 9600),  # a column strip: small, but enlarging it to 256 px wide would make 21 megapixels
    ],
)
def test_the_large_detector_is_never_shown_more_than_the_cap(size: tuple[int, int]) -> None:
    from fusion_vision_mcp.constants import OCR_LARGE_MAX_PIXELS
    from fusion_vision_mcp.ppocr_engine import _at_page_scale, _CappedDetector

    (width, height), detector = size, _BoxDetector()
    page = np.zeros((height, width, 3), np.uint8)
    # A whole page, and a strip read at its page's scale: the two limits combine.
    strip = _at_page_scale(
        SimpleNamespace(max_side_len=2000, text_det=_CappedDetector(detector)), (2000, 2000)
    ).text_det
    for read in (_CappedDetector(detector), strip):
        found = read(page)
        (h, w), limit = detector.shapes[-1], detector.limits[-1]
        assert h * w * max(1.0, limit / min(h, w)) ** 2 <= OCR_LARGE_MAX_PIXELS
        assert found.img is page and np.allclose(found.boxes[0][2], (width, height))
    if width * height * max(1.0, 736 / min(size)) ** 2 <= OCR_LARGE_MAX_PIXELS:
        assert detector.limits[0] == 736 and detector.shapes[0] == (height, width)  # an ordinary page is left alone
    assert detector.limit_side_len == 736


class _FakeEngine:
    """Returns the same spans for any reading (the tests call `_sharpened_extra` directly)."""

    sharpened_pass = True

    def __init__(self, second: list[str]) -> None:
        self.second = second

    def readtext(self, image: object) -> list[dict]:
        return [{"text": t, "confidence": 0.9, "box": [0, 10 * i, 50, 10 * i + 8]} for i, t in enumerate(self.second)]


def test_sharpened_pass_adds_only_new_spans_of_three_characters() -> None:
    """The B2b rule: lone letters ("A", "7", "03") were what made text-free photos non-empty."""
    from types import SimpleNamespace

    from PIL import Image

    from fusion_vision_mcp.analysis import _sharpened_extra

    app = SimpleNamespace(ocr_engine=_FakeEngine(["A", "03", "Exit", "OPEN 24h", "abc"]))
    extra = _sharpened_extra(app, Image.new("RGB", (64, 64)), "Open 24H\nsomething")  # type: ignore[arg-type]
    assert [r["text"] for r in extra] == ["Exit", "abc"]


def test_sharpened_pass_is_skipped_for_engines_without_the_flag() -> None:
    from types import SimpleNamespace

    from PIL import Image

    from fusion_vision_mcp.analysis import _sharpened_extra

    engine = _FakeEngine(["Exit"])
    engine.sharpened_pass = False
    assert _sharpened_extra(SimpleNamespace(ocr_engine=engine), Image.new("RGB", (64, 64)), "") == []  # type: ignore[arg-type]


def _span(text: str, box: list[int]) -> dict[str, object]:
    return {"text": text, "confidence": 0.9, "box": box}


@pytest.mark.parametrize(
    ("text", "box", "expected"),
    [
        ("Normal text", [2, 1, 100, 11], {"respells": "Nomal text"}),
        (
            "Total due: 5,990.68",
            [0, 40, 150, 50],
            {"respells": "Total due: 5,990.66"},
        ),  # one line the first reading split
        ("Normal text", [0, 80, 100, 90], {}),  # alike, somewhere else on the page
        ("Something else", [0, 0, 100, 10], {}),  # the same place, other words
        ("Through The Never", [0, 20, 200, 30], {}),  # adds to a short line: new text, not another spelling
    ],
)
def test_a_sharpened_line_says_which_line_it_respells(text: str, box: list[int], expected: dict[str, str]) -> None:
    from fusion_vision_mcp.analysis import _respelled

    first = [
        _span("Nomal text", [0, 0, 100, 10]),
        _span("The", [0, 20, 30, 30]),
        _span("Total", [0, 40, 40, 50]),
        _span("due: 5,990.66", [45, 40, 150, 50]),
        _span("", [0, 80, 100, 90]),
    ]
    assert _respelled(_span(text, box), first) == expected


def test_ocr_marks_a_respelled_line_and_keeps_both() -> None:
    from types import SimpleNamespace

    from PIL import Image

    from fusion_vision_mcp.analysis import ocr_pages

    class TwoReadings:
        sharpened_pass = True

        def __init__(self) -> None:
            self.calls = 0

        def readtext(self, image: object) -> list[dict[str, object]]:
            self.calls += 1
            return [_span("Nomal text" if self.calls == 1 else "Normal text", [0, 0, 60, 10])]

    app = SimpleNamespace(ocr_engine=TwoReadings(), answerer=None)
    page = ocr_pages(app, [Image.new("RGB", (64, 64))], lfm_read=False)[0]  # type: ignore[arg-type]
    assert page["text"] == "Nomal text\nNormal text"
    assert [r.get("respells") for r in page["text_regions"]] == [None, "Nomal text"]


def _blurred_fixture(name: str, sigma: int) -> "object":
    from pathlib import Path

    from PIL import Image, ImageFilter

    with Image.open(Path(__file__).parent / name) as im:
        return im.convert("RGB").filter(ImageFilter.GaussianBlur(sigma))


def test_sharpened_pass_recovers_words_on_a_blurred_paragraph() -> None:
    """At Gaussian 2 the first reading keeps 18 of the paragraph's 40 words; the sharpened read adds a line."""
    from types import SimpleNamespace

    from fusion_vision_mcp.analysis import ocr_pages
    from fusion_vision_mcp.ppocr_engine import PPOCREngine

    text = ocr_pages(
        SimpleNamespace(ocr_engine=PPOCREngine(), answerer=None), [_blurred_fixture("layout_paragraph.png", 2)]
    )[0]["text"]  # type: ignore[arg-type,list-item]
    assert "no second column" in text


@pytest.mark.parametrize("sigma", [2, 3])
def test_sharpened_pass_keeps_a_blurred_text_free_photo_empty(sigma: int) -> None:
    from types import SimpleNamespace

    from fusion_vision_mcp.analysis import ocr_pages
    from fusion_vision_mcp.ppocr_engine import PPOCREngine

    page = ocr_pages(SimpleNamespace(ocr_engine=PPOCREngine(), answerer=None), [_blurred_fixture("sample.jpg", sigma)])[
        0
    ]  # type: ignore[arg-type,list-item]
    assert page["text"] == "" and page["text_regions"] == []


def test_caption_and_vqa_reading_skips_the_sharpened_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """`sharpened=False` (caption's text line, query_image's OCR context) returns the first reading alone."""
    from types import SimpleNamespace

    from PIL import Image

    from fusion_vision_mcp import analysis

    monkeypatch.setattr(analysis, "_read_upright_turn", lambda app, image: ([], 0))
    app = SimpleNamespace(ocr_engine=_FakeEngine(["Exit"]), answerer=None)
    page = Image.new("RGB", (64, 64))
    assert analysis.ocr_pages(app, [page])[0]["text"] == "Exit"  # type: ignore[arg-type]
    assert analysis.ocr_pages(app, [page], sharpened=False)[0]["text"] == ""  # type: ignore[arg-type]


class _FakeAnswerer:
    def __init__(self, reply: str) -> None:
        self.reply, self.calls = reply, []

    def answer(self, images: list, prompts: list[str], *, max_new_tokens: int = 128) -> list[str]:
        self.calls.append((prompts, max_new_tokens))
        return [self.reply] * len(images)


def test_lfm_read_appends_only_lines_whose_words_are_new(monkeypatch: pytest.MonkeyPatch) -> None:
    """OT0's merge (`token_dedup_2char_or_digit`): NONE-style lines, 1-character non-digit lines and lines whose words
    already appear consecutively in the reading are dropped; 2-character and digit-only lines are kept."""
    from types import SimpleNamespace

    from PIL import Image

    from fusion_vision_mcp import analysis
    from fusion_vision_mcp.constants import OCR_LFM_MAX_NEW_TOKENS, OCR_LFM_PROMPT

    monkeypatch.setattr(
        analysis, "_read_upright_turn", lambda app, image: ([{"text": "OPEN 24h", "box": [0, 0, 9, 9]}], 0)
    )
    lfm = _FakeAnswerer("Open 24H\nNONE\nNo text here\nA7\nx\n13\nFresh Bread Daily\n\nEst. 1921\n24h")
    app = SimpleNamespace(ocr_engine=_FakeEngine([]), answerer=lfm)
    page = analysis.ocr_pages(app, [Image.new("RGB", (64, 64))])[0]  # type: ignore[arg-type]
    assert page["text"] == "OPEN 24h\nA7\n13\nFresh Bread Daily\nEst. 1921"
    assert page["text_regions"][-1] == {"text": "Est. 1921", "confidence": None, "box": None, "source": "lfm"}
    assert lfm.calls == [([OCR_LFM_PROMPT], OCR_LFM_MAX_NEW_TOKENS)]


def test_lfm_read_compares_whole_words_not_letters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Before OT0 a line was a repeat when its letters appeared anywhere in the reading ("PEN" inside "OPEN", "7"
    inside "1721"); now only a run of the reading's own words is. A single digit is kept (Gate 1's gains were mostly
    short numbers)."""
    from types import SimpleNamespace

    from PIL import Image

    from fusion_vision_mcp import analysis

    monkeypatch.setattr(
        analysis, "_read_upright_turn", lambda app, image: ([{"text": "OPEN since 1721", "box": [0, 0, 9, 9]}], 0)
    )
    app = SimpleNamespace(ocr_engine=_FakeEngine([]), answerer=_FakeAnswerer("PEN\n7\nsince 1721\nopen since"))
    page = analysis.ocr_pages(app, [Image.new("RGB", (64, 64))])[0]  # type: ignore[arg-type]
    assert page["text"] == "OPEN since 1721\nPEN\n7"


def test_ot0_replay_matches_gate_1() -> None:
    """30 cached LFM2.5 replies from VisionBench `step3_ot_gate.py` (Gate 1, 2026-11-28), chosen to cover every page
    the new merge changed plus unchanged ones. All 625 pages replayed identically when this shipped. Since Wave 0A
    (2026-12-02) a later line with the same words as a kept one is dropped: the expected lines are the gate's with
    those repeats removed (VisionBench `wave0a_lfm_extra_dedup_replay.py`: 28 lines on 15 of 625 pages, no score
    changed)."""
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from fusion_vision_mcp import analysis

    rows = json.loads((Path(__file__).parent / "ot0_replay.json").read_text(encoding="utf-8"))
    assert len(rows) >= 25 and any(r["added"] for r in rows) and any(not r["added"] for r in rows)
    for r in rows:
        app = SimpleNamespace(ocr_engine=_FakeEngine([]), answerer=_FakeAnswerer(r["reply"]))
        got = [e["text"] for e in analysis._lfm_extra(app, None, r["reading"])]  # type: ignore[arg-type]
        seen: set[tuple[str, ...]] = set()
        expected = []
        for line in r["added"]:
            if (key := tuple(analysis._words(line))) not in seen:
                seen.add(key)
                expected.append(line)
        assert got == expected, r["uid"]
    assert any(len(r["added"]) != len(set(map(tuple, map(analysis._words, r["added"])))) for r in rows)


def test_lfm_extra_drops_a_repeated_line() -> None:
    from fusion_vision_mcp.analysis import lfm_extra_lines

    reply = "Done\nSave.pw\nDONE!\nSave.pw\nMont"
    assert lfm_extra_lines(reply, "Disp") == ["Done", "Save.pw", "Mont"]
    # A line the reading already has is still dropped as before.
    assert lfm_extra_lines(reply, "Save pw") == ["Done", "Mont"]


def test_lfm_read_never_runs_on_a_page_read_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """The screen's `append_if_text`: what keeps a text-free image empty."""
    from types import SimpleNamespace

    from PIL import Image

    from fusion_vision_mcp import analysis

    monkeypatch.setattr(analysis, "_read_upright_turn", lambda app, image: ([], 0))
    lfm = _FakeAnswerer("STOP")
    app = SimpleNamespace(ocr_engine=_FakeEngine([]), answerer=lfm)
    assert analysis.ocr_pages(app, [Image.new("RGB", (64, 64))])[0]["text"] == ""  # type: ignore[arg-type]
    assert lfm.calls == []


def test_lfm_read_is_skipped_when_off_or_lfm_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from PIL import Image

    from fusion_vision_mcp import analysis

    class _Broken:
        def answer(self, *a: object, **k: object) -> list[str]:
            raise OSError("no weights")

    monkeypatch.setattr(analysis, "_read_upright_turn", lambda app, image: ([{"text": "Exit", "box": [0, 0, 9, 9]}], 0))
    page = Image.new("RGB", (64, 64))
    lfm = _FakeAnswerer("Fire door")
    app = SimpleNamespace(ocr_engine=_FakeEngine([]), answerer=lfm)
    assert analysis.ocr_pages(app, [page], lfm_read=False)[0]["text"] == "Exit"  # type: ignore[arg-type]
    assert lfm.calls == []
    broken = SimpleNamespace(ocr_engine=_FakeEngine([]), answerer=_Broken())
    assert analysis.ocr_pages(broken, [page])[0]["text"] == "Exit"  # type: ignore[arg-type]
    engine = _FakeEngine([])
    engine.sharpened_pass = False  # EasyOCR (non-English) was not measured
    assert analysis.ocr_pages(SimpleNamespace(ocr_engine=engine, answerer=lfm), [page])[0]["text"] == "Exit"  # type: ignore[arg-type]


def test_every_span_says_which_reading_found_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Output_And_Ingestion_Plan step 12: `source` on each span; the text itself is unchanged."""
    from types import SimpleNamespace

    from PIL import Image

    from fusion_vision_mcp import analysis

    monkeypatch.setattr(analysis, "_read_upright_turn", lambda app, image: ([{"text": "OPEN", "box": [0, 0, 9, 9]}], 0))
    lines = ["OPEN", "Exit", "Fresh Bread"]
    app = SimpleNamespace(ocr_engine=_FakeEngine(["Exit"]), answerer=_FakeAnswerer(f"{lines[0]}\n{lines[2]}"))
    page = analysis.ocr_pages(app, [Image.new("RGB", (64, 32))])[0]  # type: ignore[arg-type]
    assert [(r["text"], r["source"]) for r in page["text_regions"]] == [
        ("OPEN", "ocr"),
        ("Exit", "ocr_sharpened"),
        ("Fresh Bread", "lfm"),
    ]
    assert page["text"] == "\n".join(lines) and page["image_size"] == [64, 32]
