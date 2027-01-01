"""`ocr`'s second reading of each line (OpenOCRv2) and the line pictures it is given."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from fusion_vision_mcp.analysis import ocr_pages
from fusion_vision_mcp.second_reader import SecondReader, cut_loop, input_size, same_text, weights

PAGE = Image.new("RGB", (64, 64), "white")


class _Engine:
    """PP-OCRv6 with one reading for the page and one for the sharpened copy; `plain` is what the lines are cut from."""

    sharpened_pass = True

    def __init__(self, first: list[str], sharp: list[str] | None = None) -> None:
        self.readings = [first, sharp or []]
        self.calls: list[tuple[Any, Any]] = []

    def readtext(self, image: Any, plain: Any = None) -> list[dict[str, Any]]:
        self.calls.append((image, plain))
        texts = self.readings[len(self.calls) - 1]
        # Each line's "pixels" are its own text, so the reader below can answer by line.
        cut = {} if plain is None else {"crop": "pixels"}
        return [
            {"text": t, "confidence": 0.9, "box": [0, 10 * i, 50, 10 * i + 8]} | ({"crop": t} if cut else {})
            for i, t in enumerate(texts)
        ]


class _Second:
    def __init__(self, readings: dict[str, tuple[str, float]], error: Exception | None = None) -> None:
        self.readings, self.error, self.asked = readings, error, list[Any]()

    def read(self, lines: Any) -> list[tuple[str, float]]:
        self.asked += lines
        if self.error is not None:
            raise self.error
        return [self.readings.get(line, (line, 1.0)) for line in lines]


def _ocr(engine: Any, reader: Any, answerer: Any = None, large: Any = None, **how: Any) -> dict[str, Any]:
    app: Any = SimpleNamespace(ocr_engine=engine, second_reader=reader, answerer=answerer, ocr_large_engine=large)
    return ocr_pages(app, [PAGE], **{"ascii_map": True, "second_reader": True, **how})[0]


def test_a_different_reading_is_added_after_the_page_and_names_its_line() -> None:
    lfm = SimpleNamespace(answer=lambda *_a, **_k: ["Enjoy the Ride\nOpen daily"])
    page = _ocr(
        _Engine(["Enjoy the Rile", "ATARI"], ["Cafe 1"]), _Second({"Enjoy the Rile": ("Enjoy the Ride", 0.8)}), lfm
    )
    # LFM2.5's "Enjoy the Ride" is now a repeat.
    assert page["text"] == "Enjoy the Rile\nATARI\nCafe 1\nEnjoy the Ride\nOpen daily"
    added = page["text_regions"][3]
    assert added == {
        "text": "Enjoy the Ride",
        "confidence": 0.8,
        "box": page["text_regions"][0]["box"],
        "source": "ocr_second",
        "respells": "Enjoy the Rile",
    }
    assert all("crop" not in r for r in page["text_regions"])


@pytest.mark.parametrize(
    "reading",
    [
        ("Enjoy the Ride", 0.74),  # not sure enough
        ("ENJOY, the rilé!", 0.99),  # the same letters
        ("--", 0.99),
        ("", 0.0),
    ],
)
def test_readings_that_are_not_added(reading: tuple[str, float]) -> None:
    assert _ocr(_Engine(["Enjoy the Rile"]), _Second({"Enjoy the Rile": reading}))["text"] == "Enjoy the Rile"


def test_sharpened_lines_are_cut_from_the_page_itself() -> None:
    engine, reader = _Engine(["Exit"], ["Open"]), _Second({})
    _ocr(engine, reader)
    (first, first_plain), (sharp, sharp_plain) = engine.calls
    assert first is first_plain is sharp_plain and sharp is not first
    assert reader.asked == ["Exit", "Open"]


def test_only_pages_the_small_models_read_get_a_second_reading() -> None:
    for first in ([], ["A"]):
        reader = _Second({"A": ("B", 0.99), "Exit": ("Exits", 0.99)})
        assert _ocr(_Engine(first), reader, large=_Engine(["Exit"]))["text"] == "Exit"
        assert reader.asked == []


def test_nothing_else_uses_the_second_reader() -> None:
    """The caption's text line, `query_image` and table cells were not measured with it."""
    for how in ({"second_reader": False}, {"ascii_map": False}, {"ascii_map": False, "sharpened": False}):
        engine, reader = _Engine(["Exit"]), _Second({"Exit": ("Exits", 0.99)})
        assert _ocr(engine, reader, **how)["text"] == "Exit"
        assert reader.asked == [] and all(plain is None for _, plain in engine.calls)


def test_a_second_reader_that_cannot_load_leaves_our_reading() -> None:
    page = _ocr(_Engine(["Exit"]), _Second({}, OSError("no network")))
    assert page["text"] == "Exit" and "crop" not in page["text_regions"][0]


def test_the_tool_and_its_batch_operation_both_use_it() -> None:
    from fusion_vision_mcp.analysis import _dispatch

    app: Any = SimpleNamespace(
        ocr_engine=_Engine(["Rile"]), second_reader=_Second({"Rile": ("Ride", 0.9)}), answerer=None
    )
    assert _dispatch(app, "ocr", [PAGE], question="", object_name="") == ["Rile\nRide"]


def test_cut_lines_match_the_lines_returned() -> None:
    """RapidOCR drops blank and unsure lines after reading them; their pictures must go too."""
    from fusion_vision_mcp.ppocr_engine import _line_cutter

    class Rapid:
        text_score, width_height_ratio, min_height = 0.5, 8, 30

        def preprocess_img(self, img: Any) -> Any:
            return img, {}

        def crop_text_regions(self, img: np.ndarray, boxes: Any) -> list[np.ndarray]:
            return [img[y : y + 1] for y in boxes]

        def recognize_txt(self, img: Any) -> Any:
            return SimpleNamespace(txts=("one", " ", "three", "four"), scores=(0.9, 0.9, 0.4, 0.5))

    shipped = Rapid()
    plain = np.arange(40).repeat(40).reshape(40, 40, 1).repeat(3, 2).astype(np.uint8)
    cutter = _line_cutter(shipped, plain)
    sharp = cutter.crop_text_regions(np.zeros_like(plain), [3, 5, 7, 9])
    cutter.recognize_txt(sharp)
    assert [int(c[0, 0, 0]) for c in cutter.crops] == [3, 9]
    assert all(c.max() == 0 for c in sharp)  # PP-OCRv6 still reads what it was given
    assert "recognize_txt" not in vars(shipped)


@pytest.mark.parametrize(
    ("line", "size"),
    [((50, 50), (64, 64)), ((20, 60), (64, 64)), ((100, 50), (96, 48)), ((150, 50), (112, 40)), ((200, 50), (128, 32))]
    + [((500, 50), (320, 32)), ((5000, 50), (640, 32))],
)
def test_input_size(line: tuple[int, int], size: tuple[int, int]) -> None:
    assert input_size(*line) == size


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("Total ........", "Total ........"),  # 8 of 14 characters is under 60%
        ("To ..........", "To ."),
        ("abababababab", "ab"),
        ("----------", ""),
        ("1000000", "1000000"),
        ("", ""),
    ],
)
def test_cut_loop(text: str, kept: str) -> None:
    assert cut_loop(text) == kept


def test_same_text() -> None:
    assert same_text("CAFÉ!", "cafe") and same_text("a b", "AB") and not same_text("ATAR1", "ATARI")


def test_weights_take_the_form_of_the_graph() -> None:
    rng = np.random.default_rng(0)
    norm = {k: rng.random(2, np.float32) for k in ("weight", "bias", "running_mean", "running_var")}
    conv = rng.random((2, 3, 1, 1), np.float32)
    out = weights(
        {"fc.weight": rng.random((2, 3), np.float32), "fc.bias": norm["bias"], "stem.conv.weight": conv}
        | {f"stem.norm.{k}": v for k, v in norm.items()}
        | {"stem.norm.num_batches_tracked": np.array(7)}
    )
    assert set(out) == {"fc.weight", "fc.bias", "stem.fused.weight", "stem.fused.bias"}
    assert out["fc.weight"].shape == (3, 2)
    x = rng.random(3, np.float32)
    plain = ((conv[:, :, 0, 0] @ x) - norm["running_mean"]) / np.sqrt(norm["running_var"] + 1e-5)
    fused = out["stem.fused.weight"][:, :, 0, 0] @ x + out["stem.fused.bias"]
    assert np.allclose(plain * norm["weight"] + norm["bias"], fused, rtol=1e-4)


def test_it_reads_the_lines_ppocr_finds() -> None:
    """Loads both models: the graph takes the publisher's weights, and a cut line holds the text of its span."""
    from fusion_vision_mcp.ppocr_engine import PPOCREngine

    page = Image.new("RGB", (900, 260), "white")
    draw, font = ImageDraw.Draw(page), ImageFont.load_default(40)
    lines = ["Invoice number 4471", "Enjoy the ride", "Total due 812.50"]
    for i, line in enumerate(lines):
        draw.text((40, 20 + 80 * i), line, "black", font)
    engine = PPOCREngine()
    spans = engine.readtext(page, plain=page)
    assert [{k: v for k, v in s.items() if k != "crop"} for s in spans] == engine.readtext(page)
    read = SecondReader().read([s["crop"] for s in spans])
    assert [s["text"] for s in spans] == [text for text, _ in read] == lines
    assert all(confidence > 0.9 for _, confidence in read)
