"""Arguments a tool must refuse or act on, checked without models: blank names and questions, options that do not
combine, a check that could not run, and one-page tools rendering one page of a PDF."""

import inspect
import math
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image
from pydantic import TypeAdapter, ValidationError

from fusion_vision_mcp import images as images_module
from fusion_vision_mcp.analysis import _dispatch
from fusion_vision_mcp.memory import ModelMemoryError
from fusion_vision_mcp.tools import aesthetics, detection, vqa


def _tools(app: Any = None) -> dict[str, Any]:
    tools: dict[str, Any] = {}
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=app))

    class _Mcp:
        def tool(self, *a: Any, **k: Any) -> Any:
            return lambda fn: tools.setdefault(fn.__name__, lambda *args, **kw: fn(ctx, *args, **kw))

    for module in (detection, vqa, aesthetics):
        module.register(_Mcp())  # type: ignore[arg-type]
    return tools


@pytest.fixture
def png(tmp_path: Path) -> str:
    path = tmp_path / "x.png"
    Image.new("RGB", (40, 40)).save(path)
    return str(path)


@pytest.fixture
def pdf(tmp_path: Path) -> str:
    """Four pages, 10, 20, 30 and 40 pixels wide."""
    pages = [Image.new("RGB", (10 * n, 40)) for n in range(1, 5)]
    buffer = BytesIO()
    pages[0].save(buffer, format="PDF", save_all=True, append_images=pages[1:])
    path = tmp_path / "x.pdf"
    path.write_bytes(buffer.getvalue())
    return str(path)


@pytest.mark.parametrize(
    ("tool", "arguments", "message"),
    [
        ("count_objects", {"object_name": " "}, "object_name is empty"),
        ("query_image", {"question": "\n"}, "question is empty"),
        ("spatial_relations", {"objects": []}, "objects is empty"),
        ("spatial_relations", {"objects": ["cup", ""]}, "a name in objects is empty"),
        ("segment", {"box": [0, 0, math.inf, 5]}, "box must be"),
        ("segment", {"box": [math.nan, 0, 5, 5]}, "box must be"),
        ("estimate_depth", {"boxes": [[0, 0, math.inf, 5]]}, "each box must be"),
    ],
)
def test_unusable_arguments_are_refused(png: str, tool: str, arguments: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _tools()[tool](png, **arguments)


@pytest.mark.parametrize(
    ("operation", "field"), [("detect", "object_name"), ("count", "object_name"), ("query", "question")]
)
def test_a_batch_refuses_blank_text(operation: str, field: str) -> None:
    app: Any = SimpleNamespace()
    with pytest.raises(ValueError, match=f"{field} is required"):
        _dispatch(app, operation, [Image.new("RGB", (8, 8))], question=" ", object_name=" ")


@pytest.mark.parametrize(
    "options", [["check_consistency"], ["verify_presence"], ["check_consistency", "verify_presence"]]
)
def test_structured_analysis_refuses_options_it_would_ignore(png: str, options: list[str]) -> None:
    with pytest.raises(ValueError, match=f"does not run {' or '.join(options)}"):
        _tools()["query_image"](png, "Is it real?", structured_analysis=True, **dict.fromkeys(options, True))


@pytest.mark.parametrize("error", [None, ModelMemoryError("no room"), RuntimeError("broken")])
def test_structured_analysis_says_when_the_text_was_not_checked(
    png: str, monkeypatch: pytest.MonkeyPatch, error: Exception | None
) -> None:
    def readtext(image: Any) -> list[Any]:
        if error is not None:
            raise error
        return []

    monkeypatch.setattr(vqa, "text_question_readings", lambda *a, **k: None)
    monkeypatch.setattr(vqa, "vqa_answers", lambda app, images, *a, **k: ["a hand"] * len(images))
    monkeypatch.setattr(vqa, "answer_confidences", lambda question, answers, signals: [None] * len(answers))
    monkeypatch.setattr(vqa, "analyze_inspection", lambda *a, **k: ([], []))
    app = SimpleNamespace(ocr_specialist=SimpleNamespace(readtext=readtext))
    [result] = _tools(app)["query_image"](png, "What is this?", structured_analysis=True)
    assert result["answer"] == "a hand"
    assert ("text_check" in result) is (error is not None)
    if error is not None:
        assert "could not be checked" in result["text_check"]["skipped"]


@pytest.mark.parametrize(("pages", "used"), [(None, 1), ([3, 2], 3)])
@pytest.mark.parametrize("tool", ["spatial_relations", "measure_framing"])
def test_one_page_tools_render_one_page(
    pdf: str, monkeypatch: pytest.MonkeyPatch, tool: str, pages: list[int] | None, used: int
) -> None:
    rendered: list[list[int]] = []
    check = images_module._check_pdf_pixels

    def recorded(doc: Any, indices: Any, src: object) -> None:
        rendered.append(list(indices))
        check(doc, indices, src)

    monkeypatch.setattr(images_module, "_check_pdf_pixels", recorded)
    monkeypatch.setattr(detection, "locate_related", lambda *a: {"located": [], "not_found": ["cup"], "truncated": []})
    monkeypatch.setattr(aesthetics, "_framing_one", lambda app, image, *a: {"width": image.width})
    arguments = {"objects": ["cup"]} if tool == "spatial_relations" else {}
    result = _tools()[tool](pdf, pages=pages, **arguments)
    assert rendered == [[used - 1]]
    assert result["assessed_page"] == used and result["assessed_page_count"] == 4
    with pytest.raises(ValueError, match="`pages` is empty"):
        _tools()[tool](pdf, pages=[], **arguments)


@pytest.mark.parametrize("names", [["cup"], ["cup", "table"]])
def test_one_name_is_measured_and_says_nothing_was_compared(png: str, names: list[str]) -> None:
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:30, 10:30] = True
    app = SimpleNamespace(segmenter=SimpleNamespace(segment=lambda image, boxes: [mask] * len(boxes)))
    result = _tools(app)["spatial_relations"](png, objects=names, boxes=[[10, 10, 30, 30]] * len(names))
    assert len(result["objects"]) == len(names) and len(result["relations"]) == len(names) - 1
    assert ("nothing to compare" in result.get("note", "")) is (len(names) == 1)


def test_a_blank_subject_is_no_subject(png: str, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def framing(app: Any, image: Any, subject: str, *a: Any) -> dict[str, Any]:
        asked.append(subject)
        return {}

    monkeypatch.setattr(aesthetics, "_framing_one", framing)
    _tools()["measure_framing"](png, target_subject="  ")
    assert asked == [""]


@pytest.mark.parametrize(
    ("operation", "missing"), [("detect", "object_name"), ("count", "object_name"), ("query", "question")]
)
def test_batch_names_a_missing_argument_for_each_image_without_opening_any(
    monkeypatch: pytest.MonkeyPatch, operation: str, missing: str
) -> None:
    opened: list[Any] = []
    monkeypatch.setattr(vqa, "get_images", lambda *a, **k: opened.append(a))
    out = _tools()["batch_analyze_images"](["a.png", "b.png"], operation, question=" ", object_name=" ")
    assert [(r["src"], r["success"]) for r in out] == [("a.png", False), ("b.png", False)]
    assert all(r["error"] == f"{missing} is required for the '{operation}' operation" for r in out)
    assert opened == []


def test_batch_says_what_to_install_for_a_missing_extra(monkeypatch: pytest.MonkeyPatch, png: str) -> None:
    def no_ocr(*a: Any, **k: Any) -> Any:
        raise ModuleNotFoundError("No module named 'rapidocr'", name="rapidocr")

    monkeypatch.setattr(vqa, "_dispatch", no_ocr)
    (row,) = _tools()["batch_analyze_images"]([png], "ocr")
    assert not row["success"] and "--extra ocr-specialist" in row["error"]


@pytest.mark.parametrize(
    ("tool", "argument", "low", "high"),
    [("count_objects", "threshold", 0.0, 1.0), ("measure_framing", "low_score_threshold", 0.0, 10.0)],
)
def test_a_number_outside_its_range_is_refused(tool: str, argument: str, low: float, high: float) -> None:
    signatures: dict[str, inspect.Signature] = {}

    class _Mcp:
        def tool(self, *a: Any, **k: Any) -> Any:
            return lambda fn: signatures.setdefault(fn.__name__, inspect.signature(fn))

    for module in (detection, aesthetics):
        module.register(_Mcp())  # type: ignore[arg-type]
    accepts: TypeAdapter[float] = TypeAdapter(signatures[tool].parameters[argument].annotation)
    assert [accepts.validate_python(v) for v in (low, high)] == [low, high]
    for outside in (low - 0.01, high + 0.01):
        with pytest.raises(ValidationError):
            accepts.validate_python(outside)
