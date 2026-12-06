"""`query_image`'s per-answer reliability block (step B): the kind classifier on fixed questions, the exact figures
each kind quotes, the "there is none" note, and that no answer is changed. No models."""

from typing import Any

import pytest
from PIL import Image

from fusion_vision_mcp.analysis import answer_reliability
from fusion_vision_mcp.question import question_kind
from tests.test_vqa_answers import _Answerer, _app, _query_image_tool


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ("Is the person wearing a hood?", "yes_no"),
        ("Does the menu include prices for both glass and bottle?", "yes_no"),
        ("What color is the jacket the person is wearing?", "colour"),
        ("What color is the round sign with the white diagonal arrow?", "colour"),
        ("How many whole cooked shrimp are placed on top of the noodles?", "count"),
        ("Is the wolf facing left or right?", "position"),
        ("Where is the application dock located on the screen?", "position"),
        ("What does the sign say?", "text"),
        ("What version identifier is displayed below the glowing XONOTIC title logo?", "text"),
        ("What object is hanging around the mannequin's neck?", "object"),
        ("Is the dog brown or black?", "other"),
        ("Describe the scene.", "other"),
    ],
)
def test_question_kind_on_fixed_questions(question: str, kind: str) -> None:
    assert question_kind(question) == kind


def test_reliability_figures_are_round_32s_exactly() -> None:
    assert answer_reliability("Is the person wearing a hood?", "Yes") == {
        "kind": "yes_no",
        "kind_reliability": {"pct": 94.4, "n": 72, "basis": "round 32"},
    }
    assert answer_reliability("What color is the car?", "red")["kind_reliability"] == {
        "pct": 81.9,
        "n": 171,
        "basis": "round 32",
    }
    assert answer_reliability("What does the sign say?", "OPEN")["kind_reliability"] == {
        "pct": 75.1,
        "n": 457,
        "basis": "round 32",
    }


@pytest.mark.parametrize(
    "question",
    [
        "How many cats are there?",  # classifier: count (87.2% precise on round 32, under the floor)
        "Where is the dock located?",  # position (55.6%)
        "What object is on the table?",  # object (84.3%)
        "Describe the scene.",
    ],
)
def test_kinds_under_the_precision_floor_report_other(question: str) -> None:
    r = answer_reliability(question, "a cat")
    assert r["kind"] == "other"
    assert r["kind_reliability"] == {"pct": 81.0, "n": 216, "basis": "round 32"}


def test_none_note_fires_on_the_exact_regex_and_never_on_yes_no() -> None:
    note = answer_reliability("What text is written on the box?", "There is no text visible.")["note"]
    assert note == (
        "An answer saying there is none was right 93.0% of the time (186 of 200 fresh questions, round 32); "
        "it is still a small model's answer."
    )
    for answer in ("None", "I cannot tell", "no visible label", "not visible"):
        assert "note" in answer_reliability("What object is on the table?", answer)
    # Outside the regex: "nothing" and "no one" do not match, and the regex is not widened.
    for answer in ("Nothing", "no one", "A cat"):
        assert "note" not in answer_reliability("What object is on the table?", answer)
    assert "note" not in answer_reliability("Is there a cat?", "none")


def test_query_image_returns_a_dict_per_image_and_keeps_the_answer(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    query = _query_image_tool(_app(_Answerer()), monkeypatch)
    path = tmp_path / "x.png"
    Image.new("RGB", (8, 8)).save(path)
    out = query(str(path), "What color is the car?", presence_check=False)
    assert out == [
        {
            "answer": "lfm:What color is the car?",
            "kind": "colour",
            "kind_reliability": {"pct": 81.9, "n": 171, "basis": "round 32"},
        }
    ]
    both = query(str(path), "What color is the car?", presence_check=False, check_consistency=True)
    assert both[0]["answer"] == "lfm:What color is the car?"
    assert both[0]["kind"] == "colour"
    assert {"control_answer", "consistent", "confidence"} <= set(both[0])


# -- count_objects and detect_objects (step B items 4 and 5) ------------------------------------------------------
from types import SimpleNamespace
from typing import cast

from fusion_vision_mcp import analysis
from fusion_vision_mcp.analysis import add_box_trust, count_reliability
from fusion_vision_mcp.tools import detection


@pytest.mark.parametrize(
    ("count", "reported", "pct", "n"),
    [(1, "1", 70.5, 61), (2, "2", 67.7, 31), (3, "3", 62.5, 16), (4, "4+", 64.0, 25), (17, "4+", 64.0, 25)],
)
def test_count_reliability_is_by_reported_count(count: int, reported: str, pct: float, n: int) -> None:
    r = count_reliability({"detector": "grounding_dino", "count": count})
    assert r is not None
    assert (r["reported"], r["exact_pct"], r["n"]) == (reported, pct, n)
    assert r["basis"].startswith("round 26 photo counts")


def test_count_reliability_is_absent_for_zero_flat_and_non_photo_counts() -> None:
    assert count_reliability({"detector": "grounding_dino", "count": 0}) is None  # one pair in the figure's source
    assert count_reliability({"detector": "florence2", "count": 2}) is None  # round 28 has no figure by reported count
    assert count_reliability({"detector": "sam3", "count": 2}) is None


def test_box_trust_marks_the_first_box_top_and_the_rest_candidates() -> None:
    r: dict[str, Any] = {"detector": "sam3", "bboxes": [[0, 0, 1, 1], [1, 1, 2, 2], [2, 2, 3, 3]]}
    add_box_trust(r)
    assert r["trust"] == ["top", "candidate", "candidate"]
    assert r["top_box_reliability"] == {
        "pct_low": 70.9,
        "pct_high": 72.9,
        "basis": "COCO and phase 11 photos, SAM 3 at 0.125; tune 70.9% (330 queries), confirm 72.9% (354)",
    }
    grounding: dict[str, Any] = {"detector": "grounding_dino", "bboxes": [[0, 0, 1, 1]]}
    add_box_trust(grounding)
    assert grounding["trust"] == ["top"]
    assert "top_box_reliability" not in grounding  # the figure is SAM 3's
    empty: dict[str, Any] = {"detector": "sam3", "bboxes": []}
    add_box_trust(empty)
    assert "trust" not in empty


def _tools(monkeypatch: pytest.MonkeyPatch, result: dict[str, Any]) -> Any:
    monkeypatch.setattr(detection, "execute_detection", lambda *a, **k: [dict(result)])
    monkeypatch.setattr(analysis, "finish_count", lambda *a, **k: None)  # behind count_report since 2026-12-02
    monkeypatch.setattr(detection, "_add_silhouette", lambda *a, **k: None)
    monkeypatch.setattr(detection, "check_semantic_ambiguity", lambda r: (SimpleNamespace(ambiguous=False), "x"))
    tools: dict[str, Any] = {}

    class _Mcp:
        def tool(self, *a: Any, **k: Any) -> Any:
            return lambda fn: tools.setdefault(fn.__name__, fn)

    detection.register(cast(Any, _Mcp()))
    return tools


def test_count_objects_adds_the_blocks_at_defaults_and_not_otherwise(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = _tools(monkeypatch, {"detector": "grounding_dino", "count": 3, "bboxes": []})
    path = tmp_path / "x.png"
    Image.new("RGB", (8, 8)).save(path)
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=SimpleNamespace()))
    out = tools["count_objects"](ctx, str(path), "cat")[0]
    assert out["count"] == 3
    assert out["count_reliability"]["exact_pct"] == 62.5
    assert out["presence_note"].startswith(
        "A count of 0 is the best local sign that something is absent, but not proof"
    )
    off = tools["count_objects"](ctx, str(path), "cat", lfm_check=False)[0]
    assert "count_reliability" not in off  # not the configuration round 26 measured
    assert "presence_note" in off
    moved = tools["count_objects"](ctx, str(path), "cat", threshold=0.5)[0]
    assert "count_reliability" not in moved


def test_detect_objects_adds_trust(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    tools = _tools(monkeypatch, {"detector": "sam3", "bboxes": [[0, 0, 4, 4], [1, 1, 3, 3]], "scores": [0.9, 0.3]})
    path = tmp_path / "x.png"
    Image.new("RGB", (8, 8)).save(path)
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=SimpleNamespace()))
    out = tools["detect_objects"](ctx, str(path), "cat")[0]
    assert out["trust"] == ["top", "candidate"]
    assert out["bboxes"] == [[0, 0, 4, 4], [1, 1, 3, 3]]


def test_add_image_geometry_is_additive_and_index_aligned() -> None:
    from fusion_vision_mcp.analysis import add_image_geometry

    image = Image.new("RGB", (200, 100))
    boxes = [[10.4, 0, 200, 100], [-3, 50, 250, 99.96]]
    result: dict[str, Any] = {
        "bboxes": [list(b) for b in boxes],
        "scores": None,
        "detector_boxes": {"bboxes": [[0, 0, 100, 50]], "scores": [0.5]},
    }
    add_image_geometry(image, result)
    assert result["bboxes"] == boxes  # pixel boxes untouched
    assert result["image_size"] == [200, 100]
    assert result["bboxes_norm"] == [[52, 0, 1000, 1000], [0, 500, 1000, 1000]]  # rounded, clamped to 0-1000
    assert result["detector_boxes"]["bboxes_norm"] == [[0, 0, 500, 500]]
    assert result["scores"] is None
    empty: dict[str, Any] = {"bboxes": []}
    add_image_geometry(image, empty)
    assert empty["bboxes_norm"] == [] and empty["image_size"] == [200, 100]
    assert "detector_boxes" not in empty


def test_detect_and_count_objects_report_image_geometry(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    tools = _tools(monkeypatch, {"detector": "sam3", "count": 1, "bboxes": [[0, 0, 4, 2]], "scores": [0.9]})
    path = tmp_path / "x.png"
    Image.new("RGB", (8, 4)).save(path)
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=SimpleNamespace()))
    for name in ("detect_objects", "count_objects"):
        out = tools[name](ctx, str(path), "cat")[0]
        assert out["image_size"] == [8, 4]
        assert out["bboxes_norm"] == [[0, 0, 500, 500]]
        assert out["bboxes"] == [[0, 0, 4, 2]]


def test_detect_objects_several_names_match_single_calls(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def detect(app: Any, images: list[Any], name: str, **kw: Any) -> list[dict[str, Any]]:
        calls.append(name)
        n = len(name)  # a different, repeatable result per name
        return [{"detector": "sam3", "bboxes": [[0, 0, n, n]], "scores": [0.5]} for _ in images]

    tools = _tools(monkeypatch, {})
    monkeypatch.setattr(detection, "execute_detection", detect)
    path = tmp_path / "x.png"
    Image.new("RGB", (8, 8)).save(path)
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=SimpleNamespace()))
    many = tools["detect_objects"](ctx, str(path), object_names=["cat", "dog", "cat", " ", "mouse"])
    assert list(many) == ["cat", "dog", "mouse"]  # in order, duplicates and blanks dropped
    for name in many:
        assert many[name] == tools["detect_objects"](ctx, str(path), name)
    assert calls == ["cat", "dog", "mouse", "cat", "dog", "mouse"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "Give object_name"),
        ({"object_name": "cat", "object_names": ["dog"]}, "not both"),
        ({"object_names": ["", " "]}, "empty"),
        ({"object_names": [f"n{i}" for i in range(13)]}, "At most 12"),
    ],
)
def test_detect_objects_name_arguments(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any], message: str
) -> None:
    tools = _tools(monkeypatch, {"detector": "sam3", "bboxes": []})
    path = tmp_path / "x.png"
    Image.new("RGB", (8, 8)).save(path)
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context=SimpleNamespace()))
    with pytest.raises(ValueError, match=message):
        tools["detect_objects"](ctx, str(path), **kwargs)
