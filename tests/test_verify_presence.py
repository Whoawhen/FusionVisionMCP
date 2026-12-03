"""`query_image(verify_presence=true)`: parity with the Q2-F gate, and the routing and fail-open rules."""

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from fusion_vision_mcp import analysis
from fusion_vision_mcp.analysis import presence_found, verify_presence
from fusion_vision_mcp.constants import VERIFY_PRESENCE_NO
from fusion_vision_mcp.question import presence_target

REPLAY = json.loads((Path(__file__).parent / "q2f_replay.json").read_text(encoding="utf-8"))["rows"]


def test_replay_targets_match_the_gate() -> None:
    """The gate asked about each label name; the shipped parser must recover exactly that name from its question."""
    wrong = [(r["q"], presence_target(r["q"])) for r in REPLAY if presence_target(r["q"]) != r["name"].lower()]
    assert len(REPLAY) == 518
    assert wrong == []


def test_replay_decisions_match_the_gate() -> None:
    """All 518 recorded (yes, detect, count) triples give the gate's decision; 29 yes answers become no."""
    assert [presence_found(r["yes"], r["detect"], r["count"]) for r in REPLAY] == [r["verify"] for r in REPLAY]
    assert sum(r["yes"] and not r["verify"] for r in REPLAY) == 29


@pytest.mark.parametrize(
    ("question", "target"),
    [
        ("Is there a dog on the sofa?", "dog"),
        ("Are there any boats in this image?", "boats"),
        ("Is there snow in this image?", "snow"),
        ("Is there a traffic light visible?", "traffic light"),
        ("What colour is the car?", None),
        ("Is the dog brown?", None),
        ("Is there any text written on the sign?", None),  # routes to OCR: left alone, as the screens left it
    ],
)
def test_presence_target(question: str, target: str | None) -> None:
    assert presence_target(question) == target


class _Calls:
    def __init__(self, boxes: list[Any] | Exception, count: int | Exception) -> None:
        self.boxes, self.count = boxes, count
        self.log: list[str] = []

    def detect(self, app: Any, images: Any, name: str, **kw: Any) -> list[dict[str, Any]]:
        self.log.append("count_detect" if kw.get("adaptive_threshold") else "detect")
        if kw.get("adaptive_threshold"):
            return [{"bboxes": []}]
        if isinstance(self.boxes, Exception):
            raise self.boxes
        return [{"bboxes": self.boxes, "detector": "sam3"}]

    def finish(self, app: Any, image: Any, name: str, res: dict[str, Any], **kw: Any) -> None:
        self.log.append("finish_count")
        self.finish_kwargs = kw
        if isinstance(self.count, Exception):
            raise self.count
        res["count"] = self.count


def _run(monkeypatch: pytest.MonkeyPatch, calls: _Calls, question: str, answer: str) -> dict[str, Any] | None:
    monkeypatch.setattr(analysis, "execute_detection", calls.detect)
    monkeypatch.setattr(analysis, "finish_count", calls.finish)
    return verify_presence(object(), Image.new("RGB", (8, 8)), question, answer)  # type: ignore[arg-type]


def test_detect_finds_it_keeps_yes_and_skips_count(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _Calls(boxes=[[0, 0, 4, 4]], count=0)
    out = _run(monkeypatch, calls, "Is there a cat in this image?", "Yes, there is a cat.")
    assert out is not None
    assert out["answer"] == "Yes, there is a cat."
    assert out["presence"]["verified"] is True
    assert calls.log == ["detect"]


def test_count_rescues_when_detect_misses(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _Calls(boxes=[], count=2)
    out = _run(monkeypatch, calls, "Is there a cat in this image?", "Yes.")
    assert out is not None
    assert out["answer"] == "Yes."
    assert out["presence"]["count_objects"]["count"] == 2
    assert calls.log == ["detect", "count_detect", "finish_count"]


def test_neither_finds_it_answers_no(monkeypatch: pytest.MonkeyPatch) -> None:
    out = _run(monkeypatch, _Calls(boxes=[], count=0), "Is there a cat in this image?", "Yes, I see a cat.")
    assert out is not None
    assert out["answer"] == VERIFY_PRESENCE_NO.format(target="cat")
    assert analysis._polarity(out["answer"]) == "no"
    assert out["presence"]["model_answer"] == "Yes, I see a cat."
    assert out["presence"]["verified"] is False


@pytest.mark.parametrize("which", ["detect", "count"])
def test_a_failed_check_fails_open(monkeypatch: pytest.MonkeyPatch, which: str) -> None:
    calls = _Calls(boxes=RuntimeError("boom") if which == "detect" else [], count=RuntimeError("boom"))
    out = _run(monkeypatch, calls, "Is there a cat in this image?", "Yes.")
    assert out is not None
    assert out["answer"] == "Yes."
    assert out["presence"]["verified"] is True
    assert "error" in out["presence"]["detect_objects" if which == "detect" else "count_objects"]


@pytest.mark.parametrize(
    ("question", "answer"),
    [("Is there a cat in this image?", "No, there is no cat."), ("What animal is this?", "Yes, a cat.")],
)
def test_no_check_without_a_yes_to_an_is_there_question(
    monkeypatch: pytest.MonkeyPatch, question: str, answer: str
) -> None:
    calls = _Calls(boxes=[], count=0)
    assert _run(monkeypatch, calls, question, answer) is None
    assert calls.log == []


@pytest.mark.parametrize(("detector", "expected"), [("sam3", 0), ("grounding_dino", None), ("florence2", None)])
def test_crowd_range_sam3_call_skipped_only_after_sam3(
    monkeypatch: pytest.MonkeyPatch, detector: str, expected: int | None
) -> None:
    calls = _Calls(boxes=[], count=0)
    real_detect = calls.detect

    def detect(app: Any, images: Any, name: str, **kw: Any) -> list[dict[str, Any]]:
        out = real_detect(app, images, name, **kw)
        if not kw.get("adaptive_threshold"):
            out[0]["detector"] = detector
        return out

    monkeypatch.setattr(analysis, "execute_detection", detect)
    monkeypatch.setattr(analysis, "finish_count", calls.finish)
    verify_presence(object(), Image.new("RGB", (8, 8)), "Is there a cat in this image?", "Yes.")  # type: ignore[arg-type]
    assert calls.finish_kwargs["sam3_count"] == expected
