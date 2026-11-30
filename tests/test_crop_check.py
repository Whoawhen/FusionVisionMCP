"""`count_objects`' crop check (C3, Wave 1, shipped 2026-11-29): it replays Gate 3's cached replies exactly, runs only
on a disputed Grounding DINO count of 1 or 2, and drops a box only on an explicit denial CLIP backs."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from fusion_vision_mcp.analysis import _parse_denial, crop_check
from fusion_vision_mcp.constants import COUNT_CROP_CHECK_TEMPLATE
from fusion_vision_mcp.memory import ModelMemoryError

_REPLAY = Path(__file__).parent / "c3_crop_check_replay.json"


class _Counter:
    def __init__(self, replies: list[str], fail: BaseException | None = None) -> None:
        self.replies, self.fail, self.asked = list(replies), fail, []

    def crop_check_reply(self, crop: Image.Image, name: str) -> dict[str, Any]:
        if self.fail is not None:
            raise self.fail
        self.asked.append((crop.size, name))
        return {"answer": self.replies.pop(0), "seconds": 0.0}


class _Clip:
    def __init__(self, rows: list[list[float]]) -> None:
        self.rows, self.prompts = list(rows), []

    def zero_shot(self, images: list, prompts: list[str]) -> list[list[float]]:
        self.prompts.append(prompts)
        return [self.rows.pop(0)]


def _result(count: int, *, detector: str = "grounding_dino", agree: bool | None = False) -> dict[str, Any]:
    boxes = [[10.0 + 100 * i, 10.0, 90.0 + 100 * i, 90.0] for i in range(count)]
    return {
        "detector": detector,
        "count": count,
        "bboxes": boxes,
        "points": [[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in boxes],
        "labels": ["dog"] * count,
        "scores": None,
        "count_basis": "lfm3_boxes",
        "count_agreement": {"agree": agree},
    }


def _run(result: dict[str, Any], counter: _Counter | None, clip: _Clip | None = None) -> dict[str, Any]:
    app = SimpleNamespace(box_counter=counter, aesthetic=clip or _Clip([]))
    crop_check(app, Image.new("RGB", (400, 200)), "dog", result)  # type: ignore[arg-type]
    return result


# ==== parity with the gate ========================================================================================


def test_replay_matches_gate_3() -> None:
    """All 32 triggered items of VisionBench `step3_c3_gate.py` (Gate 3, round 38) plus 7 it skipped; the full 242
    replayed identically when this shipped."""
    rows = json.loads(_REPLAY.read_text(encoding="utf-8"))
    assert sum(r["triggered"] for r in rows) >= 30 and any(r["candidate_count"] < r["count"] for r in rows)
    for r in rows:
        boxes = r["bboxes"]
        result = {
            "detector": r["detector"],
            "count": r["count"],
            "bboxes": [list(b) for b in boxes],
            "labels": [r["name"]] * len(boxes),
            "count_agreement": {"agree": r["agree"]},
        }
        counter = _Counter([b["reply"] for b in r["boxes"]])
        clip = _Clip([b["probs"] for b in r["boxes"] if b["probs"] is not None])
        crop_check(
            SimpleNamespace(box_counter=counter, aesthetic=clip), Image.new("RGB", (r["w"], r["h"])), r["name"], result
        )  # type: ignore[arg-type]
        assert bool(counter.asked) == r["triggered"], r["uid"]
        assert result["count"] == r["candidate_count"] == len(result["bboxes"]) == len(result["labels"]), r["uid"]


# ==== the rule ====================================================================================================


def test_reply_parsing_is_the_gates() -> None:
    assert _parse_denial("NO: wolf") == (True, "wolf")
    assert _parse_denial("No, it is a fox.") == (True, "it is a fox")
    assert _parse_denial("no") == (True, "different object")
    assert _parse_denial("YES") == (False, "")
    assert _parse_denial("Not sure") == (False, "")


@pytest.mark.parametrize(
    ("result", "why"),
    [
        (_result(1, agree=True), "agreement"),
        (_result(1, agree=None), "no agreement"),
        (_result(3), "count 3"),
        (_result(0), "count 0"),
        (_result(1, detector="florence2"), "flat image"),
        (_result(1, detector="sam3"), "other detector"),
    ],
)
def test_it_runs_only_on_a_disputed_grounding_dino_count_of_1_or_2(result: dict[str, Any], why: str) -> None:
    before = json.loads(json.dumps(result))
    counter = _Counter(["NO: cat"] * 3)
    assert _run(result, counter) == before and counter.asked == [], why


def test_a_denial_clip_backs_drops_the_box() -> None:
    clip = _Clip([[0.1, 0.8, 0.1]])
    out = _run(_result(1), _Counter(["NO: wolf"]), clip)
    assert out["count"] == 0 and out["bboxes"] == [] and out["points"] == [] and out["labels"] == []
    assert clip.prompts == [["a dog", "a wolf", "something else"]]
    assert out["crop_check"]["count_before"] == 1 and out["crop_check"]["boxes"][0]["dropped"] is True
    assert out["count_basis"] == "lfm3_boxes"  # still the count the check started from


def test_clip_siding_with_the_name_keeps_a_denied_box() -> None:
    out = _run(_result(1), _Counter(["NO: wolf"]), _Clip([[0.6, 0.3, 0.1]]))
    assert out["count"] == 1 and out["crop_check"]["boxes"][0] == {
        "box": [10.0, 10.0, 90.0, 90.0],
        "reply": "NO: wolf",
        "denied": True,
        "other": "wolf",
        "clip": {"a dog": 0.6, "a wolf": 0.3, "something else": 0.1},
        "dropped": False,
    }


def test_yes_never_asks_clip_and_two_boxes_can_lose_one() -> None:
    clip = _Clip([[0.1, 0.1, 0.8]])
    out = _run(_result(2), _Counter(["YES", "NO: shadow"]), clip)
    assert out["count"] == 1 == len(out["bboxes"]) == len(out["points"]) == len(out["labels"])
    assert out["bboxes"] == [[10.0, 10.0, 90.0, 90.0]] and len(clip.prompts) == 1


def test_scores_are_cut_with_the_boxes() -> None:
    result = _result(2)
    result["scores"] = [0.9, 0.5]
    out = _run(result, _Counter(["NO: cat", "YES"]), _Clip([[0.1, 0.9, 0.0]]))
    assert out["scores"] == [0.5] and out["count"] == 1


def test_the_question_is_the_gates() -> None:
    assert COUNT_CROP_CHECK_TEMPLATE.format(name="dog") == (
        "Is this a dog, or a different object? If it is a dog, reply YES. "
        "If it is a different object, reply NO: <name of what it is>."
    )


@pytest.mark.parametrize("exc", [OSError("gated"), ImportError("no ort"), MemoryError(), ModelMemoryError("short")])
def test_lfm3_unavailable_keeps_the_count(exc: BaseException) -> None:
    out = _run(_result(2), _Counter([], fail=exc))
    assert out["count"] == 2 and "skipped" in out["crop_check"]


def test_no_box_counter_changes_nothing() -> None:
    before = _result(1)
    assert _run(_result(1), None) == before
