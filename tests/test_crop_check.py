"""`count_objects`' crop check (C3, Wave 1, shipped 2026-11-29): it replays Gate 3's cached replies exactly, runs only
on a disputed Grounding DINO count of 1 or 2, and drops a box only on an explicit denial CLIP backs."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from fusion_vision_mcp.analysis import _parse_denial, crop_check
from fusion_vision_mcp.constants import COUNT_CROP_CHECK_TEMPLATE, COUNT_P2_SCORE_TRIGGER
from fusion_vision_mcp.memory import ModelMemoryError

_REPLAY = Path(__file__).parent / "c3_crop_check_replay.json"
_P2_REPLAY = Path(__file__).parent / "p2_replay.json"


class _Locator:
    """SAM 3 stand-in: `count` boxes, or raises `fail`."""

    def __init__(self, count: int, fail: BaseException | None = None) -> None:
        self.count, self.fail, self.asked = count, fail, []

    def detect_objects(self, images: list, name: str, threshold: float) -> list[dict[str, Any]]:
        self.asked.append((name, threshold))
        if self.fail is not None:
            raise self.fail
        return [{"count": self.count}]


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


def test_replay_matches_the_p2_gate() -> None:
    """P2 (2026-12-04): all 51 rows VisionBench `wave1_p2_gate.py` fired on (round 40) and 30 it checked and left.
    Each lands on the gate's count from its cached Grounding DINO score, SAM 3 count and replies. The 30 the gate left were
    never asked about, so they get a denial CLIP backs: SAM 3 found the object there, and must overrule it. SAM 3 is
    asked exactly when the score did not fire and a box would go."""
    rows = json.loads(_P2_REPLAY.read_text(encoding="utf-8"))
    assert sum(r["fired"] for r in rows) == 51 and sum(r["p2_count"] < r["count"] for r in rows) == 34
    for r in rows:
        boxes = r["bboxes"]
        result = {
            "detector": "grounding_dino",
            "count": r["count"],
            "bboxes": [list(b) for b in boxes],
            "labels": [r["name"]] * len(boxes),
            "scores": None,
            "detector_boxes": {"bboxes": [], "scores": [r["gd_max"]]},
            "count_agreement": {"agree": True},
        }
        cached = r["boxes"] if r["fired"] else [{"reply": "NO: decoy", "probs": [0.1, 0.8, 0.1]}] * len(boxes)
        clip = _Clip([b["probs"] for b in cached if b["probs"] is not None])
        locator = _Locator(r["sam3_count"])
        app = SimpleNamespace(box_counter=_Counter([b["reply"] for b in cached]), aesthetic=clip, locator=locator)
        crop_check(app, Image.new("RGB", (r["w"], r["h"])), r["name"], result)  # type: ignore[arg-type]
        assert result["count"] == r["p2_count"] == len(result["bboxes"]), r["uid"]
        by_score, lowered = r["gd_max"] < COUNT_P2_SCORE_TRIGGER, r["p2_count"] < r["count"]
        assert bool(locator.asked) == (not by_score and (lowered or not r["fired"])), r["uid"]
        assert ("crop_check" in result) == (by_score or lowered), r["uid"]


# ==== the rule ====================================================================================================


def _agreeing(count: int, scores: list[float] | None, *, after_c1: bool = True) -> dict[str, Any]:
    result = _result(count, agree=True)
    if after_c1:
        result["detector_boxes"] = {"bboxes": [], "scores": scores}
    else:
        result["scores"] = scores
    return result


def _run_p2(result: dict[str, Any], locator: _Locator | None, replies: list[str], clip: _Clip | None = None) -> dict:
    app = SimpleNamespace(box_counter=_Counter(replies), aesthetic=clip or _Clip([]), locator=locator)
    crop_check(app, Image.new("RGB", (400, 200)), "dog", result)  # type: ignore[arg-type]
    return result


def test_p2_a_low_grounding_dino_score_fires_without_sam3() -> None:
    locator = _Locator(1)
    out = _run_p2(_agreeing(1, [0.54]), locator, ["NO: wolf"], _Clip([[0.1, 0.8, 0.1]]))
    assert out["count"] == 0 and locator.asked == []
    assert out["crop_check"]["trigger"] == "agreeing_low_score" and out["crop_check"]["gd_max"] == 0.54


def test_p2_the_score_is_the_best_counted_box_before_c1_or_after() -> None:
    for after_c1 in (True, False):
        locator = _Locator(2)
        clip = _Clip([[0.1, 0.8, 0.1]] * 2)
        out = _run_p2(_agreeing(2, [0.9, 0.3], after_c1=after_c1), locator, ["NO: wolf"] * 2, clip)
        assert out == _agreeing(2, [0.9, 0.3], after_c1=after_c1), after_c1  # SAM 3 boxes it, so the count stands
        assert locator.asked == [("dog", 0.125)], after_c1


def test_p2_sam3_boxing_nothing_lets_the_check_drop_the_box() -> None:
    out = _run_p2(_agreeing(1, [0.8]), _Locator(0), ["NO: wolf"], _Clip([[0.1, 0.8, 0.1]]))
    assert out["count"] == 0
    check = out["crop_check"]
    assert (check["trigger"], check["gd_max"], check["sam3_count"]) == ("agreeing_sam3_zero", 0.8, 0)


def test_p2_sam3_is_not_asked_when_no_box_would_go() -> None:
    """SAM 3 takes about 8 s on CPU and could not change these counts (2026-12-29)."""
    for replies, clip in ((["YES"], _Clip([])), (["NO: wolf"], _Clip([[0.6, 0.3, 0.1]]))):
        locator = _Locator(0)
        out = _run_p2(_agreeing(1, [0.8]), locator, replies, clip)
        assert out == _agreeing(1, [0.8]) and locator.asked == []


@pytest.mark.parametrize("exc", [OSError("gated"), ImportError("no torch"), ModelMemoryError("short")])
def test_p2_sam3_unavailable_leaves_the_count(exc: BaseException) -> None:
    before = _agreeing(1, [0.8])
    out = _run_p2(_agreeing(1, [0.8]), _Locator(0, fail=exc), ["NO: cat"], _Clip([[0.1, 0.8, 0.1]]))
    assert out == before


def test_p2_never_runs_on_3_or_on_flat_images() -> None:
    for result in (_agreeing(3, [0.2]), {**_agreeing(1, [0.2]), "detector": "florence2"}):
        locator = _Locator(0)
        assert "crop_check" not in _run_p2(result, locator, ["NO: cat"]) and locator.asked == []


def test_c3_records_its_trigger() -> None:
    out = _run(_result(1), _Counter(["YES"]))
    assert out["crop_check"]["trigger"] == "disputed"


def test_reply_parsing_is_the_gates() -> None:
    assert _parse_denial("NO: wolf") == (True, "wolf")
    assert _parse_denial("No, it is a fox.") == (True, "it is a fox")
    assert _parse_denial("no") == (True, "different object")
    assert _parse_denial("YES") == (False, "")
    assert _parse_denial("Not sure") == (False, "")


@pytest.mark.parametrize(
    ("result", "why"),
    [
        (_result(1, agree=True), "agreement, no Grounding DINO score, no SAM 3"),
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


def test_a_lowered_count_says_so_and_carries_no_reliability_figure() -> None:
    """Output_And_Ingestion_Plan step 7: a count the check lowered names what it dropped, flags the agreement as the
    count before, and gets no `count_reliability` (no table measured such a count). `count_basis` is not renamed."""
    from fusion_vision_mcp.analysis import CROP_CHECK_RELIABILITY_NOTE, count_reliability

    result = _result(2, agree=False)
    result["count_agreement"]["reported_count"] = 2
    out = _run(result, _Counter(["YES", "NO: shadow"]), _Clip([[0.1, 0.1, 0.8]]))
    assert out["count"] == 1 and out["crop_check"]["boxes_dropped"] == 1
    assert out["crop_check"]["count_reliability"] == CROP_CHECK_RELIABILITY_NOTE
    assert out["count_agreement"]["reported_count"] == 2
    assert "from 2 to 1" in out["count_agreement"]["note_after_crop_check"]
    assert out["count_basis"] == "lfm3_boxes"
    assert count_reliability(out) is None


def test_a_check_that_kept_every_box_adds_nothing_new() -> None:
    out = _run(_result(1), _Counter(["YES"]))
    assert out["count"] == 1 and "boxes_dropped" not in out["crop_check"]
    assert "note_after_crop_check" not in out["count_agreement"]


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
