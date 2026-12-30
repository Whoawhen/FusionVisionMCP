"""`count_objects`' LFM3 box count (C1, `gate_shipped0_lfm3_boxes`): the ported parser and fusion rule replay the
gates' cached replies exactly, and `analysis.lfm3_box_count` holds the handoff's invariants."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from fusion_vision_mcp.analysis import count_image, finish_count, lfm3_box_count
from fusion_vision_mcp.constants import COUNT_BOX_THRESHOLD
from fusion_vision_mcp.lfm3_boxes import extract_json_array, fuse_count, parse_norm_boxes
from fusion_vision_mcp.memory import ModelMemoryError

_REPLAY = Path(__file__).parent / "c1_lfm3_replay.json"


# ==== parity with the gates =======================================================================================


def test_replay_matches_the_gates_cached_counts() -> None:
    """25 cached LFM3 replies from VisionBench rounds 33 (photos) and 35 (flat), picked to cover a parse failure,
    overlapping boxes, a 36-box crowd, zeros and LFM3-says-none. The full sets (231 + 300) are re-scored by VisionBench
    `lfm3_same_label_gate.py`; this fixture keeps a slice of that. One reply (`dot`, a box of two
    coordinates) counted 0 in the gates and has been unreadable since 2026-12-29."""
    rows = json.loads(_REPLAY.read_text(encoding="utf-8"))
    assert len(rows) >= 20 and any(r["box_count"] is None for r in rows) and any(r["shipped"] == 0 for r in rows)
    for r in rows:
        parsed = parse_norm_boxes(r["answer"], r["w"], r["h"], coord_order="xyxy")
        box_count = parsed["filtered_count"] if parsed["parse_ok"] else None
        assert box_count == r["box_count"], r["key"]
        assert fuse_count(r["shipped"], box_count) == r["fused"], r["key"]


# ==== parser and rule =============================================================================================


def test_a_fenced_array_parses_and_scales_from_1000() -> None:
    raw = '```json\n[{"bbox_2d": [100, 200, 300, 400], "label": "cat"}]\n```'
    out = parse_norm_boxes(raw, 1000, 500)
    assert out["parse_ok"] and out["filtered_bboxes"] == [[100, 100, 300, 200]]


def test_no_array_is_a_parse_failure_and_an_empty_array_is_zero() -> None:
    assert extract_json_array("I see two cats.") == (None, False)
    assert parse_norm_boxes("I see two cats.", 100, 100)["parse_ok"] is False
    empty = parse_norm_boxes("[]", 100, 100)
    assert empty["parse_ok"] and empty["filtered_count"] == 0


def test_inverted_and_empty_boxes_are_dropped() -> None:
    raw = json.dumps([{"bbox_2d": [500, 500, 400, 600]}, {"bbox_2d": [10, 10, 10, 50]}, {"bbox_2d": [0, 0, 100, 100]}])
    assert parse_norm_boxes(raw, 100, 100)["filtered_bboxes"] == [[0, 0, 10, 10]]


def test_one_object_without_the_outer_brackets_is_one_box() -> None:
    out = parse_norm_boxes('{"bbox_2d": [100, 100, 500, 500], "label": "cat"}', 1000, 1000)
    assert out["parse_ok"] and out["filtered_bboxes"] == [[100, 100, 500, 500]]
    assert parse_norm_boxes('{"bbox_2d": [0, 0, 0, 0], "label": "cat"}', 1000, 1000)["parse_ok"]  # still "none"
    prose = "Let me look at each one.\n\n[720, 348, 888, 701] - yes, a dress."  # 48 saved replies read like this
    assert parse_norm_boxes(prose, 1000, 1000)["parse_ok"] is False


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity"])
def test_a_coordinate_that_is_no_number_drops_its_box(bad: str) -> None:
    boxes = f'[{{"bbox_2d": [{bad}, 0, 50, 50], "label": "cat"}}, {{"bbox_2d": [0, 0, 50, 50], "label": "cat"}}]'
    assert parse_norm_boxes(boxes, 1000, 1000)["filtered_count"] == 1
    assert parse_norm_boxes(f"[[{bad}, 0, 50, 50]]", 1000, 1000)["parse_ok"] is False


@pytest.mark.parametrize(
    "raw",
    [
        '[{"bbox_2d": [0, 0], "label": "dot"}]',
        '[{"bbox_2d": [-0.14, 0.78, -0.14, 0.94], "label": "1st W"}, {"bbox_2d": [-0.14, 0.44, -0.14, 0.66], "label": "2nd W"}]',
    ],
)
def test_a_list_of_only_unusable_boxes_is_unreadable_not_zero(raw: str) -> None:
    """Both are saved replies whose images held the objects (true counts 1 and 2)."""
    out = parse_norm_boxes(raw, 1000, 1000)
    assert out["parse_ok"] is False and out["filtered_count"] == 0


@pytest.mark.parametrize("raw", ['[{"bbox_2d": [0, 0, 0, 0], "label": "cat"}]', "[[0, 0, 0, 0]]", "[0, 0, 0, 0]", "[]"])
def test_an_all_zero_box_still_means_none(raw: str) -> None:
    out = parse_norm_boxes(raw, 1000, 1000)
    assert out["parse_ok"] and out["filtered_count"] == 0


def _boxes(*items: tuple[list[int], str]) -> str:
    return json.dumps([{"bbox_2d": box, "label": label} for box, label in items])


def test_a_box_repeated_under_the_same_label_is_counted_once() -> None:
    out = parse_norm_boxes(_boxes(([0, 0, 100, 100], "Cat"), ([0, 0, 100, 101], " cat ")), 1000, 1000)
    assert out["filtered_count"] == 1 and out["duplicates_dropped"] == 1 and out["raw_count"] == 2


def test_chart_lines_that_share_the_plot_box_are_counted_by_label() -> None:
    """LFM3 names each line by its legend and boxes the whole plot for all of them."""
    out = parse_norm_boxes(_boxes(*[([50, 50, 950, 950], f"series {i}") for i in range(7)]), 1000, 1000)
    assert out["filtered_count"] == 7 and out["duplicates_dropped"] == 0


def test_overlapping_and_nested_boxes_are_separate_objects() -> None:
    raw = _boxes(([0, 0, 400, 400], "leg"), ([0, 0, 400, 300], "leg"), ([50, 50, 150, 150], "leg"))
    assert parse_norm_boxes(raw, 1000, 1000)["filtered_count"] == 3


def test_fusion_keeps_zero_and_falls_back_on_an_unparsed_reply() -> None:
    assert fuse_count(0, 5) == 0
    assert fuse_count(3, None) == 3
    assert fuse_count(1, 4) == 4
    assert fuse_count(2, 0) == 0


# ==== lfm3_box_count invariants ===================================================================================


class _Counter:
    def __init__(self, answer: str = "", fail: BaseException | None = None) -> None:
        self.answer, self.fail, self.asked = answer, fail, 0

    def box_reply(self, image: Any, target: str) -> dict[str, Any]:
        self.asked += 1
        if self.fail is not None:
            raise self.fail
        return {"answer": self.answer, "hit_token_cap": False, "seconds": 0.1}

    def crop_check_reply(self, crop: Any, name: str) -> dict[str, Any]:
        """The crop check (C3, and P2 on an agreeing count) uses the same model: an unloadable one fails here too."""
        if self.fail is not None:
            raise self.fail
        return {"answer": "YES", "seconds": 0.1}


def _gd(count: int) -> dict[str, Any]:
    boxes = [[10 * i, 0, 10 * i + 8, 8] for i in range(count)]
    return {
        "count": count,
        "bboxes": boxes,
        "points": [[0, 0]] * count,
        "labels": ["cat"] * count,
        "scores": [0.5] * count,
        "detector": "grounding_dino",
        "detector_count": count,
        "count_basis": "detector",
    }


_IMAGE = Image.new("RGB", (1000, 1000))
_THREE = json.dumps([{"bbox_2d": [0, 0, 100, 100]}, {"bbox_2d": [200, 0, 300, 100]}, {"bbox_2d": [400, 0, 500, 100]}])


def _run(result: dict[str, Any], counter: Any) -> dict[str, Any]:
    lfm3_box_count(SimpleNamespace(box_counter=counter), _IMAGE, "cat", result)
    return result


def test_a_zero_never_calls_lfm3_and_never_changes() -> None:
    counter = _Counter(_THREE)
    before = _gd(0)
    out = _run(_gd(0), counter)
    assert counter.asked == 0 and out == before


def test_lfm3_boxes_replace_the_count_and_the_detector_count_stays() -> None:
    out = _run(_gd(1), _Counter(_THREE))
    assert out["count"] == 3 == len(out["bboxes"]) == len(out["points"]) == len(out["labels"])
    assert out["bboxes"] == [[0, 0, 100, 100], [200, 0, 300, 100], [400, 0, 500, 100]]
    assert out["scores"] is None
    assert out["count_basis"] == "lfm3_boxes" and out["count_model"] == "LFM3-VL-2B"
    assert out["detector_count"] == 1 and out["detector_boxes"]["bboxes"] == [[0, 0, 8, 8]]
    assert out["box_check"]["replaced_basis"] == "detector" and out["box_check"]["parse_ok"]


def test_lfm3_saying_none_makes_the_count_zero() -> None:
    out = _run(_gd(2), _Counter("[]"))
    assert out["count"] == 0 and out["bboxes"] == [] and out["count_basis"] == "lfm3_boxes"


def test_an_unparsed_reply_keeps_todays_count_and_boxes() -> None:
    before = _gd(2)
    out = _run(_gd(2), _Counter("Two cats."))
    assert {k: out[k] for k in before} == before
    assert out["box_check"]["parse_ok"] is False and "note" in out["box_check"]


@pytest.mark.parametrize("exc", [OSError("gated"), ImportError("no ort"), MemoryError(), ModelMemoryError("short")])
def test_lfm3_unavailable_keeps_todays_count_and_is_not_an_error(exc: BaseException) -> None:
    before = _gd(2)
    out = _run(_gd(2), _Counter(_THREE, fail=exc))
    assert {k: out[k] for k in before} == before
    assert "skipped" in out["box_check"]


def test_no_box_counter_changes_nothing() -> None:
    before = _gd(2)
    assert _run(_gd(2), None) == before


def test_finish_count_runs_c1_only_when_asked() -> None:
    """`count_image` (the `query_image` cross-check) calls `finish_count` without `box_count`: C1 was not measured
    inside `query_image`, so it stays on today's path."""
    for box_count, asked in ((False, 0), (True, 1)):
        counter = _Counter(_THREE)
        app = SimpleNamespace(box_counter=counter, answerer=None)
        result = {**_gd(1), "detector": "florence2"}
        finish_count(
            app, _IMAGE, "cat", result, threshold=COUNT_BOX_THRESHOLD, adaptive_threshold=True, box_count=box_count
        )
        assert counter.asked == asked
        assert result["count"] == (3 if box_count else 1)


def test_count_image_never_calls_lfm3(monkeypatch: pytest.MonkeyPatch) -> None:
    from fusion_vision_mcp import analysis

    monkeypatch.setattr(analysis, "execute_detection", lambda *a, **k: [{**_gd(2), "detector": "florence2"}])
    counter = _Counter(_THREE)
    out = count_image(SimpleNamespace(box_counter=counter, answerer=None), _IMAGE, "cat")
    assert counter.asked == 0 and out["count"] == 2


def test_count_reliability_follows_the_path_that_made_the_count() -> None:
    from fusion_vision_mcp.analysis import count_reliability

    photo = count_reliability({"count": 1, "detector": "grounding_dino", "count_basis": "lfm3_boxes"})
    assert (
        photo is not None
        and photo["exact_pct"] == 84.0
        and photo["exact_pct_including_absent"] == 61.8
        and "LFM3" in photo["basis"]
    )
    flat = count_reliability({"count": 5, "detector": "florence2", "count_basis": "lfm3_boxes"})
    assert flat is not None and flat["reported"] == "4+" and "flat-image" in flat["basis"]
    today = count_reliability({"count": 1, "detector": "grounding_dino", "count_basis": "detector"})
    assert today is not None and "LFM3" not in today["basis"]
    assert count_reliability({"count": 2, "detector": "florence2", "count_basis": "detector"}) is None


# ==== count_agreement against the fused count (C2 under C1) =======================================================


class _Lfm25:
    def __init__(self, count: str = "3", presence: str = "yes") -> None:
        self.count, self.presence, self.asked = count, presence, []

    def answer(self, images: list[Any], prompts: list[str], **_: Any) -> list[str]:
        self.asked.append(prompts[0])
        return [self.count if prompts[0].startswith("How many") else self.presence]


def _finish(result: dict[str, Any], counter: Any, lfm25: Any) -> dict[str, Any]:
    app = SimpleNamespace(box_counter=counter, answerer=lfm25)
    finish_count(
        app,
        _IMAGE,
        "cat",
        result,
        threshold=COUNT_BOX_THRESHOLD,
        adaptive_threshold=True,
        agreement=True,
        box_count=True,
    )
    return result


def test_flat_agreement_compares_lfm25_with_the_fused_count() -> None:
    lfm25 = _Lfm25(count="3")
    out = _finish({**_gd(1), "detector": "florence2"}, _Counter(_THREE), lfm25)
    agreement = out["count_agreement"]
    assert out["count"] == 3 and agreement["agree"] is True and agreement["reported_count"] == 3
    assert agreement["exact"] == [{"pct": 94.3, "n": 123}]
    assert sum(p.startswith("How many") for p in lfm25.asked) == 1


def test_flat_disagreement_carries_the_disagree_figure() -> None:
    out = _finish({**_gd(1), "detector": "florence2"}, _Counter(_THREE), _Lfm25(count="2"))
    assert out["count_agreement"]["agree"] is False
    assert out["count_agreement"]["exact"][0]["pct"] == 58.5


def test_flat_agreement_is_omitted_when_lfm3_cannot_load() -> None:
    out = _finish({**_gd(1), "detector": "florence2"}, _Counter(fail=OSError("gated")), _Lfm25())
    assert "count_agreement" not in out and out["count"] == 1


def test_photo_agreement_uses_round_33_against_the_fused_count() -> None:
    result = {**_gd(2), "candidates_below": []}
    out = _finish(result, _Counter(_THREE), _Lfm25(count="three"))
    assert out["count"] == 3 and out["count_agreement"]["agree"] is True
    assert out["count_agreement"]["exact"] == [{"pct": 85.1, "n": 94}]
    assert out["count_agreement"]["exact_including_absent"] == {"pct": 66.7, "n": 120}


def test_photo_falls_back_to_the_detector_comparison_when_lfm3_cannot_load() -> None:
    result = {**_gd(2), "candidates_below": []}
    out = _finish(result, _Counter(fail=ImportError("no ort")), _Lfm25(count="2"))
    assert out["count"] == 2 and out["count_agreement"]["detector_count"] == 2
    assert len(out["count_agreement"]["exact"]) == 2  # one figure per set it was measured on
    # The counts agree on low scores, so P2 asks the crop check; LFM3 is unavailable there too and the count stands.
    assert "skipped" in out["crop_check"]


@pytest.mark.parametrize("detector", ["florence2", "grounding_dino"])
def test_lfm25_count_is_asked_once_and_before_lfm3(detector: str) -> None:
    """When RAM is short, the memory manager releases LFM2.5 to load LFM3. Asking LFM2.5's count afterwards reloaded it
    for one question (seen 2026-11-27), so it is asked first. Same prompt, so the same reply and the same result."""
    calls: list[str] = []

    class _Lfm25Log(_Lfm25):
        def answer(self, images: list[Any], prompts: list[str], **kw: Any) -> list[str]:
            calls.append("lfm25:" + prompts[0].split()[0])
            return super().answer(images, prompts, **kw)

    class _CounterLog(_Counter):
        def box_reply(self, image: Any, target: str) -> dict[str, Any]:
            calls.append("lfm3")
            return super().box_reply(image, target)

    out = _finish({**_gd(1), "detector": detector, "candidates_below": []}, _CounterLog(_THREE), _Lfm25Log(count="3"))
    assert out["count"] == 3 and out["count_agreement"]["agree"] is True
    assert calls.count("lfm25:How") == 1
    assert calls.index("lfm25:How") < calls.index("lfm3")


def test_a_count_of_zero_carries_no_agreement_figure() -> None:
    """The figures were measured on counts of 1 or more; "exact 85%" beside a 0 would describe something else."""
    for lfm25 in ("0", "2"):
        out = _finish({**_gd(1), "detector": "florence2"}, _Counter("[]"), _Lfm25(count=lfm25))
        agreement = out["count_agreement"]
        assert out["count"] == 0 and agreement["agree"] is (lfm25 == "0")
        assert "exact" not in agreement and "exact_including_absent" not in agreement and "note" in agreement


# ==== flat images without Florence-2 ==============================================================================


class _Florence:
    def __init__(self) -> None:
        self.asked = 0

    def detect_objects(self, images: list[Any], name: str, **_: Any) -> list[dict[str, Any]]:
        self.asked += 1
        boxes = [[0, 0, 10, 10], [50, 0, 60, 10]]
        return [{"bboxes": boxes, "points": [[5, 5], [55, 5]], "labels": [name] * 2} for _ in images]


def _count_flat(counter: Any, lfm25: Any, name: str = "cat", **kw: Any) -> tuple[dict[str, Any], _Florence]:
    from fusion_vision_mcp.analysis import count_report
    from fusion_vision_mcp.detection_policy import execute_detection

    florence = _Florence()
    app = SimpleNamespace(box_counter=counter, answerer=lfm25, florence2=florence)
    flat = Image.new("RGB", (1000, 1000), (255, 0, 0))
    result = execute_detection(
        app, [flat], name, backend_preference="auto", drop_group_box=True, flat_detector=kw.get("flat_detector", False)
    )[0]
    count_report(app, flat, name, result)
    return result, florence


def test_a_flat_count_does_not_run_florence2_and_matches_the_count_with_it() -> None:
    out, florence = _count_flat(_Counter(_THREE), _Lfm25(count="3"))
    old, ran = _count_flat(_Counter(_THREE), _Lfm25(count="3"), flat_detector=True)
    assert florence.asked == 0 and ran.asked == 1
    for key in ("count", "bboxes", "points", "labels", "scores", "count_basis", "count_agreement", "count_reliability"):
        assert out[key] == old[key], key
    assert out["count"] == 3 and out["detector"] is None
    assert not {"detector_count", "detector_boxes", "vetoed_boxes"} & set(out)


def test_a_flat_presence_no_is_zero_without_either_counter() -> None:
    counter = _Counter(_THREE)
    out, florence = _count_flat(counter, _Lfm25(count="0", presence="No."))
    assert out["count"] == 0 and out["bboxes"] == [] and out["count_basis"] == "presence_veto"
    assert florence.asked == 0 and counter.asked == 0


def test_lfm3_finding_nothing_on_a_flat_image_is_zero_without_florence2() -> None:
    out, florence = _count_flat(_Counter("[]"), _Lfm25())
    assert out["count"] == 0 and out["count_basis"] == "lfm3_boxes" and florence.asked == 0


@pytest.mark.parametrize(
    "counter", [_Counter("Two cats."), _Counter('[{"bbox_2d": [0, 0]}]'), _Counter(fail=OSError("gone"))]
)
def test_florence2_counts_when_lfm3_cannot(counter: Any) -> None:
    out, florence = _count_flat(counter, _Lfm25(count="2"))
    assert florence.asked == 1 and out["detector"] == "florence2"
    assert out["count"] == 2 == out["detector_count"] == len(out["bboxes"]) and out["count_basis"] == "detector"
    assert ("count_agreement" in out) is (counter.fail is None)


def test_a_flat_count_works_without_lfm25() -> None:
    out, florence = _count_flat(_Counter(_THREE), None)
    assert out["count"] == 3 and florence.asked == 0 and "count_agreement" not in out


def test_a_vague_name_still_runs_florence2() -> None:
    """Its full-frame guard can empty that result, which is a 0 no other step gives."""
    assert _count_flat(_Counter(_THREE), _Lfm25(), name="object")[1].asked == 1
