"""`vqa_confidence`: parity with VisionBench's fitted calibrator, and the features it is fed."""

import json
import math
from pathlib import Path

import pytest

from fusion_vision_mcp import vqa_confidence as vc
from fusion_vision_mcp.constants import VQA_ABSENT_SUFFIX, VQA_OCR_PREFIX

REPLAY = Path(__file__).with_name("vqa_calibrator_replay.json")


def test_replay_matches_sklearn() -> None:
    rows = json.loads(REPLAY.read_text(encoding="utf-8"))
    assert len(rows) == 40
    for r in rows:
        assert vc.probability(r["x"]) == pytest.approx(r["p"], abs=1e-9)


def test_features_order_and_values() -> None:
    cal = vc.calibrator()
    probs = [0.9, 0.5, 0.99]
    x = vc.features("What does the sign say?", f'{VQA_OCR_PREFIX}"STOP"\nq', "STOP", probs)
    assert len(x) == len(cal["features"]) == len(cal["coef"])
    f = dict(zip(cal["features"], x, strict=True))
    assert f["mean_lp"] == pytest.approx(sum(math.log(p) for p in probs) / 3)
    assert f["first_p"] == 0.9
    assert f["min_lp"] == pytest.approx(math.log(0.5))
    assert f["n_tok"] == pytest.approx(math.log1p(3))
    assert (f["ocr"], f["absent"], f["none"]) == (1.0, 0.0, 0.0)
    assert not any(k.startswith("type_") for k in f)
    assert f["kind_text"] == 1.0
    assert sum(v for k, v in f.items() if k.startswith("kind_")) == 1.0


def test_absent_none_and_screen_group() -> None:
    f = dict(
        zip(
            vc.calibrator()["features"],
            vc.features("What is the dog holding?", "q" + VQA_ABSENT_SUFFIX, "There is none.", [0.8]),
            strict=True,
        )
    )
    assert (f["ocr"], f["absent"], f["none"]) == (0.0, 1.0, 1.0)


def test_none_ignored_on_yes_no() -> None:
    f = dict(zip(vc.calibrator()["features"], vc.features("Is it raining?", "q", "No, none.", [0.9]), strict=True))
    assert f["none"] == 0.0


def test_no_status_until_confirmed(monkeypatch: pytest.MonkeyPatch) -> None:
    out = vc.answer_confidence("Is it raining?", "Is it raining?", "No.", [0.99999, 0.99999])
    assert out is not None
    assert vc.calibrator()["confirmed"] is False
    assert "status" not in out
    assert 0.0 <= out["probability"] <= 1.0
    assert "Not yet confirmed" in out["basis"]
    assert vc.answer_confidence("q", "q", "", []) is None
    confirmed = {**vc.calibrator(), "confirmed": True}
    monkeypatch.setattr(vc, "calibrator", lambda: confirmed)
    out = vc.answer_confidence("Is it raining?", "Is it raining?", "No.", [0.99999, 0.99999])
    assert out is not None
    assert out["status"] == (vc.CONFIDENT if out["probability"] >= confirmed["cut"] else vc.UNCERTAIN)
