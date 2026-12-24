"""`query_image`'s `answer_confidence`: a logistic calibrator over signals the answer already has (X1/X2).

VisionBench `x1_vqa_calibrator_v2.py` (2026-12-18): fitted on the 1,834 graded answers of rounds 31 and 32; inputs are
the answer's token probabilities (mean log-prob, first-token probability, smallest token probability, length), the
question kind, whether the prompt carried the OCR reading or the absent hint, and a "there is none" answer. Out of
fold the probabilities track the truth (0.9-1.0: right 94.9%; 0.8-0.9: 85.5%). The `confident` cut (0.933 there) is
**confirmed on round 34** (`x1_vqa_confirm_r34.py`, 916 unseen questions: 21.2% confident, right 95.4%, Wilson 91.4
to 97.5; the rest 79.4%), so `status` is reported (`confirmed` true in the data file, the user's decision, 2026-12-18). v1 used CLIP's image type as well; it added 11% time and no ranking, so it was
dropped. The weights are `data/vqa_calibrator.json`; `tests/test_vqa_confidence.py` replays 40 of its probabilities.
Pure Python, safe on the eager (torch-free) import path. Changing a feature, the weights or the cut needs a fresh round.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from functools import cache
from importlib.resources import files
from typing import Any, Final

from . import question
from .constants import QUERY_NONE_ANSWER_PATTERN, VQA_ABSENT_SUFFIX, VQA_OCR_PREFIX

_NONE_RE: Final = re.compile(QUERY_NONE_ANSWER_PATTERN)

#: The `answer_confidence.status` values.
CONFIDENT: Final = "confident"
UNCERTAIN: Final = "uncertain"


@cache
def calibrator() -> dict[str, Any]:
    """The exported weights, cut and test figures."""
    data: dict[str, Any] = json.loads(
        files("fusion_vision_mcp").joinpath("data/vqa_calibrator.json").read_text("utf-8")
    )
    return data


def features(question_text: str, prompt: str, answer: str, probs: list[float]) -> list[float]:
    """The calibrator's inputs, in `calibrator()["features"]` order (VisionBench `x1_vqa_calibrator_v2._x`)."""
    cal = calibrator()
    lps = [math.log(max(p, 1e-12)) for p in probs]
    kind = question.question_kind(question_text)
    x = [
        sum(lps) / len(lps),
        probs[0],
        min(lps),
        math.log1p(len(lps)),
        float(prompt.startswith(VQA_OCR_PREFIX)),
        float(VQA_ABSENT_SUFFIX in prompt),
        float(kind != "yes_no" and bool(_NONE_RE.search(answer.lower()))),
    ]
    x += [float(kind == k) for k in cal["kinds"]]
    return x


def probability(x: list[float]) -> float:
    """The calibrated probability that the answer is right, from `features`."""
    cal = calibrator()
    z = cal["intercept"] + sum(
        c * (v - m) / s for c, v, m, s in zip(cal["coef"], x, cal["mean"], cal["scale"], strict=True)
    )
    return 1.0 / (1.0 + math.exp(-z))


def answer_confidence(question_text: str, prompt: str, answer: str, probs: list[float]) -> dict[str, Any] | None:
    """`answer_confidence` for one LFM2.5-VL answer, or None when there are no token probabilities (an empty reply)."""
    if not probs:
        return None
    cal = calibrator()
    p = probability(features(question_text, prompt, answer, probs))
    out: dict[str, Any] = {"probability": round(p, 3)}
    if cal.get("confirmed"):
        out["status"] = CONFIDENT if p >= cal["cut"] else UNCERTAIN
    out["basis"] = (
        "Calibrated chance that this answer is right. On 916 unseen questions the 21% marked confident were right "
        "95.4%, the rest 79.4%."
    )
    return out


def answer_confidences(
    question_text: str, answers: Sequence[str], signals: Sequence[dict[str, Any]]
) -> list[dict[str, Any] | None]:
    """`answer_confidence` per answer from `vqa_answers(signals=...)`'s records, or all None when there are none
    (Moondream2 answered). Shared by `query_image` and `batch_analyze_images`' "query"."""
    if not signals:
        return [None] * len(answers)
    return [
        answer_confidence(question_text, sig["prompt"], a, sig["probs"])
        for sig, a in zip(signals, answers, strict=True)
    ]
