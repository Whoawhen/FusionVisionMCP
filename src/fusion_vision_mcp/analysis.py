"""Cross-checks, measurements and enrichment shared by the tools.

Split out of the package entry point, which had grown past 1,900 lines with the tool
definitions and these helpers interleaved. Nothing here registers an MCP tool; each
function is called by one and takes the already-resolved `AppContext`.

Like `protocols`, this module is on the package's eager import path and must stay
torch-free -- take constants from `constants`, never from a model wrapper.
"""

import difflib
import logging
import math
import re
from collections.abc import Sequence
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray
from PIL import ImageFilter
from PIL.Image import Image, Transpose

from fusion_vision_mcp import geometry, layout, question
from fusion_vision_mcp.constants import (
    BUSY_BACKGROUND_QUESTION,
    CAPTION_IMAGE_TYPES,
    CAPTION_TEXT_WORDS,
    CLASSIFY_MAX_LABELS,
    CLASSIFY_TEMPLATE,
    COUNT_AGREEMENT_BASIS,
    COUNT_AGREEMENT_EXACT,
    COUNT_AGREEMENT_FUSED,
    COUNT_AGREEMENT_FUSED_ALL,
    COUNT_AGREEMENT_FUSED_BASIS,
    COUNT_AGREEMENT_ZERO_NOTE,
    COUNT_BOX_THRESHOLD,
    COUNT_CHECK_COUNT,
    COUNT_CHECK_PRESENCE,
    COUNT_CHECK_WEAK,
    COUNT_CROP_CHECK_CLIP_PROMPTS,
    COUNT_P2_SCORE_TRIGGER,
    COUNT_PRESENCE_NOTE,
    COUNT_RANGE_FLOOR,
    COUNT_RANGE_VETO,
    COUNT_RELIABILITY_BASIS,
    COUNT_RELIABILITY_BY_REPORTED,
    COUNT_RELIABILITY_LFM3,
    COUNT_RELIABILITY_LFM3_ALL,
    COUNT_RELIABILITY_LFM3_BASIS,
    CROWD_RANGE_RUN_UPPER,
    CROWD_RANGE_SAM3_FLOOR,
    CROWD_RANGE_SHOW,
    CUTOUT_MAX,
    DEEP_CROPS,
    DEEP_CROPS_TEXT,
    DEEP_TEXT_WORDS,
    DEFECT_FLAGGED,
    DEFECT_NOT_FLAGGED,
    DEFECT_PROBE_BASIS,
    DEFECT_PROBE_CATCH_PCT,
    DEFECT_PROBE_CLEAN_LEFT_PCT,
    DEFECT_PROBE_N_CLEAN,
    DEFECT_PROBE_N_DEFECTIVE,
    DEPTH_CLOSENESS_PERCENTILES,
    DEPTH_NOTE,
    DEPTH_RELIABILITY,
    DETECT_BOX_THRESHOLD,
    DETECT_TOP_BOX_BASIS,
    DETECT_TOP_BOX_PCT,
    LOCATE_BOX_THRESHOLD,
    MAIN_SUBJECT_QUESTION,
    OCR_ASCII_MAP,
    OCR_LFM_MAX_NEW_TOKENS,
    OCR_LFM_MIN_CHARS,
    OCR_LFM_NO_TEXT,
    OCR_LFM_PROMPT,
    OCR_RESPELL_ALIKE,
    OCR_RESPELL_OVERLAP,
    OCR_SECOND_MIN_CONFIDENCE,
    OCR_SHARPEN_MIN_CHARS,
    OCR_SHARPEN_PERCENT,
    OCR_SHARPEN_RADIUS,
    OCR_STRAY_MIN_CHARS,
    QUERY_KIND_RELIABILITY,
    QUERY_KIND_REPORTED,
    QUERY_NONE_ANSWER_BASIS,
    QUERY_NONE_ANSWER_N,
    QUERY_NONE_ANSWER_PATTERN,
    QUERY_NONE_ANSWER_PCT,
    QUERY_NONE_ANSWER_RIGHT,
    SEGMENT_RELIABILITY,
    SEGMENT_RELIABILITY_BASIS,
    SEGMENT_RELIABILITY_N,
    VERIFY_OBJECTS_FLAT_NOTE,
    VERIFY_OBJECTS_NOTE,
    VERIFY_OBJECTS_UNAVAILABLE_NOTE,
    VERIFY_PRESENCE_FIGURES,
    VERIFY_PRESENCE_NO,
    VQA_ABSENT_SUFFIX,
    VQA_AGREE_COVER,
    VQA_ANCHOR_QUOTES,
    VQA_ANCHOR_STOPWORDS,
    VQA_COUNT_QUESTION,
    VQA_OCR_CJK_NOISE_CHARS,
    VQA_OCR_CJK_ONLY,
    VQA_OCR_CJK_QUESTION,
    VQA_OCR_PREFIX,
    VQA_OCR_SINGLE_CHAR_QUESTION,
    VQA_OCR_WINDOW_AFTER,
    VQA_OCR_WINDOW_BEFORE,
    VQA_OCR_WINDOWS,
    VQA_OCR_WORDS,
    VQA_PRESENCE_CHECK,
    VQA_PRESENCE_CHECK_TOKENS,
    VQA_TEXT_QUESTION,
    VQA_TEXT_SUFFIX,
    VQA_WH_QUESTION,
    CaptionLevel,
)
from fusion_vision_mcp.cutouts import CUTOUT_FORMAT
from fusion_vision_mcp.detection_policy import execute_detection
from fusion_vision_mcp.images import crop_region
from fusion_vision_mcp.install_advice import install_advice
from fusion_vision_mcp.lfm3_boxes import fuse_count, parse_norm_boxes
from fusion_vision_mcp.masks import MASK_FORMAT, rle_encode
from fusion_vision_mcp.memory import MODEL_UNAVAILABLE
from fusion_vision_mcp.protocols import Answerer, AppContext, InstanceDetector, LineReader, Processor
from fusion_vision_mcp.second_reader import same_text
from fusion_vision_mcp.textmatch import repair_replacement_chars
from fusion_vision_mcp.vqa_confidence import answer_confidences

#: Ceiling on objects compared in one `spatial_relations` call. Relations grow as
#: n(n-1)/2, so an over-broad detection could otherwise return a huge payload.
_MAX_RELATED_OBJECTS: Final[int] = 12

logger = logging.getLogger(__name__)


#: Only a single detection triggers the silhouette check -- that is precisely the
#: answer `count_objects` documents as "could not separate them", so the segmentation
#: buys information where there currently is none. Any healthy count skips it, which
#: is what keeps SAM2 unloaded for sessions that never hit the collapse case.
_COLLAPSE_SUSPECT_COUNT: Final[int] = 1

#: A box smaller than this share of the frame is one small object, not a merged group.
_MIN_VERIFY_BOX_AREA: Final[float] = 0.01


def _add_silhouette(app: AppContext, image: Image, result: dict[str, Any]) -> None:
    """Attach a geometric second opinion when the detector collapsed to one region.

    Segments that single region and measures its outline, adding the result under
    `silhouette` without touching `count`. The two numbers are produced by different
    methods and the tool deliberately reports both rather than reconciling them.
    """
    if result.get("count") != _COLLAPSE_SUSPECT_COUNT or not result.get("bboxes"):
        return

    box = [int(v) for v in result["bboxes"][0]]
    width, height = max(box[2] - box[0], 0), max(box[3] - box[1], 0)
    if not image.width or not image.height:
        return
    if width * height < _MIN_VERIFY_BOX_AREA * image.width * image.height:
        return

    masks = app.segmenter.segment(image, [box])
    if not masks:
        return
    result["silhouette"] = {"box": box, **geometry.count_lobes(masks[0])}


def _region_label_consensus(processor: Processor, image: Image, object_name: str) -> int:
    """Second-opinion count: how many `dense_region_caption` labels match the object.

    Florence-2's dense region captioner emits a label per salient region ("a red car",
    "a person", "a yellow flower"). Tallying labels that contain the object name is an
    independent estimate of the instance count -- it comes from a different head than
    Grounding DINO, so agreement between the two is real evidence and disagreement is
    a visible warning. Returns 0 when the captioner finds nothing matching.
    """
    regions = processor.dense_region_caption([image])[0]
    needle = object_name.strip().lower()
    count = 0
    for label in regions.get("labels", []):
        if needle and needle in str(label).lower():
            count += 1
    return count


#: A silhouette split into several lobes counts as a collapse only when that reading held
#: over at least this share of the distance-transform level sweep (`distance_support`).
_MIN_SPLIT_SUPPORT: Final[float] = 0.5


def _separability(result: dict[str, Any]) -> str:
    """Surfaces whether the reported `count` is a real tally or a structural collapse.

    **No tool reports this since 2026-12-24**: on the cached C4 rows (`absent_c4_rows.jsonl`) "no" was wrong for 17 of 23
    counts and "yes" also covered 31 of 68 non-zero counts of absent objects. `silhouette` still carries the measurement.
    Kept because VisionBench's `wave1_cnt2_screen.py` and `florence_bf16_global.py` import it.

    ``"yes"`` -- the detector separated the instances (count > 1), or a single region
    whose silhouette both estimators (by_distance and the rosette-specific by_radial)
    agree is one lobe.
    ``"no"`` -- the detector collapsed while the silhouette's evidence indicates
    multiple lobes, or both estimators agree the count is > 1.
    ``"unknown"`` -- no silhouette check available, bad data (shattered/clipped), or
    the estimators disagree on a genuinely ambiguous shape with no strong signal either
    way (neither found multiple lobes).
    """
    count = result.get("count")
    if count is None:
        return "unknown"
    if count > 1:
        return "yes"
    # count == 1: only a silhouette block can tell a real singleton from a collapse.
    silhouette = result.get("silhouette")
    if not silhouette:
        return "unknown"
    if silhouette.get("shattered") or silhouette.get("clipped"):
        return "unknown"

    by_distance: int | None = silhouette.get("lobes")  # alias set by count_lobes
    by_radial: int = silhouette.get("by_radial") or 0  # rosette estimator, 0 = not measured
    agreement: bool = bool(silhouette.get("agreement"))

    if by_distance is None:
        return "unknown"

    # by_radial == 0: the rosette estimator was not applicable (not a rosette shape),
    # so by_distance is the only signal the geometry module can provide.
    if by_radial <= 0:
        if by_distance <= 1:
            return "yes"
        # A split that held over only a sliver of the level sweep is a narrow point in
        # one outline -- a person's neck, a bird's wing -- not evidence of a collapse. On
        # the COCO holdout (2026-10-03) every "no" from this path was a true singleton
        # (8 of 8, support 0.08-0.24), while the real collapses all came through the
        # rosette path below. Weak evidence says neither yes nor no.
        support = silhouette.get("distance_support")
        if isinstance(support, (int, float)) and not math.isnan(support) and support < _MIN_SPLIT_SUPPORT:
            return "unknown"
        return "no"

    # by_radial > 0: the rosette estimator was applicable. Agreement is the key signal.
    if agreement:
        # Both estimators agree — the agreed count is trustworthy.
        return "yes" if by_distance <= 1 else "no"

    # Disagreement between the two estimators.
    # by_radial > 1 with by_distance == 1 is the canonical rosette collapse:
    # the distance estimator found no saddle (overlapping petals form one blob),
    # while the radial estimator caught the angular notch pattern (lobes < convex hull).
    # The documented flower case: by_distance=1, by_radial=8 → "no".
    if by_radial > 1:
        return "no"
    return "unknown"


# `_vqa_consistency`'s agreement rule (since 2026-11-02; VisionBench `vqa_consistency_rule.agree`, fitted on round 23's
# LFM control answers and confirmed once on round 29, Gate V5). The old rule (exact match or containment, and "both
# answers a default token" as low) flagged 36% of LFM's answers with almost no signal: the control replies in a word
# or two, and agreed defaults ("Yes" / "Yes", "None" / "None") are LFM's most accurate answers.
_JUDGMENT_Q: Final = re.compile(
    r"\b(?:anything|something)\s+(?:wrong|off|unusual)\b|\bwhat\s+is\s+wrong\b|"
    r"\bany\s+(?:defects?|errors?|anomal\w*|artifacts?|problems?|issues?|mistakes?)\b",
    re.IGNORECASE,
)
_POLAR_Q: Final = re.compile(
    r"^\s*(?:is|are|was|were|do|does|did|has|have|had|can|could|will|would|should)\b", re.IGNORECASE
)
_HOW_MANY_Q: Final = re.compile(r"^\s*how\s+many\b", re.IGNORECASE)
_ABSENT: Final = re.compile(
    r"\b(?:none|nothing|no\s+(?:visible\s+)?(?:text|\w+\s+)?(?:is|are)\s+(?:visible|shown|present)|"
    r"there\s+(?:is|are)\s+no|i\s+(?:do\s+not|don't|cannot|can't)\s+see|not\s+(?:visible|present|shown|depicted|mentioned|"
    r"present|apparent|readable|legible)|(?:does|do)\s*n[o']t\s+(?:appear|show|contain|depict|include)|no\s+such|"
    r"cannot\s+be\s+(?:seen|determined|read)|isn't\s+any|aren't\s+any|no\s+\w+\s+(?:in|on)\s+(?:the|this)\s+image)\b",
    re.IGNORECASE,
)
_NUMBER_WORDS: Final = {
    w: i
    for i, w in enumerate(
        ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
    )
}
_AGREE_STOP: Final = frozenset(
    ["a", "an", "the", "is", "are", "was", "were", "of", "in", "on", "to", "and", "it", "this", "image", "picture",
     "photo", "there", "that", "with", "at", "its", "be", "by", "as", "for", "from", "shown", "visible", "appears",
     "appear", "seems", "can", "see"]
)  # fmt: skip


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _AGREE_STOP}


def _polarity(text: str) -> str | None:
    """ "yes" or "no" when exactly one of them is in the first three words."""
    head = re.findall(r"[a-z]+", text.lower())[:3]
    yes, no = "yes" in head, "no" in head
    return "yes" if yes and not no else "no" if no and not yes else None


def _answer_number(text: str) -> int | None:
    for w in re.findall(r"[a-z]+|\d+", text.lower()):
        if w.isdigit():
            return int(w)
        if w in _NUMBER_WORDS:
            return _NUMBER_WORDS[w]
    return None


def _answers_agree(question: str, answer: str, control: str) -> bool:
    """Whether two answers to the same question agree, compared by the question's kind; the first rule that applies
    decides. An open-ended judgment question both answer with "none" is Moondream2's flat-default trap and counts as
    disagreement."""
    absent_a, absent_c = bool(_ABSENT.search(answer)), bool(_ABSENT.search(control))
    if _JUDGMENT_Q.search(question) and absent_a and absent_c:
        return False
    if _POLAR_Q.search(question):
        pa, pc = _polarity(answer), _polarity(control)
        if pa and pc:
            return pa == pc
    if _HOW_MANY_Q.search(question):
        na, nc = _answer_number(answer), _answer_number(control)
        if (absent_a and nc in (None, 0)) or (absent_c and na in (None, 0)):
            na, nc = na or 0, nc or 0
        if na is not None and nc is not None:
            return na == nc
    if absent_a != absent_c:
        return False
    if absent_a:
        return True
    wa, wc = _content_words(answer), _content_words(control)
    short, long_ = (wa, wc) if len(wa) <= len(wc) else (wc, wa)
    if not short:
        return True
    return len(short & long_) / len(short) >= VQA_AGREE_COVER


def _vqa_consistency(answer: str, control_answer: str, question: str = "") -> dict[str, Any]:
    """Compares an answer to its control-question answer; `confidence` is `"low"` when they disagree.

    Agreement is judged by the question's kind (`_answers_agree`): a yes/no question by the answers' polarity, a
    "how many" by their numbers, one answer saying the thing is absent and the other not as disagreement, otherwise
    by shared content words (VQA_AGREE_COVER). On round 29 (Gate V5's 917 questions, re-measured 2026-12-02 once a text
    lookup's control got the OCR reading: VisionBench `wave0a_consistency_ocr_control.py`) it flagged 8.7% of answers,
    stayed quiet on 96.7% of right ones and caught 30.8% of wrong ones; a flagged answer was wrong 4.65x as often as an
    unflagged one (12.1% / 92.5% / 30.8% / 3.2x before the fix).
    On a question about an object that is not there its flag carried no signal (0.84x).
    """
    consistent = _answers_agree(question, answer, control_answer)
    return {
        "answer": answer,
        "control_answer": control_answer,
        "consistent": consistent,
        "confidence": "normal" if consistent else "low",
    }


def _first_int(text: str) -> int | None:
    """First integer appearing in a string, or None (Moondream may answer in prose)."""
    match = re.search(r"-?\d+", text)
    return int(match.group(0)) if match else None


def _vqa_cross_check(app: AppContext, image: Image, question_text: str) -> dict[str, Any] | None:
    """Route an unreliable VQA answer to the measurement that answers it.

    Classifies the question's wording and, when a measurable category applies and
    the object names can be parsed from that wording, runs the matching tool's
    underlying measurement and returns its result:

    - ``spatial`` -> ``spatial_relations`` (detect + segment both objects, measure
      their relation -- contact, gap, containment).
    - ``count`` -> ``count_objects`` (detect + count, with a separability flag).
    - ``ocr`` -> ``ocr`` (verbatim transcription, a second opinion from a different
      Florence-2 head).

    Returns None -- meaning "omit the cross-check" -- when no measurable category
    applies or the names can't be parsed to the required arity. It never guesses an
    object name, so a low-confidence "describe the mood" (no measurement) produces
    no cross-check rather than a fabricated one.
    """
    category = question.classify(question_text)
    if category is None:
        return None
    names = question.names_for(category, question_text)
    if names is None:
        return None

    if category == question.SPATIAL:
        return _spatial_measurement(app, image, cast(list[str], names))
    if category == question.COUNT:
        result = count_image(app, image, names[0])
        return {
            "tool": "count_objects",
            "object": names[0],
            "count": result.get("count"),
        }
    if category == question.OCR:
        return {"tool": "ocr", "text": ocr_pages(app, [image], ascii_map=True)[0]["text"]}
    if category == question.SIZE:
        return _size_measurement(app, image, names[0], question_text)
    return None


def _box_area(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _size_measurement(app: AppContext, image: Image, object_name: str, question_text: str) -> dict[str, Any] | None:
    """Resolve a "which is largest/smallest <name>" judgment by comparing detected boxes.

    Detects every instance of the named object and picks the extremum by bounding-box
    area -- a measurement, not a guess. Returns None (omit the cross-check) when
    nothing was detected, the same "never guess" rule the other categories follow.
    """
    # Mirrors `detect_objects`: SAM 3 on photos, at its threshold.
    detected = execute_detection(
        app,
        [image],
        object_name,
        backend_preference="auto",
        threshold=DETECT_BOX_THRESHOLD,
        adaptive_threshold=False,
        locate=True,
    )[0]
    bboxes = detected.get("bboxes") or []
    if not bboxes:
        return None

    want_smallest = "smallest" in question_text.lower()
    best_index = (min if want_smallest else max)(range(len(bboxes)), key=lambda i: _box_area(bboxes[i]))
    scores = detected.get("scores")

    return {
        "tool": "detect_objects",
        "object": object_name,
        "extremum": "smallest" if want_smallest else "largest",
        "box": [int(v) for v in bboxes[best_index]],
        "area": _box_area(bboxes[best_index]),
        "instances_compared": len(bboxes),
        "score": scores[best_index] if scores else None,
    }


def _clip_pixel_box(box: Sequence[float], width: int, height: int) -> list[int]:
    """A caller's pixel box as int pixels, clipped to the image and grown to whole pixels (`segment`, `spatial_relations`)."""
    return [
        max(0, math.floor(box[0])),
        max(0, math.floor(box[1])),
        min(width, math.ceil(box[2])),
        min(height, math.ceil(box[3])),
    ]


def locate_related(
    app: AppContext, image: Image, names: Sequence[str], boxes: Sequence[Sequence[float] | None] | None = None
) -> dict[str, Any]:
    """`spatial_relations`' locating step, shared with `query_image`'s spatial cross-check (`_spatial_measurement`).

    Each name, in order, up to `_MAX_RELATED_OBJECTS` located: Grounding DINO through `execute_detection` (its
    generic-name guard included), the best-scoring box kept. Returns `located` (`{id, label, box, box_norm, score}`),
    `not_found` (names with no box) and `truncated` (names never asked because the ceiling was reached). The cross-check
    used to call the detector directly, without the guard or the adaptive threshold (Output_And_Ingestion_Plan step 10).

    `boxes`, index-aligned with `names` and already checked by the tool, says which instance is meant: a name with a box
    is not located, and carries `box_source: "caller"` and a null score. None entries are located as usual.
    """
    located: list[dict[str, Any]] = []
    not_found: list[str] = []
    truncated: list[str] = []
    for call_index, object_name in enumerate(names):
        if len(located) >= _MAX_RELATED_OBJECTS:
            truncated = list(names[call_index:])
            break
        supplied = boxes[call_index] if boxes is not None else None
        if supplied is not None:
            box = _clip_pixel_box(supplied, image.width, image.height)
            located.append(
                {
                    "id": f"{object_name}#{call_index}",
                    "label": object_name,
                    "box": box,
                    "box_norm": _norm_boxes([box], image.width, image.height)[0],
                    "score": None,
                    "box_source": "caller",
                }
            )
            continue
        detected = execute_detection(app, [image], object_name, backend_preference="grounding_dino")[0]
        if not detected["bboxes"]:
            not_found.append(object_name)
            continue
        scores = detected.get("scores")
        best = max(range(len(detected["bboxes"])), key=lambda i: scores[i]) if scores else 0
        box = [int(v) for v in detected["bboxes"][best]]
        located.append(
            {
                "id": f"{object_name}#{call_index}",
                "label": object_name,
                "box": box,
                "box_norm": _norm_boxes([box], image.width, image.height)[0],
                "score": round(float(scores[best]), 4) if scores else None,
            }
        )
    return {"located": located, "not_found": not_found, "truncated": truncated}


#: Two located names at or above this IoU landed on one region.
_SAME_BOX_IOU: Final[float] = 0.9


def same_box(a: Sequence[float], b: Sequence[float]) -> bool:
    """Whether two names' boxes are the same region (Grounding DINO boxes something for most absent names, often the
    object another name already matched: a "zebra" on the flower photo is the flower, at score 0.68). Nothing is dropped."""
    return geometry.box_iou(a, b) >= _SAME_BOX_IOU


def _spatial_measurement(app: AppContext, image: Image, names: list[str]) -> dict[str, Any] | None:
    """Detect and segment two named objects and measure their relation.

    ``spatial_relations``' own locating step (`locate_related`) for the two-object case, then
    ``geometry.relation`` between the two masks. Returns None when fewer than two objects could be located, so the
    cross-check is omitted rather than reporting a half-measurement.
    """
    located = locate_related(app, image, names)["located"]
    if len(located) < 2:
        return None

    masks = app.segmenter.segment(image, [obj["box"] for obj in located])
    return {
        "tool": "spatial_relations",
        "objects": [obj["label"] for obj in located],
        **({"same_box": True} if same_box(located[0]["box"], located[1]["box"]) else {}),
        "relation": geometry.relation(masks[0], masks[1]),
    }


def _enrich_aesthetics(app: AppContext, image: Image, result: dict[str, Any], style: dict[str, Any] | None) -> None:
    """
    Adds `technical_quality` and, only when the medium was classified, `photographic_aesthetic_applicable`: whether
    the score is being read in the medium it was trained on. Modifies `result` in place.
    """
    if style is not None:
        # Both photographic prompts ("a photograph", "a digital photograph") are that medium.
        result["photographic_aesthetic_applicable"] = style.get("style") in ("photograph", "digital photograph")

    if app.iqa is not None:
        try:
            iqa_res = app.iqa.score(image)
            result["technical_quality"] = iqa_res.get("technical_quality")
        except Exception as exc:
            # Report the failure rather than omitting the field: an absent key is
            # indistinguishable from "IQA not configured", which hides a broken backend.
            logger.warning("Technical IQA scoring failed", exc_info=True)
            result["technical_quality_error"] = install_advice(exc) or str(exc)


#: Below this absolute delta, two scores are a tie (noise, not a preference).
_COMPARE_TIE: Final[float] = 0.05


def _attach_annotated_images(
    images: list[Image], results: list[dict[str, Any]], fallback_label: str = "", *, top_first: bool = False
) -> None:
    """Render boxes onto each image and record the path on its result, in place.

    `fallback_label` names the detections when the backend returned none -- counting
    reports a tally without per-box labels, so the boxes would otherwise be unlabelled.
    `top_first` (`detect_objects`) draws the first box apart from the candidates. A result with no box gets
    `annotated_image_path: None`, so the key is always there when it was asked for (Output_And_Ingestion_Plan step 16).
    """
    from fusion_vision_mcp.annotator import save_annotated_image

    for img, res in zip(images, results, strict=False):
        boxes = res.get("bboxes")
        if not boxes:
            res["annotated_image_path"] = None
            continue
        labels = res.get("labels")
        if not labels and fallback_label:
            labels = [f"{fallback_label} {i + 1}" for i in range(len(boxes))]
        scores = res.get("scores")
        res["annotated_image_path"] = save_annotated_image(
            img, boxes, labels, scores if isinstance(scores, list) else None, top_first=top_first
        )


def _aesthetic_comparison(
    app: AppContext, images: list[Image], ref_images: list[Image], style_context: bool
) -> list[dict[str, Any]]:
    """Score an image against a reference and report the relative preference.

    The predictor's documented valid use is like-with-like comparison, so this
    routes the caller to a calibrated relative answer instead of a single
    bias-affected absolute number. Each image page is compared to the first page of
    the reference. With ``style_context``, both media are classified and a
    ``cross_medium_warning`` is added when they differ (cross-medium comparison is
    out of calibrated scope). The absolute scores are not recalibrated.
    """
    img_styles: Sequence[dict[str, Any] | None]
    ref_style: dict[str, Any] | None
    if style_context:
        img_scores, img_styles = app.aesthetic.score_and_classify(images)
        ref_scores, ref_styles = app.aesthetic.score_and_classify(ref_images)
        ref_score, ref_style = ref_scores[0], ref_styles[0]
    else:
        img_scores = app.aesthetic.score(images)
        ref_score = app.aesthetic.score(ref_images)[0]
        img_styles = [None] * len(images)
        ref_style = None

    _enrich_aesthetics(app, ref_images[0], ref_score, ref_style)

    # The reference's style is the same for every page, so stamp it once here rather
    # than re-applying it per iteration below.
    if style_context and ref_style is not None:
        ref_score["style"] = ref_style["style"]
        ref_score["style_distribution"] = ref_style["distribution"]

    out: list[dict[str, Any]] = []
    for image, img, ist in zip(images, img_scores, img_styles, strict=True):
        _enrich_aesthetics(app, image, img, ist)
        delta = round(img["score"] - ref_score["score"], 4)
        if delta > _COMPARE_TIE:
            preferred = "image"
        elif delta < -_COMPARE_TIE:
            preferred = "reference"
        else:
            preferred = "tie"

        entry: dict[str, Any] = {
            "image": img,
            # A copy per entry: a shared dict would let a consumer mutating one
            # page's reference silently rewrite every other page's.
            "reference": dict(ref_score),
            "delta": delta,
            "preferred": preferred,
        }
        if style_context and ist is not None and ref_style is not None:
            img["style"] = ist["style"]
            img["style_distribution"] = ist["distribution"]
            if ist["style"] != ref_style["style"]:
                entry["cross_medium_warning"] = (
                    "the image and reference are different media; the score is calibrated "
                    "for like-with-like comparison, so this delta is out of scope"
                )
        out.append(entry)
    return out


def _inside_share(a: Sequence[float], b: Sequence[float]) -> float:
    """Share of box a's area that lies inside box b."""
    area = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    if area <= 0:
        return 0.0
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / area


def drop_nested(result: dict[str, Any]) -> dict[str, Any]:
    """`result` without boxes that are a part or a duplicate of another counted box (`geometry.nested_indices`).

    Applied to every count, both paths, before `possibly_more`; `nested_boxes_dropped` says how many went.
    """
    bboxes = result.get("bboxes") or []
    drop = geometry.nested_indices(bboxes, result.get("scores"))
    keep = [i for i in range(len(bboxes)) if i not in drop]
    for field in ("bboxes", "points", "labels", "scores"):
        if isinstance(result.get(field), list) and len(result[field]) == len(bboxes):
            result[field] = [result[field][i] for i in keep]
    if bboxes:
        result["count"] = len(keep)
    result["nested_boxes_dropped"] = len(drop)
    return result


def distinct_candidates(
    counted: Sequence[Sequence[float]], candidates: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The candidates `possibly_more` accepts, in order: each neither on (IoU) nor inside a counted or accepted box."""
    kept = [list(b) for b in counted]
    accepted = []
    for c in candidates:
        box = list(c["box"])
        if all(geometry.box_iou(box, k) < COUNT_RANGE_VETO and _inside_share(box, k) < COUNT_RANGE_VETO for k in kept):
            kept.append(box)
            accepted.append(c)
    return accepted


def possibly_more(counted: Sequence[Sequence[float]], candidates: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """How many more instances the boxes just under the count threshold could add, as a hedged hint.

    Candidates come highest score first; each is accepted unless it overlaps (IoU) or sits inside a
    counted or already-accepted box at `COUNT_RANGE_VETO` or more, so a duplicate box or a part of
    an object is not read as another instance. `count` itself is never changed.
    """
    extra = len(distinct_candidates(counted, candidates))
    return {
        "upper": len(counted) + extra,
        "extra_candidates": extra,
        "reliability": (
            "a hint, not a tally: on 953 photo counts, when upper > count the true count was "
            "higher than count 38-58% of the time; when upper == count it was too low only 7-14% of "
            "the time (it can still be too high). Measured at the default threshold"
        ),
    }


def crowd_range(
    app: AppContext, image: Image, object_name: str, count: int, *, sam3_count: int | None = None
) -> dict[str, Any] | None:
    """`[low, high]` from Grounding DINO's `count` (runs low on crowds) and SAM 3's (runs high), as a hedged hint.

    None when neither reaches `CROWD_RANGE_SHOW`, or when SAM 3 is not available (gated on Hugging Face).
    `sam3_count`, when the caller already knows SAM 3's count at `CROWD_RANGE_SAM3_FLOOR` for this image and name,
    stands in for the call (`verify_presence`: SAM 3 boxed nothing at the lower `LOCATE_BOX_THRESHOLD`, so it boxes
    nothing at 0.3 either, since the floor, NMS and envelope filter are monotone in the floor).
    """
    locator = getattr(app, "locator", None)
    if locator is None:
        return None
    if sam3_count is None:
        try:
            sam3_count = int(locator.detect_objects([image], object_name, threshold=CROWD_RANGE_SAM3_FLOOR)[0]["count"])
        except MODEL_UNAVAILABLE as exc:
            logger.warning(f"SAM 3 unavailable ({exc}); count_objects has no crowd_range")
            return None
    low, high = min(count, sam3_count), max(count, sam3_count)
    if high < CROWD_RANGE_SHOW:
        return None
    return {
        "low": low,
        "high": high,
        "sam3_count": sam3_count,
        "reliability": (
            "a hint, not a tally: with SAM 3 run only when possibly_more.upper >= 3, the true count lay "
            "inside [low, high] on about 80% of crowds (80.4% of 92 fresh photos of 4-30 objects, "
            "80.6% of 72 more; possibly_more's range: 65.2%); count itself tends to run low on "
            "crowds and sam3_count high"
        ),
    }


_COUNT_WORDS: Final[dict[str, int]] = {w: i for i, w in enumerate([
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
])}  # fmt: skip


def _reply_count(reply: str) -> int | None:
    """The gate's reading of a count reply: the first digits, else the first number word ("no"/"none" are 0)."""
    match = re.search(r"\d+", reply)
    if match:
        return int(match.group())
    for word in re.findall(r"[a-z]+", reply.lower()):
        if word in _COUNT_WORDS:
            return _COUNT_WORDS[word]
        if word in ("no", "none"):
            return 0
    return None


def _reply_word(reply: str) -> str:
    """The first word of a yes/no reply, lower-cased with punctuation removed."""
    words = re.sub(r"[^a-z ]", "", reply.strip().lower()).split()
    return words[0] if words else ""


def count_agreement(detector_count: int, reply: str) -> dict[str, Any]:
    """`count_objects`' `count_agreement`: LFM's count (`reply` to `COUNT_CHECK_COUNT`, read by `_reply_count`) against
    the detector's count before the LFM step, with step C2's exactness figures for that case. Metadata only."""
    k = _reply_count(reply)
    if k is None:
        return {
            "lfm_count": None,
            "detector_count": detector_count,
            "agree": None,
            "note": "LFM's reply held no number, so there is no figure for this count",
        }
    agree = k == detector_count
    if detector_count == 0:
        note = COUNT_AGREEMENT_ZERO_NOTE
        return {"lfm_count": k, "detector_count": detector_count, "agree": agree, "note": note}
    figures = COUNT_AGREEMENT_EXACT["agree" if agree else "disagree"]
    return {
        "lfm_count": k,
        "detector_count": detector_count,
        "agree": agree,
        "exact": [{"pct": pct, "n": n} for pct, n in figures],
        "basis": COUNT_AGREEMENT_BASIS,
    }


def _early_count_reply(app: AppContext, image: Image, object_name: str, result: dict[str, Any]) -> str | None:
    """LFM2.5-VL's `COUNT_CHECK_COUNT` reply for `count_agreement`, asked *before* LFM3's boxes rather than after.

    The same prompt and model as the agreement functions would ask, so the reply is the same; asking it first only means
    LFM2.5 is not released to make room for LFM3 and then reloaded for this one question when RAM is short (seen
    2026-11-27). Reuses the rescue's reply when there is one. None when LFM2.5 is absent, was skipped or cannot answer:
    the agreement functions then behave as before."""
    if app.answerer is None:
        return None
    check = result.get("count_check") or {}
    if "skipped" in check:
        return None
    reply = (check.get("replies") or {}).get("count")
    if reply is not None:
        return str(reply)
    try:
        return app.answerer.answer([image], [COUNT_CHECK_COUNT.format(name=object_name)])[0]
    except MODEL_UNAVAILABLE as exc:
        logger.warning(f"LFM2.5-VL ONNX unavailable ({exc}); count_objects adds no count_agreement")
        return None


def _detector_agreement(
    app: AppContext, image: Image, object_name: str, result: dict[str, Any], reply: str | None = None
) -> None:
    """Step C2's original `count_agreement` (LFM2.5 vs `detector_count`), for a photo count C1 could not replace."""
    if app.answerer is None:
        return
    if reply is None:
        reply = ((result.get("count_check") or {}).get("replies") or {}).get("count")
    try:
        if reply is None:
            reply = app.answerer.answer([image], [COUNT_CHECK_COUNT.format(name=object_name)])[0]
    except MODEL_UNAVAILABLE:
        return
    result["count_agreement"] = count_agreement(int(result.get("detector_count") or 0), reply)


def _count_path(result: dict[str, Any]) -> str | None:
    """Which figures describe this count: its detector, or the flat path when Florence-2 was left out (None)."""
    if "detector" in result and result["detector"] is None:
        return "florence2"
    return result.get("detector")


def fused_count_agreement(
    app: AppContext, image: Image, object_name: str, result: dict[str, Any], reply: str | None = None
) -> None:
    """C2 under C1: LFM2.5-VL's count (`COUNT_CHECK_COUNT`, read by `_reply_count`) against the count C1 reports, with
    `COUNT_AGREEMENT_FUSED`'s figures for the path. Uses `reply` when given (`_early_count_reply`), else the rescue's
    count reply, else one more LFM2.5 call. Metadata only: `count` is never changed. Not added when LFM2.5 cannot
    answer."""
    detector = _count_path(result)
    if app.answerer is None or detector not in COUNT_AGREEMENT_FUSED:
        return
    if reply is None:
        reply = ((result.get("count_check") or {}).get("replies") or {}).get("count")
    if reply is None:
        try:
            reply = app.answerer.answer([image], [COUNT_CHECK_COUNT.format(name=object_name)])[0]
        except MODEL_UNAVAILABLE as exc:
            logger.warning(f"LFM2.5-VL ONNX unavailable ({exc}); count_objects adds no count_agreement")
            return
    count = int(result.get("count") or 0)
    k = _reply_count(reply)
    agreement: dict[str, Any] = {"lfm_count": k, "reported_count": count, "lfm_reply": reply}
    if k is None:
        agreement.update(agree=None, note="LFM's reply held no number, so there is no figure for this count")
    else:
        agreement["agree"] = k == count
        if count == 0:
            agreement["note"] = COUNT_AGREEMENT_ZERO_NOTE
        else:
            key = "agree" if k == count else "disagree"
            pct, n = COUNT_AGREEMENT_FUSED[detector][key]
            pct_all, n_all = COUNT_AGREEMENT_FUSED_ALL[detector][key]
            agreement.update(
                exact=[{"pct": pct, "n": n}],
                exact_including_absent={"pct": pct_all, "n": n_all},
                basis=COUNT_AGREEMENT_FUSED_BASIS,
            )
    result["count_agreement"] = agreement


def lfm_count_check(
    app: AppContext,
    image: Image,
    object_name: str,
    result: dict[str, Any],
    candidates: Sequence[dict[str, Any]],
    *,
    agreement: bool = False,
) -> None:
    """Let LFM2.5-VL change a photo count of 1 to 0, or 0 to 1, when both its answers say so (counting plan Gate 2).

    A count of 1 whose box scores under `COUNT_CHECK_WEAK` becomes 0 when LFM answers "no" to `COUNT_CHECK_PRESENCE`
    (the box moves to `vetoed_boxes`). A count of 0 with a distinct candidate under the threshold becomes 1 (the best
    such candidate) when `COUNT_CHECK_COUNT` gets 1 or more *and* the presence question "yes". Nothing else is ever
    changed. Sets `detector_count` and `count_basis`; `count_check` carries the replies, or why LFM was not asked.

    With `agreement` (count_objects at its defaults, Grounding DINO path) LFM is also asked `COUNT_CHECK_COUNT` on every
    count (reusing the rescue's reply) and `count_agreement` compares it with `detector_count` (step C2). It never
    changes the count.
    """
    count = int(result.get("count") or 0)
    result["detector_count"] = count
    result["count_basis"] = "detector"
    scores = result.get("scores") or []
    veto = count == 1 and len(scores) == 1 and scores[0] < COUNT_CHECK_WEAK
    extras = distinct_candidates([], candidates) if count == 0 else []
    agreement = agreement and result.get("detector") == "grounding_dino"
    if app.answerer is None or not (veto or extras or agreement):
        return
    answerer = app.answerer
    replies: dict[str, str] = {}

    def ask(kind: str, prompt: str) -> str:
        replies[kind] = answerer.answer([image], [prompt.format(name=object_name)])[0]
        return replies[kind]

    try:
        if veto:
            if _reply_word(ask("presence", COUNT_CHECK_PRESENCE)) == "no":
                result["vetoed_boxes"] = [{"box": result["bboxes"][0], "score": scores[0]}]
                for field in ("bboxes", "points", "labels", "scores"):
                    result[field] = []
                result["count"] = 0
                result["count_basis"] = "presence_veto"
        elif extras:
            k = _reply_count(ask("count", COUNT_CHECK_COUNT))
            if k is not None and k >= 1 and _reply_word(ask("presence", COUNT_CHECK_PRESENCE)) == "yes":
                box, score = list(extras[0]["box"]), float(extras[0]["score"])
                result.update(
                    count=1,
                    bboxes=[box],
                    points=[[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]],
                    labels=[object_name],
                    scores=[score],
                    count_basis="presence_rescue",
                )
        if agreement:
            reply = replies["count"] if "count" in replies else ask("count", COUNT_CHECK_COUNT)
            result["count_agreement"] = count_agreement(count, reply)
    except MODEL_UNAVAILABLE as exc:
        logger.warning(f"LFM2.5-VL ONNX unavailable ({exc}); count_objects keeps the detector's count")
        result["count_check"] = {"skipped": f"LFM2.5-VL unavailable ({exc}); the detector's count stands"}
        return
    result["count_check"] = {"replies": replies, "model": "LFM2.5-VL-3B"}


def lfm_flat_check(app: AppContext, image: Image, object_name: str, result: dict[str, Any]) -> None:
    """Let LFM2.5-VL zero a Florence-2 (flat-image) count when it says the object is not there (counting plan Gate 5).

    Any count of 1 or more becomes 0 when LFM answers "no" to `COUNT_CHECK_PRESENCE` (every box moves to
    `vetoed_boxes`). Nothing else is ever changed: a zero is never rescued and a count is never moved by less.
    Sets `detector_count` and `count_basis`; `count_check` carries the reply, or why LFM was not asked.
    """
    count = int(result.get("count") or 0)
    result["detector_count"] = count
    result["count_basis"] = "detector"
    if app.answerer is None or count < 1:
        return
    try:
        reply = app.answerer.answer([image], [COUNT_CHECK_PRESENCE.format(name=object_name)])[0]
    except MODEL_UNAVAILABLE as exc:
        logger.warning(f"LFM2.5-VL ONNX unavailable ({exc}); count_objects keeps the detector's count")
        result["count_check"] = {"skipped": f"LFM2.5-VL unavailable ({exc}); the detector's count stands"}
        return
    if _reply_word(reply) == "no":
        result["vetoed_boxes"] = [{"box": box} for box in result.get("bboxes") or []]
        for field in ("bboxes", "points", "labels"):
            result[field] = []
        result["count"] = 0
        result["count_basis"] = "presence_veto"
    result["count_check"] = {"replies": {"presence": reply}, "model": "LFM2.5-VL-3B"}


def lfm3_box_count(app: AppContext, image: Image, object_name: str, result: dict[str, Any]) -> None:
    """C1 (`gate_shipped0_lfm3_boxes`): replace a count of 1 or more with LFM3-VL-2B's filtered box count, in place.

    A count of 0 is returned unchanged and LFM3 is not asked. Otherwise the reply is parsed (`lfm3_boxes`) and, when it
    parses, `count` becomes the boxes left without same-label duplicates, `bboxes` those boxes (pixels),
    `scores` None, `count_basis` "lfm3_boxes" and `count_model` the model; the boxes it replaced go to `detector_boxes`.
    `detector_count` stays the detector's. An unparsed reply keeps today's count and boxes, as the gates did. If LFM3
    cannot load, today's count stands and `box_check.skipped` says why: never a tool error.
    """
    shipped = int(result.get("count") or 0)
    counter = getattr(app, "box_counter", None)  # hand-built contexts may predate the field
    if counter is None or shipped == 0:
        return
    try:
        reply = counter.box_reply(image, object_name)
    except MODEL_UNAVAILABLE as exc:
        logger.warning(f"LFM3-VL unavailable ({exc}); count_objects keeps today's count")
        result["box_check"] = {"skipped": f"LFM3-VL unavailable ({exc}); the count before it stands"}
        return
    parsed = parse_norm_boxes(reply["answer"], image.width, image.height, coord_order="xyxy")
    check: dict[str, Any] = {
        "model": "LFM3-VL-2B",
        "reply": reply["answer"],
        "parse_ok": parsed["parse_ok"],
        "boxes_returned": parsed["raw_count"],
        "boxes_dropped": parsed["duplicates_dropped"],
        "hit_token_cap": bool(reply.get("hit_token_cap")),
    }
    result["box_check"] = check
    if not parsed["parse_ok"]:
        check["note"] = "the reply held no usable box list, so the count before it stands"
        return
    boxes = [list(b) for b in parsed["filtered_bboxes"]]
    count = fuse_count(shipped, len(boxes))
    check["replaced_basis"] = result.get("count_basis")
    result["detector_boxes"] = {"bboxes": result.get("bboxes") or [], "scores": result.get("scores")}
    result.update(
        count=count,
        bboxes=boxes,
        points=[[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in boxes],
        labels=[object_name] * len(boxes),
        scores=None,
        count_basis="lfm3_boxes",
        count_model="LFM3-VL-2B",
    )


def _parse_denial(reply: str) -> tuple[bool, str]:
    """C3's reply parsing (VisionBench `step3_c3_gate._parse_denial`, verbatim): an explicit "no" and what it named."""
    txt = reply.strip()
    low = txt.lower()
    if not (low == "no" or low.startswith(("no:", "no,", "no.", "no "))):
        return False, ""
    rest = txt[2:].lstrip(":,. \t\n")
    alt = rest.splitlines()[0].strip(" .\"'") if rest else ""
    return True, alt if alt else "different object"


def _score_trigger(result: dict[str, Any]) -> dict[str, Any]:
    """The score half of P2's trigger on an agreeing Grounding DINO count of 1 or 2: `trigger` is set when it fires.

    The score is the highest Grounding DINO score among the counted boxes: `detector_boxes.scores` when C1 replaced
    them, else `scores` (an empty list scores 0.0, as the gate's `max(scores or [0.0])`; None means unknown and never
    fires). Gate: VisionBench `wave1_p2_gate.py`.
    """
    held = result.get("detector_boxes")
    scores = held.get("scores") if isinstance(held, dict) else result.get("scores")
    if scores is None:
        return {}
    best = round(max((float(s) for s in scores), default=0.0), 4)
    return {"trigger": "agreeing_low_score", "gd_max": best} if best < COUNT_P2_SCORE_TRIGGER else {"gd_max": best}


def _sam3_boxes_nothing(locator: InstanceDetector, image: Image, object_name: str) -> bool:
    """The other half of P2's trigger: SAM 3 finds no `object_name` at `LOCATE_BOX_THRESHOLD`. False when it cannot load."""
    try:
        return int(locator.detect_objects([image], object_name, threshold=LOCATE_BOX_THRESHOLD)[0]["count"]) == 0
    except MODEL_UNAVAILABLE as exc:
        logger.warning(f"SAM 3 unavailable ({exc}); count_objects keeps the count")
        return False


def crop_check(app: AppContext, image: Image, object_name: str, result: dict[str, Any]) -> None:
    """C3 (COUNT_CROP_CHECK_TEMPLATE): drop boxes a crop check denies from a doubtful photo count of 1 or 2, in place.

    Runs only when Grounding DINO's path made the count and the count is 1 or 2, and either `count_agreement.agree` is
    False (C3, `trigger: "disputed"`) or it is True and P2's trigger fires (a low Grounding DINO score, or SAM 3 boxing
    nothing). SAM 3 is the slow half (about 8 s on CPU against about 1 s for the check), so it is asked last, and only when
    the check would drop a box: the count is the same as asking it first, and a check that drops nothing or that SAM 3
    overrules is not recorded. Each box is cropped and LFM3-VL-2B asked whether it is `object_name`; only on an
    explicit "NO: <other>" does CLIP vote, and the box is dropped when CLIP rates `object_name` below the other name or "something else". `count`
    becomes the boxes kept (never more than before), with `bboxes`, `points`, `labels` and any `scores` cut to match;
    `crop_check` records every reply. `count_agreement` and `count_basis` still describe the count before this step.
    LFM3 unavailable: the count stands with `crop_check.skipped`. A box that cannot be cropped is kept unasked.
    """
    agreement = result.get("count_agreement") or {}
    count = int(result.get("count") or 0)
    counter = getattr(app, "box_counter", None)
    agree = agreement.get("agree")
    if result.get("detector") != "grounding_dino" or count not in (1, 2) or agree not in (True, False):
        return
    if counter is None:
        return
    why = _score_trigger(result) if agree else {"trigger": "disputed"}
    needs_sam3, locator = "trigger" not in why, getattr(app, "locator", None)
    if needs_sam3 and locator is None:
        return
    boxes = list(result.get("bboxes") or [])
    checks: list[dict[str, Any]] = []
    keep: list[int] = []
    for i, box in enumerate(boxes):
        try:
            crop = crop_region(image, box)
        except ValueError:
            keep.append(i)
            checks.append({"box": list(box), "note": "could not be cropped; kept"})
            continue
        try:
            reply = counter.crop_check_reply(crop, object_name)
        except MODEL_UNAVAILABLE as exc:
            logger.warning(f"LFM3-VL unavailable ({exc}); count_objects skips the crop check")
            result["crop_check"] = {"skipped": f"LFM3-VL unavailable ({exc}); the count before it stands"}
            return
        denied, alt = _parse_denial(reply["answer"])
        rec: dict[str, Any] = {"box": list(box), "reply": reply["answer"], "denied": denied}
        dropped = False
        if denied:
            prompts = [p.format(name=object_name, alt=alt) for p in COUNT_CROP_CHECK_CLIP_PROMPTS]
            try:
                probs = app.aesthetic.zero_shot([crop], prompts)[0]
            except MODEL_UNAVAILABLE as exc:
                logger.warning(f"CLIP unavailable ({exc}); count_objects skips the crop check")
                result["crop_check"] = {"skipped": f"CLIP unavailable ({exc}); the count before it stands"}
                return
            dropped = bool(probs[0] < max(probs[1], probs[2]))
            rec.update(other=alt, clip=dict(zip(prompts, (round(float(p), 4) for p in probs), strict=True)))
        rec["dropped"] = dropped
        checks.append(rec)
        if not dropped:
            keep.append(i)
    if needs_sam3:
        if locator is None or len(keep) == len(boxes) or not _sam3_boxes_nothing(locator, image, object_name):
            return
        why = {"trigger": "agreeing_sam3_zero", **why, "sam3_count": 0}
    result["crop_check"] = {"model": "LFM3-VL-2B + CLIP", **why, "boxes": checks, "count_before": count}
    if len(keep) == len(boxes):
        return
    new = min(len(keep), count)
    kept = keep[:new]
    for field in ("bboxes", "points", "labels", "scores"):
        values = result.get(field)
        if isinstance(values, list) and len(values) == len(boxes):
            result[field] = [values[i] for i in kept]
    result["count"] = new
    # Provenance for the lowered count (Output_And_Ingestion_Plan step 7, 2026-12-07). `count_basis` keeps naming the
    # count before this step, as documented, and `count_reliability` (`count_reliability`) is withheld: no figure was
    # measured for a count the crop check lowered.
    result["crop_check"]["boxes_dropped"] = count - new
    result["crop_check"]["count_reliability"] = CROP_CHECK_RELIABILITY_NOTE
    agreement = result.get("count_agreement")
    if isinstance(agreement, dict):
        for figure in ("exact", "exact_including_absent", "basis"):
            agreement.pop(figure, None)  # not measured for a count the check lowered
        agreement["note_after_crop_check"] = (
            f"This compares the count before the crop check, which then lowered it from {count} to {new}."
        )


def _flat_count(app: AppContext, image: Image, object_name: str, result: dict[str, Any], *, agreement: bool) -> None:
    """A flat image counted without Florence-2 (`execute_detection(flat_detector=False)`), in place: LFM2.5-VL's presence
    question, then LFM3's boxes, the same two steps and prompts as after Florence-2's count.

    Florence-2 runs only when LFM3 cannot load or its reply does not parse; its count then stands, as before. There is no
    `detector_count`, `detector_boxes` or `vetoed_boxes` unless it ran. VisionBench `count_agreement_by_reported.py` gets
    round 35's 242 of 300 exact counts from the saved replies without Florence-2's.
    """
    result["count"] = 1  # provisional, "not ruled out": both steps below leave a 0 alone
    lfm_flat_check(app, image, object_name, result)
    result.pop("vetoed_boxes", None)
    result.pop("detector_count", None)
    # Asked before LFM3 loads, so a tight-RAM swap does not reload LFM2.5 afterwards.
    reply = _early_count_reply(app, image, object_name, result) if agreement else None
    lfm3_box_count(app, image, object_name, result)
    result.pop("detector_boxes", None)
    if result["count_basis"] == "detector":
        found = drop_nested(
            execute_detection(app, [image], object_name, backend_preference="florence2", drop_group_box=True)[0]
        )
        result.update(found, detector_count=int(found["count"]))
    if agreement and "skipped" not in (result.get("box_check") or {}):
        fused_count_agreement(app, image, object_name, result, reply)


def finish_count(
    app: AppContext,
    image: Image,
    object_name: str,
    result: dict[str, Any],
    *,
    threshold: float,
    adaptive_threshold: bool,
    lfm_check: bool = True,
    agreement: bool = False,
    box_count: bool = False,
    sam3_count: int | None = None,
) -> None:
    """`count_objects`' per-image steps after detection, in place: nested boxes dropped, `possibly_more`, `crowd_range`
    and the LFM2.5-VL check. `result` came from `execute_detection(..., candidates_floor=COUNT_RANGE_FLOOR,
    drop_group_box=True)`. The crowd range and LFM check apply at the default threshold only (what their gates measured).
    `agreement` adds `count_agreement` (step C2; one more LFM call, never changes the count). `box_count` adds C1's LFM3
    box count after the LFM check, on the paths the gates measured (photos at the defaults; flat images with `lfm_check`);
    `count_image` (the `query_image` cross-check) leaves it off, since C1 was not measured there. `sam3_count` is
    passed on to `crowd_range` (a count SAM 3 is already known to give at its floor)."""
    if "detector" in result and result["detector"] is None:
        _flat_count(app, image, object_name, result, agreement=agreement)
        return
    default = threshold == COUNT_BOX_THRESHOLD and adaptive_threshold
    drop_nested(result)
    candidates = result.pop("candidates_below", None)
    if candidates is not None:
        result["possibly_more"] = possibly_more(result.get("bboxes") or [], candidates)
        # Gate K measured the range against the default Grounding DINO count only; SAM 3 is skipped
        # unless Grounding DINO itself sees room for 3 or more (`CROWD_RANGE_RUN_UPPER`).
        if default and result["possibly_more"]["upper"] >= CROWD_RANGE_RUN_UPPER:
            span = crowd_range(app, image, object_name, int(result.get("count") or 0), sam3_count=sam3_count)
            if span is not None:
                result["crowd_range"] = span
        # Gates 1b/1c/2 measured these after the detector's count, at the default threshold only.
        if lfm_check and default:
            # Without C1 (or when LFM3 cannot load), step C2's original comparison: LFM2.5 vs the detector's count.
            lfm_count_check(app, image, object_name, result, candidates, agreement=agreement and not box_count)
            if box_count:
                # LFM2.5's count is asked before LFM3 loads, so a tight-RAM swap does not reload LFM2.5 afterwards.
                reply = _early_count_reply(app, image, object_name, result) if agreement else None
                lfm3_box_count(app, image, object_name, result)
                if agreement:
                    if "skipped" in (result.get("box_check") or {}):
                        _detector_agreement(app, image, object_name, result, reply)
                    else:
                        fused_count_agreement(app, image, object_name, result, reply)
                    crop_check(app, image, object_name, result)
    elif lfm_check and result.get("detector") == "florence2":
        # Gate 5 (round 28): on Florence-2's count, LFM's "no" zeroes any count; nothing else changes.
        lfm_flat_check(app, image, object_name, result)
        if box_count:
            reply = _early_count_reply(app, image, object_name, result) if agreement else None
            lfm3_box_count(app, image, object_name, result)
            # C2 was measured on the flat path only against the fused count.
            if agreement and "skipped" not in (result.get("box_check") or {}):
                fused_count_agreement(app, image, object_name, result, reply)


def count_report(
    app: AppContext,
    image: Image,
    object_name: str,
    result: dict[str, Any],
    *,
    threshold: float = COUNT_BOX_THRESHOLD,
    adaptive_threshold: bool = True,
    lfm_check: bool = True,
    measured_path: bool = True,
) -> None:
    """`count_objects`' steps after detection up to the silhouette, in place: `finish_count` (with `count_agreement`,
    and C1's LFM3 boxes on a `measured_path`), `count_reliability` at the defaults, and `presence_note`. Shared by the
    `count_objects` tool and `batch_analyze_images`' "count"."""
    finish_count(
        app,
        image,
        object_name,
        result,
        threshold=threshold,
        adaptive_threshold=adaptive_threshold,
        lfm_check=lfm_check,
        agreement=True,
        box_count=measured_path,
    )
    if lfm_check and measured_path and threshold == COUNT_BOX_THRESHOLD and adaptive_threshold:
        reliability = count_reliability(result)
        if reliability is not None:
            result["count_reliability"] = reliability
    result["presence_note"] = COUNT_PRESENCE_NOTE


def count_image(app: AppContext, image: Image, object_name: str) -> dict[str, Any]:
    """One image counted for `query_image`'s cross-check: `count_objects`' detection, `possibly_more`, `crowd_range` and
    LFM check at its defaults, but **not** C1's LFM3 boxes, `count_agreement` or the C3 crop check (none was measured
    inside `query_image`), and no silhouette or consensus. So it can differ from `count_objects`' `count`."""
    result = execute_detection(
        app,
        [image],
        object_name,
        backend_preference="auto",
        threshold=COUNT_BOX_THRESHOLD,
        adaptive_threshold=True,
        candidates_floor=COUNT_RANGE_FLOOR,
        drop_group_box=True,
    )[0]
    finish_count(app, image, object_name, result, threshold=COUNT_BOX_THRESHOLD, adaptive_threshold=True)
    return result


def vqa_count_estimate(app: AppContext, image: Image, object_name: str) -> dict[str, Any]:
    """`count_objects`' `estimates.vqa`: LFM2.5-VL-3B asked `COUNT_CHECK_COUNT` (counting plan step 2D); Moondream2 with
    `VQA_COUNT_QUESTION` without an answerer or when LFM cannot load. Parsed with `_first_int`, as the gate scored it."""
    if app.answerer is not None:
        try:
            reply = app.answerer.answer([image], [COUNT_CHECK_COUNT.format(name=object_name)])[0]
            return {"value": _first_int(reply), "raw": reply, "note": "an LFM2.5-VL-3B judgment estimate, not a tally"}
        except MODEL_UNAVAILABLE as exc:
            logger.warning(f"LFM2.5-VL ONNX unavailable ({exc}); estimating with Moondream2")
    reply = app.vqa.query([image], VQA_COUNT_QUESTION.format(name=object_name))[0]
    return {"value": _first_int(reply), "raw": reply, "note": "a Moondream2 judgment estimate, not a tally"}


def clean_labels(labels: Sequence[str]) -> list[str]:
    """The caller's labels, stripped and de-duplicated in order; at least 2 and at most `CLASSIFY_MAX_LABELS`."""
    seen: set[str] = set()
    out: list[str] = []
    for label in labels:
        text = label.strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            out.append(text)
    if len(out) < 2:
        raise ValueError("classify_image needs at least 2 distinct, non-empty labels to choose between")
    if len(out) > CLASSIFY_MAX_LABELS:
        raise ValueError(f"classify_image takes at most {CLASSIFY_MAX_LABELS} labels, got {len(out)}")
    return out


def classify_pages(app: AppContext, images: list[Image], labels: list[str]) -> list[dict[str, Any]]:
    """CLIP's pick among `labels` for each page, with every label's probability, highest first."""
    rows = app.aesthetic.zero_shot(images, [CLASSIFY_TEMPLATE.format(label) for label in labels])
    results = []
    for row in rows:
        order = sorted(zip(labels, row, strict=True), key=lambda pair: -pair[1])
        ranking = [{"label": label, "probability": round(p, 4)} for label, p in order]
        results.append({"label": order[0][0], "probability": round(order[0][1], 4), "ranking": ranking})
    return results


def busy_background(app: AppContext, image: Image) -> dict[str, Any]:
    """Moondream2's yes/no on whether the background competes with the subject, as a hedged hint.

    `busy` is None when the answer is neither yes nor no. The reliability is stated in the
    result because a caller reads that, not this docstring.
    """
    answer = app.vqa.query([image], BUSY_BACKGROUND_QUESTION)[0].strip().lower()
    busy = True if answer.startswith("yes") else False if answer.startswith("no") else None
    return {
        "busy": busy,
        "reliability": (
            "a hint, not a measurement: Moondream2's yes/no agreed with a person's blind calls "
            "on 69% of 52 held-out photos"
        ),
    }


#: A named subject box covering at least this share of the frame defers to the region pick.
_WHOLE_FRAME: Final[float] = 0.95


def name_main_subject(app: AppContext, image: Image) -> str:
    """Moondream2's short name for the photo's main subject, or "" when it says there is none.

    `measure_framing` boxes this name with Florence-2 when the caller gives no
    `target_subject`. VisionBench `composition_critique.py`, against a labeller's boxes: IoU >= 0.5
    on 79.5% / 82.0% / 84.4% of three photo sets (50, 89, 96 photos) where Florence-2's largest,
    most central dense region managed 64.1% / 66.3% / 75.0%.
    """
    name = app.vqa.query([image], MAIN_SUBJECT_QUESTION)[0].strip().strip(".").strip()
    return "" if name.lower().startswith("none") else name


def _framing_one(
    app: AppContext,
    image: Image,
    target_subject: str,
    low_score_threshold: float,
    style_context: bool,
    check_background: bool = False,
) -> dict[str, Any]:
    """Single-image framing measurement -- the body of `measure_framing`.

    Extracted so `measure_framing`'s relative mode can run it for both the
    image and the reference. See that tool's docstring for the return shape.
    """
    subject = target_subject or name_main_subject(app, image)
    source = "caller" if target_subject else "moondream_named"
    box: list[int] | None = None
    if subject:
        detected = app.florence2.detect_objects([image], subject)[0]
        box = [int(v) for v in detected["bboxes"][0]] if detected["bboxes"] else None
    # A named box over (nearly) the whole frame usually means the "subject" is the scene itself (a
    # blank image comes back as "a plain gray background"), so the region pick decides instead. On
    # the three VisionBench sets this never cost a hit and gained two.
    whole_frame = box is not None and geometry.box_area(box) >= _WHOLE_FRAME * image.width * image.height
    if not target_subject and (box is None or whole_frame):
        box = _pick_primary_subject(app.florence2.dense_region_caption([image])[0], (image.width, image.height))
        subject = ""  # the box is no longer the named subject's
        source = "dense_region_fallback"

    style: dict[str, Any] | None = None
    if style_context:
        scores, styles = app.aesthetic.score_and_classify([image])
        aesthetics, style = scores[0], styles[0]
    else:
        aesthetics = app.aesthetic.score([image])[0]

    _enrich_aesthetics(app, image, aesthetics, style)

    if box is None:
        result: dict[str, Any] = {
            "image_size": [image.width, image.height],
            "aesthetics": aesthetics,
            "note": "Could not locate a subject to assess framing for.",
        }
        if target_subject:
            result["target_subject"] = target_subject  # which name was not found (Output_And_Ingestion_Plan step 13)
        if style is not None:
            result["style"] = style["style"]
            result["style_distribution"] = style["distribution"]
        if check_background:
            result["background"] = busy_background(app, image)
        return result

    result = {
        "image_size": [image.width, image.height],
        "subject": subject or None,
        "subject_box": box,
        # How the box was chosen, and the box on a 0-1000 grid (Output_And_Ingestion_Plan step 13).
        "subject_source": source,
        "subject_box_norm": _norm_boxes([box], image.width, image.height)[0],
        "aesthetics": aesthetics,
        "framing": {
            **geometry.rule_of_thirds(box, (image.width, image.height)),
            **geometry.placement(box, (image.width, image.height)),
        },
    }
    if style is not None:
        result["style"] = style["style"]
        result["style_distribution"] = style["distribution"]
    if check_background:
        result["background"] = busy_background(app, image)
    if aesthetics["score"] < low_score_threshold:
        result["critique"] = app.vqa.query(
            [image], "Critique this photo's composition and framing in 2 concise sentences."
        )[0]
    return result


def framing_diff(image_result: dict[str, Any], reference_result: dict[str, Any]) -> dict[str, Any] | None:
    """`measure_framing(compare_with=...)`'s `framing_diff`: image minus reference for the framing measurements, and
    which placement bins changed. None unless both sides located a subject. Arithmetic on the two results only."""
    a, b = image_result.get("framing"), reference_result.get("framing")
    if not isinstance(a, dict) or not isinstance(b, dict):
        return None

    def delta(key: str) -> float | None:
        x, y = a.get(key), b.get(key)
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        return round(float(x) - float(y), 4)

    return {
        "area_share_delta": delta("area_share"),
        "thirds_offset_delta": delta("thirds_offset"),
        "center_offset_delta": delta("center_offset"),
        "placement_changed": {key: a.get(key) != b.get(key) for key in ("horizontal", "vertical", "size")},
    }


#: A page reads as sideways when at least this many of its regions are tall...
_SIDEWAYS_MIN_REGIONS: Final[int] = 3
#: ...and they are at least this share of the regions counted.
_SIDEWAYS_SHARE: Final[float] = 0.6
#: A region is tall when its box is this many times taller than wide. RapidOCR reads a
#: crop this shape turned on its side, and reports the box as found, so the regions of
#: an ordinary read already say which way the page faces.
_TALL_RATIO: Final[float] = 1.5
#: Regions shorter than this are not counted: a lone "1" or "l" is tall upright too.
_SIDEWAYS_MIN_CHARS: Final[int] = 3


def _read_page(app: AppContext, image: Image) -> list[dict[str, Any]]:
    """One page's regions in reading order, boxes in page coordinates."""
    regions: list[dict[str, Any]] = []
    blocks = layout.reading_blocks(image)
    strip: dict[str, Any] = {"page_size": image.size} if len(blocks) > 1 else {}
    for crop, left, top in blocks:
        for region in app.ocr_engine.readtext(crop, **strip):
            x1, y1, x2, y2 = region["box"]
            regions.append({**region, "box": [x1 + left, y1 + top, x2 + left, y2 + top]})
    return regions


def _looks_sideways(regions: list[dict[str, Any]]) -> bool:
    counted = [r["box"] for r in regions if len(r["text"].strip()) >= _SIDEWAYS_MIN_CHARS]
    tall = sum(int((y2 - y1) > _TALL_RATIO * (x2 - x1)) for x1, y1, x2, y2 in counted)
    return tall >= _SIDEWAYS_MIN_REGIONS and tall >= _SIDEWAYS_SHARE * len(counted)


def _unrotate_box(box: list[int], turn: Transpose, width: int, height: int) -> list[int]:
    """Maps a box read on `image.transpose(turn)` back onto the `width` x `height` page."""
    x1, y1, x2, y2 = box
    if turn is Transpose.ROTATE_90:  # counter-clockwise: page (x, y) -> (y, width - 1 - x)
        return [width - 1 - y2, x1, width - 1 - y1, x2]
    # ROTATE_270, clockwise: page (x, y) -> (height - 1 - y, x)
    return [y1, height - 1 - x2, y2, height - 1 - x1]


def _read_upright(app: AppContext, image: Image) -> list[dict[str, Any]]:
    """Reads the page, and again turned a quarter each way if its text runs sideways.

    VisionBench phase 13 (2026-10-01): turning images 90 degrees cost 26 points of
    key-phrase recall. RapidOCR reads a sideways line crop by turning it, but a whole
    sideways page also defeats column detection, and on a turned article it kept 1,096
    of the 2,178 characters it read upright. The turn that reads the most confident
    characters wins, and its boxes are mapped back onto the page as sent. An upright
    page costs nothing extra: the check reads the regions it already has.
    """
    return _read_upright_turn(app, image)[0]


#: `ocr(detail=true)`'s `rotated_degrees` for a page read turned (counter-clockwise, PIL's `Transpose` names).
_TURN_DEGREES: Final = {Transpose.ROTATE_90: 90, Transpose.ROTATE_270: 270}


def _read_upright_turn(app: AppContext, image: Image) -> tuple[list[dict[str, Any]], int]:
    """`_read_upright`, plus the turn the winning reading used: 0, or 90 / 270 counter-clockwise."""
    regions = _read_page(app, image)
    if not _looks_sideways(regions):
        return regions, 0

    def chars(found: list[dict[str, Any]]) -> int:
        return sum(len(r["text"].strip()) for r in found)

    best, degrees = regions, 0
    for turn in (Transpose.ROTATE_90, Transpose.ROTATE_270):
        turned = _read_page(app, image.transpose(turn))
        if chars(turned) > chars(best):
            best = [{**r, "box": _unrotate_box(r["box"], turn, image.width, image.height)} for r in turned]
            degrees = _TURN_DEGREES[turn]
    return best, degrees


def ascii_map_text(text: str) -> str:
    """`OCR_ASCII_MAP` applied to `text` (℃ -> °C, full-width ASCII -> ASCII, ligatures -> letters)."""
    return text.translate(OCR_ASCII_MAP)


def ascii_mapped_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**sp, "text": ascii_map_text(sp["text"])} for sp in spans]


class _AsciiMappedEngine:
    """The OCR engine with every span's text passed through `ascii_map_text`; everything else is the engine's."""

    def __init__(self, engine: Any) -> None:
        self._engine = engine

    def readtext(self, image: Image, **how: Any) -> list[dict[str, Any]]:
        return ascii_mapped_spans(self._engine.readtext(image, **how))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._engine, name)


class _CuttingEngine:
    """The OCR engine with each span's line as `crop`, for `AppContext.second_reader`: cut from the image read, or from
    `plain` when that is a sharpened copy of it."""

    cuts_lines = True

    def __init__(self, engine: Any) -> None:
        self._engine = engine

    def readtext(self, image: Image, plain: Image | None = None, **how: Any) -> list[dict[str, Any]]:
        return cast(list[dict[str, Any]], self._engine.readtext(image, plain=image if plain is None else plain, **how))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._engine, name)


class _AsciiMappedAnswerer:
    def __init__(self, answerer: Any) -> None:
        self._answerer = answerer

    def answer(self, *args: Any, **kwargs: Any) -> list[str]:
        return [ascii_map_text(r) for r in self._answerer.answer(*args, **kwargs)]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._answerer, name)


class _AsciiMappedApp:
    """`app` with its OCR engine and answerer mapped, exactly as VisionBench `ocr_ascii_map_gate.py` wrapped them. The
    engine is `engine`, or `app`'s own."""

    def __init__(self, app: Any, engine: Any = None) -> None:
        self._app = app
        self.ocr_engine = _AsciiMappedEngine(app.ocr_engine if engine is None else engine)
        answerer = getattr(app, "answerer", None)
        self.answerer = None if answerer is None else _AsciiMappedAnswerer(answerer)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._app, name)


def ocr_pages(
    app: AppContext,
    images: Sequence[Image],
    *,
    sharpened: bool = True,
    lfm_read: bool = True,
    ascii_map: bool = False,
    second_reader: bool = False,
) -> list[dict[str, Any]]:
    """Transcribe each page with `app.ocr_engine`, splitting side-by-side columns first.

    This is the `ocr` tool's whole implementation, factored out so the other two
    places that transcribe text cannot drift from it. Both used to call
    `app.florence2.ocr` -- the head EasyOCR replaced -- so the same named operation
    returned different text depending on how it was reached, and on a text-free
    image the Florence-2 path invented some. `tests/test_server.py::
    test_ocr_textless_image_returns_no_text` pins the correct behaviour for the
    direct tool; routing everything through here extends it to the other two.

    Returns one `{"text", "text_regions"}` dict per page. Boxes are in the
    coordinates of the page as sent, including a page read turned upright.

    `sharpened=False` skips the sharpened second reading (OCR_SHARPEN_RADIUS). `caption`'s text line and
    `query_image`'s OCR context pass it: it changes the text on ~60% of sharp photos, and their gates measured the
    first reading alone.

    `lfm_read=False` skips LFM2.5-VL's transcription (OCR_LFM_PROMPT); the same two callers pass it, for the same reason.

    Each span says which reading found it (`source`: "ocr", "ocr_sharpened", "ocr_second" or "lfm"), and each page carries
    `image_size` and, when the page was read turned, `rotated_degrees` (90 or 270, counter-clockwise; boxes are still
    on the page as sent). Output_And_Ingestion_Plan step 12; the text is unchanged. An "ocr_sharpened" span that is another
    spelling of earlier line(s) in the same place carries their text as `respells`. An "ocr_second" span always does: it is
    another recognizer's reading of that one line.

    `ascii_map=True` (the `ocr` tool, batch "ocr" and `query_image`'s cross-check) maps both readings and LFM's reply
    through `OCR_ASCII_MAP` before they are merged, on an engine that sets `sharpened_pass` (PP-OCRv6 English) only. The
    same three read a page again with `app.ocr_large_engine` when `app.ocr_engine` found no text on it (`_has_text`).

    `second_reader=True` (the `ocr` tool and batch "ocr", with `ascii_map`) has `app.second_reader` read each line of
    `app.ocr_engine`'s again and adds the readings that differ (`_second_readings`). Nothing else was measured with it.
    """
    large_app: AppContext | None = None
    reader: LineReader | None = None
    if ascii_map and getattr(app.ocr_engine, "sharpened_pass", False):
        if (large := getattr(app, "ocr_large_engine", None)) is not None:
            large_app = cast(AppContext, _AsciiMappedApp(app, large))
        reader = getattr(app, "second_reader", None) if second_reader else None
        app = cast(AppContext, _AsciiMappedApp(app, None if reader is None else _CuttingEngine(app.ocr_engine)))
    pages: list[dict[str, Any]] = []
    for image in images:
        regions, degrees, upright = _read_spans(app, image, sharpened)
        if large_app is not None and not _has_text(regions):
            try:
                found, degrees, upright = _read_spans(large_app, image, sharpened)
                regions = _drop_stray(found)
            except MODEL_UNAVAILABLE as exc:
                logger.warning(f"PP-OCRv6 medium unavailable ({exc}); ocr returns the small models' reading alone")
        elif reader is not None and _has_text(regions):
            regions += _second_readings(reader, regions)
        for region in regions:
            region.pop("crop", None)
        if lfm_read:
            regions += _lfm_extra(app, upright, "\n".join(r["text"] for r in regions))
        page: dict[str, Any] = {
            "text": "\n".join(r["text"] for r in regions),
            "text_regions": regions,
            "image_size": [image.width, image.height],
        }
        if degrees:
            page["rotated_degrees"] = degrees
        pages.append(page)
    return pages


def _read_spans(app: AppContext, image: Image, sharpened: bool) -> tuple[list[dict[str, Any]], int, Image]:
    """`app.ocr_engine`'s spans on one page (the first reading, then what the sharpened one adds), the turn it was read
    at, and the page that way up."""
    first, degrees = _read_upright_turn(app, image)
    regions = [{**r, "source": "ocr"} for r in first]
    # The later readings get the page the way up the first one read it.
    turn = next((t for t, d in _TURN_DEGREES.items() if d == degrees), None)
    upright = image if turn is None else image.transpose(turn)
    if sharpened:
        sharp = _sharpened_extra(app, upright, "\n".join(r["text"] for r in regions))
        if turn is not None:
            sharp = [{**r, "box": _unrotate_box(r["box"], turn, image.width, image.height)} for r in sharp]
        regions += [{**r, "source": "ocr_sharpened", **_respelled(r, regions)} for r in sharp]
    return regions, degrees, upright


def _second_readings(reader: LineReader, regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`reader`'s reading of each region's `crop`, where it is sure enough and its letters or digits differ (see
    OCR_SECOND_MIN_CONFIDENCE), in the regions' order."""
    try:
        readings = reader.read([r["crop"] for r in regions])
    except MODEL_UNAVAILABLE as exc:
        logger.warning(f"OpenOCRv2 unavailable ({exc}); ocr returns PP-OCRv6's reading of each line alone")
        return []
    extra = []
    for region, (raw, confidence) in zip(regions, readings, strict=True):
        text = ascii_map_text(raw)
        if confidence < OCR_SECOND_MIN_CONFIDENCE or same_text(text, "") or same_text(text, region["text"]):
            continue
        extra.append(
            {
                "text": text,
                "confidence": confidence,
                "box": region["box"],
                "source": "ocr_second",
                "respells": region["text"],
            }
        )
    return extra


def _has_text(regions: list[dict[str, Any]]) -> bool:
    """Whether some line has 2+ letters or digits, in any script (see OCR_STRAY_MIN_CHARS)."""
    return any(sum(map(str.isalnum, r["text"])) >= OCR_STRAY_MIN_CHARS for r in regions)


def _is_cjk(char: str) -> bool:
    return "\u3040" <= char <= "\u30ff" or "\u3400" <= char <= "\u9fff" or "\uac00" <= char <= "\ud7af"


def _drop_stray(regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`regions` without what the medium OCR models invent on images with no text (see OCR_STRAY_MIN_CHARS)."""
    if not any(sum(map(_is_cjk, r["text"])) >= OCR_STRAY_MIN_CHARS for r in regions):
        regions = [r for r in regions if not (len(t := r["text"].strip()) == 1 and _is_cjk(t))]
    return regions if _has_text(regions) else []


def _alnum(text: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", text.lower())


def _sharpened_extra(app: AppContext, image: Image, text: str) -> list[dict[str, Any]]:
    """Spans a whole-page read of the unsharp-masked page finds that `text` lacks, top to bottom (see
    OCR_SHARPEN_RADIUS). Only for an engine that sets `sharpened_pass` (PP-OCRv6): EasyOCR was not measured."""
    if not getattr(app.ocr_engine, "sharpened_pass", False):
        return []
    sharp = image.convert("RGB").filter(ImageFilter.UnsharpMask(OCR_SHARPEN_RADIUS, OCR_SHARPEN_PERCENT, 0))
    have = _alnum(text)
    plain: dict[str, Any] = {"plain": image} if getattr(app.ocr_engine, "cuts_lines", False) else {}
    extra = [
        r
        for r in app.ocr_engine.readtext(sharp, **plain)
        if len(key := _alnum(r["text"])) >= OCR_SHARPEN_MIN_CHARS and key not in have
    ]
    return sorted(extra, key=lambda r: (r["box"][1], r["box"][0]))


def _respelled(line: dict[str, Any], first: list[dict[str, Any]]) -> dict[str, str]:
    """`{"respells": text}` when `line` is another spelling of the line(s) of the `first` reading in the same place, else {}
    (see OCR_RESPELL_ALIKE)."""
    here = [r for r in first if _shared_of_smaller(line["box"], r["box"]) >= OCR_RESPELL_OVERLAP]
    have = _alnum("".join(r["text"] for r in here))
    if (
        not have
        or difflib.SequenceMatcher(None, _alnum(line["text"]), have, autojunk=False).ratio() < OCR_RESPELL_ALIKE
    ):
        return {}
    return {"respells": " ".join(r["text"] for r in here)}


def _shared_of_smaller(a: Sequence[float], b: Sequence[float]) -> float:
    """The share of the smaller box that lies inside the other."""
    return geometry.box_intersection_area(a, b) / max(1, min(geometry.box_area(a), geometry.box_area(b)))


_LFM_NO_TEXT_RE: Final = re.compile(OCR_LFM_NO_TEXT)


def _lfm_extra(app: AppContext, image: Image, text: str) -> list[dict[str, Any]]:
    """Lines LFM2.5-VL's transcription of the page adds to `text`, in its order (see OCR_LFM_PROMPT). Only when `text`
    is non-empty, for an engine that sets `sharpened_pass` (PP-OCRv6), with an answerer. The lines carry no box or
    confidence (`box` and `confidence` are None, `source` "lfm")."""
    answerer = getattr(app, "answerer", None)
    if not text.strip() or answerer is None or not getattr(app.ocr_engine, "sharpened_pass", False):
        return []
    try:
        reply = answerer.answer([image], [OCR_LFM_PROMPT], max_new_tokens=OCR_LFM_MAX_NEW_TOKENS)[0]
    except MODEL_UNAVAILABLE as exc:
        logger.warning(f"LFM2.5-VL ONNX unavailable ({exc}); ocr returns PP-OCRv6's reading alone")
        return []
    return [{"text": line, "confidence": None, "box": None, "source": "lfm"} for line in lfm_extra_lines(reply, text)]


def lfm_extra_lines(reply: str, text: str) -> list[str]:
    """The lines of LFM2.5-VL's `reply` that `ocr` appends to the reading `text` (OT0): a line is kept when it has 2+
    alphanumerics (or is all digits) and its words do not appear consecutively in `text`. A later line with the same
    words as one already kept is a repeat and is dropped (Wave 0A; VisionBench `wave0a_lfm_extra_dedup_replay.py`)."""
    have = _words(text)
    kept: set[tuple[str, ...]] = set()
    extra = []
    for line in reply.splitlines():
        key = re.sub(r"[^0-9a-z ]+", "", line.lower()).strip()
        if not key or _LFM_NO_TEXT_RE.match(key):
            continue
        norm = _alnum(line)
        words = _words(line)
        if (len(norm) >= OCR_LFM_MIN_CHARS or norm.isdigit()) and not _word_run_in(words, have):
            if tuple(words) in kept:
                continue
            kept.add(tuple(words))
            extra.append(line.strip())
    return extra


def _words(text: str) -> list[str]:
    return re.findall(r"[0-9a-z]+", text.lower())


def _word_run_in(needle: list[str], haystack: list[str]) -> bool:
    """Whether `needle` appears in `haystack` as consecutive words (VisionBench `wave0_ocr_audit._is_contiguous_subseq`)."""
    n = len(needle)
    return 0 < n <= len(haystack) and any(haystack[i : i + n] == needle for i in range(len(haystack) - n + 1))


def image_type_lines(app: AppContext, images: Sequence[Image]) -> list[str]:
    """`Image type: <x>.` per image: CLIP's top pick among CAPTION_IMAGE_TYPES (VisionBench `caption_type_line.py`)."""
    return [f"Image type: {label}." for label, _ in image_type_picks(app, images)]


def image_type_picks(app: AppContext, images: Sequence[Image]) -> list[tuple[str, float]]:
    """CLIP's top pick among CAPTION_IMAGE_TYPES per image, with its softmax probability over the 24 types."""
    prompts = [("an " if t[0].lower() in "aeiou" else "a ") + t for t in CAPTION_IMAGE_TYPES]
    rows = app.aesthetic.zero_shot(list(images), prompts)
    picks = []
    for row in rows:
        best = max(range(len(row)), key=row.__getitem__)
        picks.append((CAPTION_IMAGE_TYPES[best], float(row[best])))
    return picks


_TEXT_QUESTION_RE: Final = re.compile(VQA_TEXT_QUESTION, re.IGNORECASE)
_WH_QUESTION_RE: Final = re.compile(VQA_WH_QUESTION, re.IGNORECASE)


def presence_checked(question: str) -> bool:
    """Whether `query_image` asks the presence check before `question`: a What/Which/Who/Where question the text
    routing does not take (VisionBench `vqa_gate_v2a.changed`)."""
    return not _TEXT_QUESTION_RE.search(question) and bool(_WH_QUESTION_RE.search(question))


def presence_prompts(answerer: Answerer, images: Sequence[Image], question: str) -> tuple[list[str], list[str]]:
    """The presence check (VQA_PRESENCE_CHECK) per image, and the prompt each image is answered with: the question,
    with VQA_ABSENT_SUFFIX after it when the check's reply says "no" (Gate V6's `A_suffix`, Gate V7)."""
    replies = answerer.answer(
        list(images),
        [VQA_PRESENCE_CHECK.format(q=question)] * len(images),
        max_new_tokens=VQA_PRESENCE_CHECK_TOKENS,
    )
    return replies, [question + VQA_ABSENT_SUFFIX if _polarity(r) == "no" else question for r in replies]


_OCR_CJK_ONLY_RE: Final = re.compile(VQA_OCR_CJK_ONLY)
_OCR_CJK_QUESTION_RE: Final = re.compile(VQA_OCR_CJK_QUESTION, re.IGNORECASE)
_OCR_SINGLE_CHAR_QUESTION_RE: Final = re.compile(VQA_OCR_SINGLE_CHAR_QUESTION, re.IGNORECASE)


def clean_ocr_page(question: str, ocr_text: str, *, english_engine: bool = True) -> str:
    """`ocr_text`, or "" when it is noise for `question`: under 2 word characters (kept when the question asks for a
    letter, digit, number, numeral or initial and the reading is ASCII), or, with `english_engine` (PP-OCRv6 English,
    where any CJK is noise by construction), CJK-only, VQA_OCR_CJK_NOISE_CHARS or fewer characters, on a question that
    does not mention CJK (Gate V8 screen's arm N, VisionBench `vqa_gate_v8_screen.clean_ocr_page`)."""
    if not ocr_text.strip():
        return ""
    key = re.sub(r"\W+", " ", ocr_text.lower()).strip().replace(" ", "")
    if not key:
        return ""
    if (
        english_engine
        and _OCR_CJK_ONLY_RE.match(ocr_text)
        and len(key) <= VQA_OCR_CJK_NOISE_CHARS
        and not _OCR_CJK_QUESTION_RE.search(question)
    ):
        return ""
    if len(key) < 2 and not (_OCR_SINGLE_CHAR_QUESTION_RE.search(question) and key.isascii()):
        return ""
    return ocr_text


def question_anchors(question: str) -> list[str]:
    """The words of `question` worth finding in a long OCR reading: quoted strings, capitalised words after the first,
    tokens with a digit or one of `_-/`, and other tokens of 5+ letters that are not stopwords (VisionBench
    `vqa_gate_v8_screen.question_anchors`)."""
    anchors: list[str] = []
    quotes = VQA_ANCHOR_QUOTES
    for m in re.finditer(f"[{quotes}]([^{quotes}]{{2,40}})[{quotes}]", question):
        val = m.group(1).strip()
        if val and val.lower() not in VQA_ANCHOR_STOPWORDS:
            anchors.append(val)
    for idx, tok in enumerate(re.findall(r"[A-Za-z0-9_.\-/]{2,}", question)):
        clean = tok.strip("._-/")
        if len(clean) < 2 or clean.lower() in VQA_ANCHOR_STOPWORDS:
            continue
        if (
            idx > 0
            and any(c.isupper() for c in clean)
            or any(c.isdigit() for c in clean)
            or any(c in clean for c in "_-/")
            or len(clean) >= 5
        ):
            anchors.append(clean)
    seen: set[str] = set()
    out: list[str] = []
    for a in anchors:
        if a.lower() not in seen:
            seen.add(a.lower())
            out.append(a)
    return out


def smart_ocr_excerpt(ocr_text: str, question: str, max_words: int = VQA_OCR_WORDS) -> str:
    """The OCR reading as one line (lines joined with " / "), cut at `max_words` words; a longer reading also gets up
    to VQA_OCR_WINDOWS windows around `question`'s anchors that occur only past the cut, after " / ... / ". A reading
    of `max_words` words or fewer comes back whole (VisionBench `vqa_gate_v8_screen.smart_ocr_excerpt`)."""
    words = " / ".join(line.strip() for line in ocr_text.splitlines() if line.strip()).split()
    if len(words) <= max_words:
        return " ".join(words)
    head = " ".join(words[:max_words])
    tail_words = words[max_words:]
    tail_str = " ".join(tail_words)
    anchors = question_anchors(question)
    if not anchors:
        return head
    spans: list[tuple[int, int]] = []
    tail_lower = [w.lower() for w in tail_words]
    for anc in anchors:
        anc_l = anc.lower()
        if anc_l in head.lower() and anc_l not in tail_str.lower():
            continue
        for i, w in enumerate(tail_lower):
            if anc_l in w or (len(anc_l) >= 4 and w in anc_l and len(w) >= 4):
                spans.append((max(0, i - VQA_OCR_WINDOW_BEFORE), min(len(tail_words), i + VQA_OCR_WINDOW_AFTER)))
                break
    if not spans:
        return head
    spans.sort()
    merged = [spans[0]]
    for lo, hi in spans[1:]:
        if lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return head + " / ... / " + " / ".join(" ".join(tail_words[lo:hi]) for lo, hi in merged[:VQA_OCR_WINDOWS])


def vqa_ocr_quote(question: str, ocr_text: str, *, english_engine: bool = True) -> str:
    """The OCR text `lfm_vqa_prompt` quotes for `question` ("" when it says no text was found): `clean_ocr_page`, then
    `smart_ocr_excerpt`. `query_image(include_context=true)` reports exactly this string."""
    return smart_ocr_excerpt(clean_ocr_page(question, ocr_text, english_engine=english_engine), question)


def lfm_vqa_prompt(question: str, ocr_text: str, *, english_engine: bool = True) -> str:
    """The prompt LFM gets for a text question: the `ocr` reading in front (`clean_ocr_page`, then
    `smart_ocr_excerpt`), VQA_TEXT_SUFFIX after (VisionBench `vqa_gate_v8_screen.arm_prompt` for arm NE, whose
    unchanged pages are `vqa_gate_v1.ocr_prompt` with VERBATIM_PREFIX / VERBATIM_SUFFIX, Gate V5's, byte for byte).
    `english_engine` is whether the reading came from PP-OCRv6 English (see `clean_ocr_page`)."""
    quoted = vqa_ocr_quote(question, ocr_text, english_engine=english_engine)
    if not quoted:
        return "An OCR pass found no readable text in this image.\n" + question + VQA_TEXT_SUFFIX
    return f'{VQA_OCR_PREFIX}"{quoted}"\n' + question + VQA_TEXT_SUFFIX


def _english_ocr(app: AppContext) -> bool:
    """Whether `app.ocr_engine` is PP-OCRv6 English (the engine that sets `sharpened_pass`), not EasyOCR."""
    return bool(getattr(getattr(app, "ocr_engine", None), "sharpened_pass", False))


def text_question_readings(app: AppContext, images: Sequence[Image], *questions: str) -> list[dict[str, Any]] | None:
    """The one `ocr` reading `vqa_answers` would run for any of `questions`, or None when none is routed to it (or no
    answerer carries it). A failed read returns None so `vqa_answers` retries it inside its own fallback."""
    if app.answerer is None or not any(_TEXT_QUESTION_RE.search(q) for q in questions):
        return None
    try:
        return ocr_pages(app, images, sharpened=False, lfm_read=False)
    except MODEL_UNAVAILABLE:
        return None


def vqa_answers(
    app: AppContext,
    images: Sequence[Image],
    question: str,
    *,
    ocr_readings: Sequence[dict[str, Any]] | None = None,
    presence_check: bool = True,
    route_as: str | None = None,
    context: list[dict[str, Any]] | None = None,
    signals: list[dict[str, Any]] | None = None,
) -> list[str]:
    """`query_image`'s answers: LFM2.5-VL-3B ONNX (`app.answerer`), a text question carrying the `ocr` reading, an
    unrouted What/Which/Who/Where question the presence check first (`presence_prompts`, unless `presence_check` is
    false); Moondream2 (`app.vqa`) without an answerer or when LFM cannot load or is refused for memory. `ocr_readings`,
    one per image, stands in for the reading a text question would otherwise run. `route_as` routes `question` as that
    question would be routed (`check_consistency`'s control, "Looking carefully ...: {q}", is routed as `q`: the
    What/Which/Who/Where lookup pattern is anchored at the start, so the control itself never matched it).

    `context`, when a list is passed, is filled with one record per image of what the answering model was given
    (`vqa_context`), only for the path that produced the answers. It never changes a prompt or an answer.
    `signals`, likewise, gets `{"prompt", "probs"}` per image when LFM2.5-VL answered (the inputs `vqa_confidence`
    needs); it is left empty for Moondream2 and for an answerer without `answer_with_probs`."""
    used: list[dict[str, Any]]
    fallback = False  # LFM2.5-VL raised, so Moondream2 answers in its place (`context`'s `fallback`)
    if app.answerer is not None:
        try:
            if _TEXT_QUESTION_RE.search(route_as if route_as is not None else question):
                if ocr_readings is None:
                    ocr_readings = ocr_pages(app, images, sharpened=False, lfm_read=False)
                english = _english_ocr(app)
                prompts = [lfm_vqa_prompt(question, p["text"], english_engine=english) for p in ocr_readings]
                used = [_ocr_context(question, p["text"], english_engine=english) for p in ocr_readings]
            elif presence_check and presence_checked(question):
                replies, prompts = presence_prompts(app.answerer, images, question)
                used = [
                    {"route": "presence_check", "presence_check": {"reply": r, "said_absent": _polarity(r) == "no"}}
                    for r in replies
                ]
            else:
                prompts = [question] * len(images)
                used = [{"route": "question_only"} for _ in images]
            with_probs = getattr(app.answerer, "answer_with_probs", None)
            if signals is not None and with_probs is not None:
                pairs = with_probs(list(images), prompts)
                answers = [a for a, _ in pairs]
                signals[:] = [{"prompt": pr, "probs": pb} for pr, (_, pb) in zip(prompts, pairs, strict=True)]
            else:
                answers = app.answerer.answer(list(images), prompts)
            if context is not None:
                context[:] = [{**u, "model": VQA_CONTEXT_MODEL_LFM} for u in used]
            return answers
        except MODEL_UNAVAILABLE as exc:
            logger.warning(f"LFM2.5-VL ONNX unavailable ({exc}); answering with Moondream2")
            fallback = True
    answers = app.vqa.query(list(images), question)
    if context is not None:
        record: dict[str, Any] = {"route": "question_only", "model": VQA_CONTEXT_MODEL_MOONDREAM}
        if fallback:
            record["fallback"] = True
        context[:] = [dict(record) for _ in images]
    return answers


#: `context_used.model` values (`query_image(include_context=true)`).
VQA_CONTEXT_MODEL_LFM: Final = "LFM2.5-VL-3B"
VQA_CONTEXT_MODEL_MOONDREAM: Final = "Moondream2"


def _ocr_context(question: str, reading: str, *, english_engine: bool) -> dict[str, Any]:
    """`context_used` for a question routed to the OCR context: the exact text quoted in the prompt ("" when the
    prompt said no readable text was found), its word count, and whether the 160-word excerpt rule cut it."""
    quoted = vqa_ocr_quote(question, reading, english_engine=english_engine)
    cleaned = clean_ocr_page(question, reading, english_engine=english_engine)
    joined = " / ".join(line.strip() for line in cleaned.splitlines() if line.strip()).split()
    return {
        "route": "ocr_text",
        "ocr": {
            "text": quoted,
            "words": sum(w not in {"/", "..."} for w in quoted.split()),
            "excerpted": len(joined) > VQA_OCR_WORDS,
        },
    }


def _text_line_key(line: str) -> str:
    return re.sub(r"\W+", " ", line.lower()).strip()


def deep_crops(text: str) -> int:
    """Moondream2's crop cap for `caption(deep=true)` on a page whose `ocr` text is `text` (see DEEP_CROPS)."""
    return DEEP_CROPS_TEXT if len(text.split()) >= DEEP_TEXT_WORDS else DEEP_CROPS


def visible_text_line(text: str, max_words: int = CAPTION_TEXT_WORDS) -> str:
    """The `ocr` engine's text as one caption sentence, or "" for a text-free page.

    Lines keep their reading order, joined with " / " and cut at `max_words` words (each
    separator counts as one), and are quoted so a caller can tell verbatim text from the
    captioner's own words. A line is dropped if, lower-cased with punctuation as spaces, it
    is under 2 characters or repeats an earlier line. A cut line says how many words it left
    out, since `ocr` has them all.
    """
    parts = _visible_text_parts(text, max_words)
    if parts is None:
        return ""
    shown, cut = parts
    if cut:
        return f'Visible text: "{shown}…" ({cut} more words not shown; ocr returns the full text).'
    return f'Visible text: "{shown}".'


def _visible_text_parts(text: str, max_words: int = CAPTION_TEXT_WORDS) -> tuple[str, int] | None:
    """`visible_text_line`'s quoted text and the words it left out, or None for a text-free page."""
    lines, seen = [], set()
    for line in text.splitlines():
        key = _text_line_key(line)
        if len(key.replace(" ", "")) < 2 or key in seen:
            continue
        seen.add(key)
        lines.append(line.strip())
    if not lines:
        return None
    words = " / ".join(lines).split()
    shown = " ".join(words[:max_words]).rstrip(" /")
    return shown, sum(word != "/" for word in words[max_words:])


def visible_text_info(text: str, max_words: int = CAPTION_TEXT_WORDS) -> dict[str, int] | None:
    """`caption(structured=true)`'s `visible_text_info`: words the text line shows and leaves out (None: no line)."""
    parts = _visible_text_parts(text, max_words)
    if parts is None:
        return None
    shown, cut = parts
    return {"words_shown": sum(word != "/" for word in shown.split()), "words_omitted": cut}


#: `caption`'s text line when the OCR engine could not load. Said rather than dropped: no line means an image has no text.
CAPTION_TEXT_UNREAD: Final = "Visible text: not read, because the OCR engine could not load (server_status says why)."

#: `caption(structured=true)`'s `caption_model`, by the captioner that wrote the prose.
CAPTION_MODEL_LFM: Final = "LFM2.5-VL-3B (ONNX)"
CAPTION_MODEL_LFM_DEEP: Final = "LFM2.5-VL-3B (bf16, deep)"
CAPTION_MODEL_MOONDREAM_DEEP: Final = "Moondream2 (deep fallback)"
CAPTION_MODEL_FLORENCE: Final = "Florence-2-large (fallback)"


def caption_parts(
    app: AppContext, images: Sequence[Image], *, deep: bool = False, image_type: bool = True, read_text: bool = True
) -> tuple[list[str], list[str], list[str]]:
    """`caption`'s pieces per image: the prose, the `Visible text:` line and the `Image type:` prefix (each "" when
    absent). Shared by the `caption` tool and `batch_analyze_images`' "caption", so both run the shipped pipeline.
    `image_type` should be false for a cropped `region`: the type line was measured on whole images."""
    captions, lines, types, _ = caption_parts_with_regions(
        app, images, deep=deep, image_type=image_type, read_text=read_text
    )
    return captions, lines, types


def caption_parts_with_regions(
    app: AppContext,
    images: Sequence[Image],
    *,
    deep: bool = False,
    image_type: bool = True,
    read_text: bool = True,
    regions: bool = False,
    meta: list[dict[str, Any]] | None = None,
) -> tuple[list[str], list[str], list[str], list[list[dict[str, Any]]]]:
    """`caption_parts` plus each page's `ocr` first-reading spans (`[{text, box}, ...]`; empty lists unless
    `regions`). `caption(verify_text=true)` checks the prose against these spans: the reading the text line is built
    from, so with `read_text` on it costs nothing more (Wave 1 CAP-1, VisionBench `wave1_cap1_screen.py`: key phrases
    in the spans 54.9 -> 74.2% against Florence-2's `<OCR_WITH_REGION>`, correction precision level, 1.9 s vs 12.4 s).

    `meta`, when a list is passed, is filled with one record per image of what made the caption (`caption_model`,
    `image_type_detail` with CLIP's probability, `visible_text_info`): `caption(structured=true)`'s fields. It never
    changes a caption (Output_And_Ingestion_Plan step 11)."""
    images = list(images)
    type_details: list[dict[str, Any] | None] = [None] * len(images)
    types = [""] * len(images)
    lfm_default = False
    # Moondream2's `deep` (the fallback) reads the text first: a text-heavy page keeps 12 crops (DEEP_CROPS).
    moondream_deep = deep and app.deep_captioner is None
    pages: list[dict[str, Any]] = [{"text": "", "text_regions": []} for _ in images]
    unread = False
    if read_text or moondream_deep or regions:
        try:
            pages = ocr_pages(app, images, sharpened=False, lfm_read=False)
        except MODEL_UNAVAILABLE as exc:
            # `verify_text` needs the reading: checked against nothing, every quote would come back as wrong.
            if regions:
                raise
            logger.warning(f"The OCR engine is unavailable ({exc}); caption without the text line")
            unread = True
    page_texts: list[str] = [page["text"] for page in pages]
    page_regions = [
        [{"text": r["text"], "box": [int(v) for v in r["box"]]} for r in page["text_regions"]] if regions else []
        for page in pages
    ]
    if deep and app.deep_captioner is not None:
        captions = app.deep_captioner.caption(images)
        model = CAPTION_MODEL_LFM_DEEP
    elif deep:
        crops = [deep_crops(t) for t in page_texts]
        captions = app.vqa.caption(images, length="long", max_crops=crops)
        model = CAPTION_MODEL_MOONDREAM_DEEP
    elif app.captioner is not None:
        try:
            captions = app.captioner.caption(images)
            lfm_default = True
            model = CAPTION_MODEL_LFM
        except MODEL_UNAVAILABLE as exc:
            # No network for the first download, or no onnxruntime: the caption before 2026-10-23.
            logger.warning(f"LFM2.5-VL ONNX unavailable ({exc}); caption falls back to Florence-2")
            captions = app.florence2.caption(images, CaptionLevel.MORE_DETAILED)
            model = CAPTION_MODEL_FLORENCE
    else:
        captions = app.florence2.caption(images, CaptionLevel.MORE_DETAILED)
        model = CAPTION_MODEL_FLORENCE
    # The type line was measured on the LFM default caption (round 21) and on LFM `deep` (Wave 1 CAP-4, VisionBench
    # `wave1_cap4_deep_type.py`: round 21 +1.7, CI 0.9 to 2.7), not on a region, Florence-2's or Moondream2's `deep`.
    # A CLIP that cannot load drops the line, never the caption.
    lfm_deep = deep and app.deep_captioner is not None
    if (lfm_default or lfm_deep) and image_type:
        try:
            picks = image_type_picks(app, images)
            types = [f"Image type: {label}." for label, _ in picks]
            type_details = [{"label": label, "probability": round(prob, 4)} for label, prob in picks]
        except MODEL_UNAVAILABLE as exc:
            logger.warning(f"CLIP unavailable ({exc}); caption without the image type line")
    texts = page_texts if read_text else [""] * len(captions)
    # A captioner can emit U+FFFD for a split multi-byte character; mend it from the page's text.
    captions = [repair_replacement_chars(c, t) for c, t in zip(captions, texts, strict=True)]
    # Appended after any verify step, so `verify_text` checks only the prose's own
    # quotes, never the verbatim line.
    lines = [visible_text_line(t) for t in texts] if read_text else [""] * len(captions)
    if unread and read_text:
        lines = [CAPTION_TEXT_UNREAD] * len(captions)
    if meta is not None:
        records: list[dict[str, Any]] = []
        for detail, text in zip(type_details, texts, strict=True):
            record: dict[str, Any] = {"caption_model": model}
            if detail is not None:
                record["image_type_detail"] = detail
            info = visible_text_info(text) if read_text else None
            if info is not None:
                record["visible_text_info"] = info
            records.append(record)
        meta[:] = records
    return captions, lines, types, page_regions


def verify_objects(app: AppContext, image: Image, caption_text: str) -> dict[str, Any]:
    """`caption(verify_objects=true)` for one image: each COCO object the prose names (`caption_objects.mentioned`)
    queried by category name with SAM 3 at LOCATE_BOX_THRESHOLD. Wave 1 CAP-3 (VisionBench `wave1_cap3_screen.py`,
    confirmed on fresh `coco_chair3` by `wave1_cap3_confirm.py`): a named object SAM 3 boxes nothing for was invented
    92.7% of the time vs 6.7% for a boxed one; 46.9% of inventions flagged, 0.5% of present objects. Photos only (the
    router's pixel test): on flat images the flag was not measured. Never Grounding DINO: it was not measured."""
    from fusion_vision_mcp.caption_objects import mentioned
    from fusion_vision_mcp.routing import choose_count_backend

    named = sorted(mentioned(caption_text))
    out: dict[str, Any] = {"verified_objects": [], "unverified_objects": [], "objects_checked": named}
    if choose_count_backend(image).backend != "grounding_dino":
        out["objects_checked"] = []
        out["verify_objects_note"] = VERIFY_OBJECTS_FLAT_NOTE
        return out
    locator = getattr(app, "locator", None)
    try:
        if locator is None:
            raise OSError("no SAM 3 locator")
        boxes: dict[str, Any] = {}
        for noun in named:
            hit = locator.detect_objects([image], noun, threshold=LOCATE_BOX_THRESHOLD)[0]
            found = hit["count"] > 0
            out["verified_objects" if found else "unverified_objects"].append(noun)
            if found and hit.get("bboxes"):
                # The boxes SAM 3 already returned (Output_And_Ingestion_Plan step 11); highest score first.
                top = [round(float(v), 1) for v in hit["bboxes"][0]]
                scores = hit.get("scores")
                boxes[noun] = {
                    "top_box": top,
                    "top_box_norm": _norm_boxes([top], image.width, image.height)[0],
                    "top_score": round(float(scores[0]), 4) if scores else None,
                    "candidate_count": hit["count"],
                }
        if boxes:
            out["verified_object_boxes"] = boxes
            out["image_size"] = [image.width, image.height]
    except MODEL_UNAVAILABLE as exc:
        logger.warning(f"SAM 3 unavailable ({exc}); verify_objects skipped")
        return {"verified_objects": [], "unverified_objects": [], "objects_checked": [],
                "verify_objects_note": VERIFY_OBJECTS_UNAVAILABLE_NOTE}  # fmt: skip
    out["verify_objects_note"] = VERIFY_OBJECTS_NOTE
    return out


def caption_with_text(caption_text: str, line: str, kind: str) -> str:
    """One caption as `caption` returns it: `Image type:` prefix, prose, then the `Visible text:` line."""
    caption_text = f"{caption_text.rstrip()} {line}" if line else caption_text
    return f"{kind} {caption_text}" if kind else caption_text


def missing_argument(operation: str, *, question: str, object_name: str) -> str | None:
    """Why a `batch_analyze_images` call cannot run: the argument its operation needs is blank. None when it can."""
    if operation in ("detect", "count") and not object_name.strip():
        return f"object_name is required for the {operation!r} operation"
    if operation == "query" and not question.strip():
        return "question is required for the 'query' operation"
    return None


def _dispatch(app: AppContext, operation: str, images: list[Image], *, question: str, object_name: str) -> Any:
    """Routes a `batch_analyze_images` operation to the right processor call."""
    if missing := missing_argument(operation, question=question, object_name=object_name):
        raise ValueError(missing)
    if operation == "caption":
        # The `caption` tool's default pipeline (since 2026-12-02; Florence-2 alone before).
        return [caption_with_text(*parts) for parts in zip(*caption_parts(app, images), strict=True)]
    if operation == "ocr":
        # Must match the `ocr` tool exactly -- see `ocr_pages`.
        return [page["text"] for page in ocr_pages(app, images, ascii_map=True, second_reader=True)]
    if operation == "detect":
        # Same policy as the `detect_objects` tool, or a batch returns different boxes.
        detections = execute_detection(
            app,
            images,
            object_name,
            backend_preference="auto",
            threshold=DETECT_BOX_THRESHOLD,
            adaptive_threshold=False,
            locate=True,
        )
        for image, result in zip(images, detections, strict=True):
            add_box_trust(result)
            add_image_geometry(image, result)
        return detections
    if operation == "dense_caption":
        return dense_regions(app, images)
    if operation == "query":
        # `query_image`'s default shape (since Output_And_Ingestion_Plan step 6, 2026-12-07; bare strings before).
        used: list[dict[str, Any]] = []
        signals: list[dict[str, Any]] = []
        answers = vqa_answers(app, images, question, context=used, signals=signals)
        confidences = answer_confidences(question, answers, signals)
        return [
            {"answer": a, **answer_metadata(question, a, u), **({"answer_confidence": c} if c is not None else {})}
            for a, u, c in zip(answers, used, confidences, strict=True)
        ]
    if operation == "count":
        # The `count_objects` tool at its defaults (since 2026-12-02; Grounding DINO's tally alone before), without the
        # silhouette check: batching is the throughput path, and the check would pull SAM2 in behind the caller's back
        # once per collapsed image. So no `silhouette`, `consensus` or `estimates` fields.
        counts = execute_detection(
            app,
            images,
            object_name,
            backend_preference="auto",
            threshold=COUNT_BOX_THRESHOLD,
            adaptive_threshold=True,
            candidates_floor=COUNT_RANGE_FLOOR,
            drop_group_box=True,
            flat_detector=getattr(app, "box_counter", None) is None,
        )
        for image, result in zip(images, counts, strict=True):
            count_report(app, image, object_name, result)
            add_image_geometry(image, result)
        return counts
    raise ValueError(f"Unknown operation: {operation!r}")


def _pick_primary_subject(regions: dict[str, Any], image_size: tuple[int, int]) -> list[int] | None:
    """Picks the most prominent region from `dense_region_caption`'s output.

    Scores each box by area weighted toward the image center, since the most
    prominent subject in a photo is usually both large and roughly centered.
    Returns None if no regions were found.
    """
    boxes = regions.get("bboxes") or []
    if not boxes:
        return None

    width, height = image_size
    diagonal = math.hypot(width, height)

    def score(box: list[float]) -> float:
        x0, y0, x1, y1 = box
        area = max(x1 - x0, 0) * max(y1 - y0, 0)
        distance = math.hypot((x0 + x1) / 2 - width / 2, (y0 + y1) / 2 - height / 2)
        centrality = 1 - min(distance / diagonal, 1.0) if diagonal else 1.0
        return area * centrality

    return [int(v) for v in max(boxes, key=score)]


_NONE_ANSWER_RE: Final[re.Pattern[str]] = re.compile(QUERY_NONE_ANSWER_PATTERN)


def answer_reliability(question_text: str, answer: str) -> dict[str, Any]:
    """`kind`, `kind_reliability` and, for a "there is none" answer, `note`: what `query_image` adds to each answer.

    Metadata only; the answer is untouched. The figures are `constants.QUERY_KIND_RELIABILITY`'s (round 32, by the
    kind `question.question_kind` gives; a kind that missed the 90% precision floor reports "other"). The note is
    only for a question that is not yes/no.
    """
    kind = QUERY_KIND_REPORTED[question.question_kind(question_text)]
    out: dict[str, Any] = {"kind": kind, "kind_reliability": dict(QUERY_KIND_RELIABILITY[kind])}
    if kind != "yes_no" and _NONE_ANSWER_RE.search(answer.lower()):
        out["note"] = (
            f"An answer saying there is none was right {QUERY_NONE_ANSWER_PCT}% of the time "
            f"({QUERY_NONE_ANSWER_RIGHT} of {QUERY_NONE_ANSWER_N} {QUERY_NONE_ANSWER_BASIS}); "
            "it is still a small model's answer."
        )
    return out


#: `query_image`'s note when Moondream2 answered (Output_And_Ingestion_Plan step 6): `kind_reliability` and the
#: "there is none" figure were measured on LFM2.5-VL with its OCR routing and presence check, none of which ran.
VQA_MOONDREAM_NOTE: Final = (
    "Moondream2 answered (LFM2.5-VL was not available), without the OCR reading or the presence check; the "
    "reliability figures this tool quotes were measured on LFM2.5-VL, so none is given for this answer."
)


def answer_metadata(question_text: str, answer: str, used: dict[str, Any] | None) -> dict[str, Any]:
    """What `query_image` (and `batch_analyze_images`' "query") adds to an answer, by the model that gave it.

    `used` is the answer's `vqa_answers(context=...)` record. LFM2.5-VL (or no record): `answer_reliability`.
    Moondream2: `kind`, `model`, `fallback` when LFM failed to load, and `VQA_MOONDREAM_NOTE` instead of the figures.
    """
    if used is None or used.get("model") != VQA_CONTEXT_MODEL_MOONDREAM:
        return answer_reliability(question_text, answer)
    out: dict[str, Any] = {"kind": QUERY_KIND_REPORTED[question.question_kind(question_text)], "model": used["model"]}
    if used.get("fallback"):
        out["fallback"] = True
    out["note"] = VQA_MOONDREAM_NOTE
    return out


def presence_found(answer_yes: bool, detect_found: bool | None, count: int | None) -> bool:
    """`verify_presence`'s decision (Q2 arm B, VisionBench `q2f_gate._verify`): keep a yes iff detect_objects boxed the
    thing or count_objects counted 1+. A check that errored (None) fails open: the yes stands."""
    if not answer_yes:
        return False
    if detect_found is None or detect_found:
        return True
    return count is None or count >= 1


def verify_presence(app: AppContext, image: Image, question_text: str, answer: str) -> dict[str, Any] | None:
    """`query_image(verify_presence=true)` on one image: None when the question is not "Is/Are there X?" or the answer
    is not yes; otherwise `{"answer": final answer, "presence": {...}}`.

    The checks are `detect_objects` and `count_objects` exactly as those tools run at their defaults, in that order,
    `count_objects` only when `detect_objects` boxed nothing (the Q2-F gate's calls). An error in either is recorded and
    fails open.
    """
    target = question.presence_target(question_text)
    if target is None or _polarity(answer) != "yes":
        return None
    info: dict[str, Any] = {"target": target, "model_answer": answer, "figures": dict(VERIFY_PRESENCE_FIGURES)}
    detect_found: bool | None
    try:
        det = execute_detection(
            app,
            [image],
            target,
            backend_preference="auto",
            threshold=DETECT_BOX_THRESHOLD,
            adaptive_threshold=False,
            locate=True,
        )[0]
        detect_found = bool(det.get("bboxes"))
        info["detect_objects"] = {
            "found": detect_found,
            "boxes": len(det.get("bboxes") or []),
            "detector": det.get("detector"),
        }
    except Exception as exc:  # noqa: BLE001 - the gate's rule: a failed check fails open, and says so
        detect_found = None
        info["detect_objects"] = {"error": repr(exc)[:300]}
    count: int | None = None
    if detect_found is False:
        try:
            res = execute_detection(
                app,
                [image],
                target,
                backend_preference="auto",
                threshold=COUNT_BOX_THRESHOLD,
                adaptive_threshold=True,
                candidates_floor=COUNT_RANGE_FLOOR,
                drop_group_box=True,
            )[0]
            finish_count(
                app,
                image,
                target,
                res,
                threshold=COUNT_BOX_THRESHOLD,
                adaptive_threshold=True,
                lfm_check=True,
                agreement=True,
                box_count=True,
                # SAM 3 boxed nothing at 0.125 just now, so crowd_range's SAM 3 call at 0.3 would too: skip it.
                sam3_count=0 if info["detect_objects"].get("detector") == "sam3" else None,
            )
            count = int(res.get("count") or 0)
            info["count_objects"] = {"count": count, "count_basis": res.get("count_basis")}
        except Exception as exc:  # noqa: BLE001 - fails open, recorded
            info["count_objects"] = {"error": repr(exc)[:300]}
    found = presence_found(True, detect_found, count)
    info["verified"] = found
    return {"answer": answer if found else VERIFY_PRESENCE_NO.format(target=target), "presence": info}


#: `crop_check.count_reliability` when the crop check lowered the count (step 7): why `count_reliability` is absent.
CROP_CHECK_RELIABILITY_NOTE: Final = (
    "not given: the crop check lowered this count, and no exact rate was measured for a count it lowered"
)


def count_reliability(result: dict[str, Any]) -> dict[str, Any] | None:
    """`count_objects`' `count_reliability`: how often a count this size was exact (`COUNT_RELIABILITY_BY_REPORTED`).

    Photo counts at the defaults only (the path round 26 measured); a flat count, a count of 0 and a count after any
    non-default setting carry none. Metadata only: `count` is untouched.
    """
    count = result.get("count")
    detector = _count_path(result)
    if not isinstance(count, int) or count < 1:
        return None
    if (result.get("crop_check") or {}).get("boxes_dropped"):
        return None  # a count the crop check lowered: none of the tables measured it (step 7)
    key = "4+" if count >= 4 else str(count)
    if result.get("count_basis") == "lfm3_boxes" and detector in COUNT_RELIABILITY_LFM3:
        pct, n = COUNT_RELIABILITY_LFM3[detector][key]
        pct_all, n_all = COUNT_RELIABILITY_LFM3_ALL[detector][key]
        return {
            "reported": key,
            "exact_pct": pct,
            "n": n,
            "exact_pct_including_absent": pct_all,
            "n_including_absent": n_all,
            "basis": COUNT_RELIABILITY_LFM3_BASIS[detector],
        }
    if detector != "grounding_dino":
        return None
    pct, n = COUNT_RELIABILITY_BY_REPORTED[key]
    return {"reported": key, "exact_pct": pct, "n": n, "basis": COUNT_RELIABILITY_BASIS}


def add_box_trust(result: dict[str, Any]) -> None:
    """`detect_objects`' `trust`, index-aligned with `bboxes`: "top" for the first (best-scoring) box, "candidate" for
    the rest, plus `top_box_reliability` when SAM 3 produced them (the detector the figure was measured on).
    Metadata only."""
    boxes = result.get("bboxes") or []
    if not boxes:
        return
    result["trust"] = ["top"] + ["candidate"] * (len(boxes) - 1)
    if result.get("detector") == "sam3":
        low, high = DETECT_TOP_BOX_PCT
        result["top_box_reliability"] = {"pct_low": low, "pct_high": high, "basis": DETECT_TOP_BOX_BASIS}


def _norm_boxes(boxes: Sequence[Sequence[float]], width: int, height: int) -> list[list[int]]:
    """`boxes` ([x1, y1, x2, y2] in pixels) on a 0-1000 grid per axis, rounded and clamped."""

    def scale(v: float, size: int) -> int:
        return min(1000, max(0, round(float(v) * 1000 / size))) if size else 0

    return [[scale(x1, width), scale(y1, height), scale(x2, width), scale(y2, height)] for x1, y1, x2, y2 in boxes]


def add_masks(app: AppContext, image: Image, result: dict[str, Any]) -> list[NDArray[np.bool_]]:
    """`detect_objects(masks=true)`: a SAM2 mask for each box (prompted with the box as int pixels, as
    `spatial_relations` does), as COCO RLE in `masks`, index-aligned with `bboxes`, plus `mask_format`. Additive: no
    existing key changes. Track N 1a (VisionBench `masks_export_gate.py`): SAM2 over SAM 3's own masks on the user's
    decision (2026-12-19), since SAM 3's masks on candidate boxes spilled outside their box (84% inside vs SAM2's 98%)
    for 0.014 more IoU."""
    boxes = result.get("bboxes") or []
    result["mask_format"] = MASK_FORMAT
    if not boxes:
        result["masks"] = []
        return []
    with image.convert("RGB") as rgb:
        segments = app.segmenter.segment(rgb, [[int(v) for v in b] for b in boxes])
    result["masks"] = [rle_encode(m) for m in segments]
    return segments


def add_cutouts(
    app: AppContext, image: Image, result: dict[str, Any], segments: Sequence[NDArray[np.bool_]] | None = None
) -> None:
    """`detect_objects(cutouts=true)`: an RGBA PNG per box (the first `CUTOUT_MAX`, later entries null), its alpha the
    SAM2 mask refined by ViTMatte, or the mask itself as the fallback (`cutouts.cutout_alpha`). `cutouts` is
    index-aligned with `bboxes`: {path, box (where the crop sits, [x1, y1, x2, y2] end-exclusive), alpha ("vitmatte" or
    "raw_mask"), fallback_reason when the mask was used}. `segments` are `add_masks`' masks for these boxes, if it ran;
    otherwise SAM2 runs here. Additive: no existing key changes (Track N 1b)."""
    boxes = result.get("bboxes") or []
    result["cutout_format"] = CUTOUT_FORMAT
    todo = boxes[:CUTOUT_MAX]
    if not todo:
        result["cutouts"] = [None] * len(boxes)
        return
    with image.convert("RGB") as rgb:
        if segments is None or len(segments) < len(todo):
            segments = app.segmenter.segment(rgb, [[int(v) for v in b] for b in todo])
        out = [make_cutout(app, rgb, np.asarray(mask, bool)) for mask in segments[: len(todo)]]
    result["cutouts"] = out + [None] * (len(boxes) - len(todo))


def make_cutout(app: AppContext, rgb: Image, mask: NDArray[np.bool_]) -> dict[str, Any] | None:
    """One cutout (`add_cutouts`' entry): {path, box, alpha, fallback_reason?}, or None for an empty mask."""
    from fusion_vision_mcp.annotator import save_cutout
    from fusion_vision_mcp.cutouts import cutout_alpha, rgba_cutout

    alpha, source, reason = cutout_alpha(rgb, mask, app.matter)
    made = rgba_cutout(rgb, alpha)
    if made is None:
        return None
    entry: dict[str, Any] = {"path": save_cutout(made[0]), "box": made[1], "alpha": source}
    if reason is not None:
        entry["fallback_reason"] = reason
    return entry


def closeness_map(inverse: NDArray[np.float32]) -> NDArray[np.float64]:
    """Inverse depth rescaled so the image's `DEPTH_CLOSENESS_PERCENTILES` become 0 and 1, clipped: 1 = nearest."""
    lo, hi = np.percentile(inverse, DEPTH_CLOSENESS_PERCENTILES)
    span = float(hi - lo)
    if span <= 0:
        return np.zeros(inverse.shape)
    out: NDArray[np.float64] = np.clip((inverse.astype(np.float64) - lo) / span, 0, 1)
    return out


def _ranks(values: list[float]) -> list[int]:
    """1 = nearest (highest closeness); ties share the order they were given in."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    ranks = [0] * len(values)
    for r, i in enumerate(order, 1):
        ranks[i] = r
    return ranks


def depth_report(
    app: AppContext,
    image: Image,
    boxes: Sequence[Sequence[float]] | None,
    points: Sequence[Sequence[float]] | None,
    depth_map: bool,
) -> dict[str, Any]:
    """`estimate_depth`: DPT-Hybrid's relative depth for one image. `boxes` get the median closeness over the box
    (clipped to the image), `points` the closeness at the pixel, each with `rank` (1 = nearest among its kind);
    `depth_map` writes the closeness map as a greyscale PNG (white = nearest). Box ranking was measured by depth round 47
    and pixel pairs by Stage 0: `reliability` gives both."""
    from PIL import Image as PILImage

    from fusion_vision_mcp.annotator import save_depth_map

    if app.depth is None:
        raise ValueError("depth estimation is unavailable in this server")
    w, h = image.width, image.height
    close = closeness_map(app.depth.inverse_depth(image))
    out: dict[str, Any] = {"image_size": [w, h], "model": "dpt-hybrid-midas"}
    if boxes:
        vals = []
        for b in boxes:
            x1, y1 = max(0, math.floor(b[0])), max(0, math.floor(b[1]))
            x2, y2 = min(w, math.ceil(b[2])), min(h, math.ceil(b[3]))
            vals.append(round(float(np.median(close[y1:y2, x1:x2])), 3))
        out["boxes"] = [
            {"box": list(b), "closeness": v, "rank": r} for b, v, r in zip(boxes, vals, _ranks(vals), strict=True)
        ]
    if points:
        vals = [round(float(close[int(p[1]), int(p[0])]), 3) for p in points]
        out["points"] = [
            {"point": list(p), "closeness": v, "rank": r} for p, v, r in zip(points, vals, _ranks(vals), strict=True)
        ]
    if depth_map:
        gray = PILImage.fromarray(np.round(close * 255).astype(np.uint8), mode="L")
        out["depth_map_path"] = save_depth_map(gray)
    out["reliability"] = DEPTH_RELIABILITY
    out["note"] = DEPTH_NOTE
    return out


def segment_prompted(
    app: AppContext,
    image: Image,
    box: list[float] | None,
    points: list[list[float]] | None,
    cutout: bool = False,
) -> dict[str, Any]:
    """`segment`: SAM2 on a box and/or clicks (all on the object), no name; the prompt checked and clipped by the tool.
    Returns the mask as COCO RLE, SAM2's own `predicted_iou`, the measured `reliability` for the prompt kind, the
    mask's box and area share, `image_size`, and with `cutout` an RGBA cutout as `detect_objects(cutouts=true)` makes.
    `Sam2.segment_prompt` is the code VisionBench `prompted_segment_gate.py` measured."""
    w, h = image.width, image.height
    ibox = _clip_pixel_box(box, w, h) if box is not None else None
    kind = "box_and_points" if ibox and points else ("box" if ibox else "points")
    with image.convert("RGB") as rgb:
        mask, predicted = app.segmenter.segment_prompt(rgb, points=points or None, box=ibox)
        mask = np.asarray(mask, bool)
        ys, xs = np.nonzero(mask)
        out: dict[str, Any] = {
            "prompt": kind,
            "mask": rle_encode(mask),
            "mask_format": MASK_FORMAT,
            "predicted_iou": round(predicted, 4),
            "reliability": {
                "mean_iou": SEGMENT_RELIABILITY[kind],
                "n": SEGMENT_RELIABILITY_N,
                "basis": SEGMENT_RELIABILITY_BASIS,
            },
            "mask_box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(ys) else None,
            "area_share": round(float(mask.mean()), 4),
            "image_size": [w, h],
        }
        if cutout:
            out["cutout_format"] = CUTOUT_FORMAT
            out["cutout"] = make_cutout(app, rgb, mask)
    return out


def add_image_geometry(image: Image, result: dict[str, Any]) -> None:
    """`image_size` ([width, height]) and `bboxes_norm` (each box on a 0-1000 grid, index-aligned with `bboxes`), so a
    caller can place a box in the frame without knowing the image's size. C1's `detector_boxes` get their own
    `bboxes_norm`. Additive metadata, called last: no existing key changes (Structured_Output_Plan step 1)."""
    width, height = image.width, image.height
    result["image_size"] = [width, height]
    result["bboxes_norm"] = _norm_boxes(result.get("bboxes") or [], width, height)
    held = result.get("detector_boxes")
    if isinstance(held, dict):
        held["bboxes_norm"] = _norm_boxes(held.get("bboxes") or [], width, height)


def dense_regions(app: AppContext, images: Sequence[Image]) -> list[dict[str, Any]]:
    """`dense_region_caption` (and batch "dense_caption"): Florence-2's regions plus `points` (box centres) and
    `image_size`, as every other box-returning tool gives (Output_And_Ingestion_Plan step 12). Additive."""
    results = app.florence2.dense_region_caption(list(images))
    for image, result in zip(images, results, strict=True):
        result["points"] = [[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in result.get("bboxes") or []]
        result["image_size"] = [image.width, image.height]
    return results


def defect_status(anomalies: Sequence[Any]) -> str:
    """`structured_analysis`' one-line status: "flagged for a look" or "not flagged (misses about half ...)". Never a
    verdict: with no anomaly the probe still missed 55.2% of defective images on round 10."""
    return DEFECT_FLAGGED if anomalies else DEFECT_NOT_FLAGGED


def defect_probe_figures() -> dict[str, Any]:
    """The probe's two operating figures (`constants.DEFECT_PROBE_*`), reported beside every structured result."""
    return {
        "caught_pct": DEFECT_PROBE_CATCH_PCT,
        "clean_left_alone_pct": DEFECT_PROBE_CLEAN_LEFT_PCT,
        "n_defective": DEFECT_PROBE_N_DEFECTIVE,
        "n_clean": DEFECT_PROBE_N_CLEAN,
        "basis": DEFECT_PROBE_BASIS,
    }
