"""Model-choice constants and the `CaptionLevel` enum, kept free of torch/transformers.

Split out of the model wrapper modules (`aesthetic.py`, `florence2.py`,
`grounding_dino.py`, `moondream.py`, `sam2.py`) so that `fusion_vision_mcp/__init__.py`
can use these as function-signature defaults -- evaluated at package-import time --
without importing torch and transformers just to answer an MCP `initialize` request.
Each wrapper module still imports its constant(s) from here and re-exports them, so
`from fusion_vision_mcp.sam2 import DEFAULT_SAM2_MODEL` (etc.) keeps working unchanged.
"""

from enum import StrEnum
from typing import Any, Final


class CaptionLevel(StrEnum):
    """Florence-2's task tokens for normal, detailed and more detailed captions."""

    NORMAL = "<CAPTION>"
    DETAILED = "<DETAILED_CAPTION>"
    MORE_DETAILED = "<MORE_DETAILED_CAPTION>"


#: The aesthetic head below was trained on embeddings from this exact CLIP checkpoint;
#: swapping the backbone silently invalidates the head's weights.
DEFAULT_AESTHETIC_MODEL: Final[str] = "openai/clip-vit-large-patch14"

#: `tiny` (~690MB) is the default for the same reason `sam2.1-hiera-small` is: it is
#: the smallest checkpoint that does the job, and the larger `base` roughly triples the
#: download for a marginal gain on the kind of query this server sends.
DEFAULT_GROUNDING_DINO_MODEL: Final[str] = "IDEA-Research/grounding-dino-tiny"

#: Box confidence below which a detection is dropped. Lives here rather than in
#: `grounding_dino.py` (which re-exports it) because `__init__.py` also needs it as a
#: `Protocol` method default, evaluated at package-import time.
#:
#: 0.15 rather than the upstream default of 0.25, chosen by sweeping the whole counting
#: fixture set (`benchmarks/`): it takes exact positives from 8/10 to 9/10 and mean
#: absolute count error from 1.15 to 0.10 while still holding all eight negative
#: controls. Dropping further scores better on positives alone -- 0.125 and 0.10 both
#: reach 10/10 -- but each breaks a negative control, fragmenting a spotted ball into
#: 3-4 objects and a rough-edged rod into 2. That is the failure this project refuses to
#: ship, so 0.15 is the floor: the lowest threshold at which every control still holds.
DEFAULT_BOX_THRESHOLD: Final[float] = 0.15

#: `count_objects`' Grounding DINO score floor on photos (and the batch `count` operation).
#: 0.15 above was chosen on the synthetic fixtures alone, and on real photos it overcounts.
#: VisionBench sprint R (`replacement_gd_tuned.py`, `replacement_gate2.py`, 2026-10-12)
#: chose 0.425 on the tune half, by the most exact counts that still hold all eight negative
#: controls. On the held-out half it took exact counts on real photos from 43.8% to 61.8%
#: (+18.0, 95% CI 14.1 to 22.2). Every control held under both the "petal" and the
#: literal-name prompts; fixture positives went 8/10 -> 7/10. The adaptive threshold
#: still runs on top. Other Grounding DINO callers (spatial relations, structured
#: analysis's part crops) keep 0.15.
COUNT_BOX_THRESHOLD: Final[float] = 0.425

#: `count_objects`' `possibly_more`: Grounding DINO boxes from this floor up to the count threshold
#: that sit neither on (IoU) nor inside (share of their area) a counted box or an already-accepted
#: one, at `COUNT_RANGE_VETO` or more. VisionBench gate C1 (`count_gate_c1.py` option 1, 2026-10-14):
#: the truth lay in [count, count + extras] on 78.6-79.4% of three photo-count sets against 55.6-61.8%
#: exact, and no negative control got an extra. Both values came with the proposal, not from a fit.
COUNT_RANGE_FLOOR: Final[float] = 0.18
COUNT_RANGE_VETO: Final[float] = 0.5

#: `count_objects`' `crowd_range` on photos: Grounding DINO's count runs low on crowds and SAM 3's, at this floor (with
#: `detect_objects`' NMS and envelope filter), runs high, so `[min, max]` of the two brackets the truth; shown when the
#: higher is at least `CROWD_RANGE_SHOW`. VisionBench gate K (`count_range_gate.py`, 2026-10-16, round 17: fresh Open
#: Images photos of 4-30 objects): truth inside 85.9% vs `possibly_more`'s 65.2% (CI +12.0 to +29.3), median width 0.61
#: of the count, shown on 17.5% of counts of 1-3. The 0.3 came from sprint R's tune half; change it, re-run the gate.
CROWD_RANGE_SAM3_FLOOR: Final[float] = 0.3
CROWD_RANGE_SHOW: Final[int] = 4
#: SAM 3 runs for `crowd_range` only when `possibly_more.upper` is at least this (user's choice, 2026-10-27), saving
#: ~7 s on most counts. Replayed (`count_plan_review_check.py`): round 17's crowds held the truth 85.9% -> 80.4%, and
#: 428 of phase 11's 644 photo counts skip SAM 3; picked from four rules on seen sets, so round 26 re-checks it.
CROWD_RANGE_RUN_UPPER: Final[int] = 3
#: `count_objects`' presence checks on photos (`analysis.lfm_count_check`, counting plan Gates 1b/1c/2, 2026-10-28), asked
#: of the LFM2.5-VL-3B ONNX answerer with VQA_SEED. A count of 1 whose box scores under COUNT_CHECK_WEAK becomes 0 when
#: the presence question is answered "no" (V1w); a count of 0 with a distinct candidate box under the threshold becomes
#: 1 when the count question gives 1 or more *and* the presence question "yes" (P1). VisionBench `count_gate_lfm_veto.py`
#: and `count_gate_lfm_presence.py` on seen sets (counts 61.2 -> 70.3%, absent false non-zero 34.6 -> 17.5%, controls
#: 16/16), then `count_gate2_round26.py` on fresh round 26: counts of 1-5 exact 63.9 -> 68.1% (CI 0.8 to 8.4), hard
#: negatives counted non-zero 74.5 -> 69.1%. The prompts, 0.6 and the parse rules were fixed before those runs.
COUNT_CHECK_PRESENCE: Final[str] = "Is there a {name} in this image? Answer yes or no."
COUNT_CHECK_COUNT: Final[str] = "How many {name} are in this image? Answer with a single number."
COUNT_CHECK_WEAK: Final[float] = 0.6
#: `count_objects(vqa_estimate=true)`'s `estimates.vqa` asks LFM2.5-VL COUNT_CHECK_COUNT since 2026-10-29 (counting plan
#: step 2D, VisionBench `count_gate_vqa_estimate.py`, non-inferiority rule fixed before any Moondream2 answer): exact on
#: 457 seen photo counts 64.1% (Moondream2) -> 65.4%, CI -2.6 to 5.3, ~3.8 s vs ~9.1 s. This Moondream2 question is the
#: fallback when LFM cannot load or `--vqa-model moondream` is set.
VQA_COUNT_QUESTION: Final[str] = "How many {name}? Answer with one number."

#: `count_objects`' LFM3 box count (Counting_Improvement_Plan_2 step C1, arm `gate_shipped0_lfm3_boxes`, 2026-11-27):
#: when today's count (detector + `lfm_check`) is 1 or more, LFM3-VL-2B (ONNX, `q8`) is asked for boxes and the count
#: becomes the boxes left without same-label duplicates (`lfm3_boxes`); a zero is never sent. VisionBench
#: `plan_c1_confirm_gate.py` (photos, round 33, n=231: exact 44.6% -> 55.4%, +10.8, CI +6.5 to +15.6) and
#: `plan_c1_flat_confirm.py` (flat, round 35, n=300: 62.0% -> 78.0%, +16.0, CI +11.0 to +21.3; absent objects 88.0%
#: both), on onnxruntime 1.30. Re-run live on onnxruntime 1.32 (2026-12-21, `results/*_ort132.json`), the figures the
#: tool quotes: photos 44.6% -> 54.1% (+9.5, CI +5.2 to +13.9), flat 62.0% -> 78.7% (+16.7, CI +11.7 to +21.7), absent
#: on flat images 88.0% both. Those used the envelope and nested-box filters; the same-label rule that replaced them
#: (2026-12-27, `lfm3_same_label_gate.py`, the same replies) gives photos 55.4%, flat 79.3%, absent 88.0%, and
#: on OpenVINO (`lfm3_openvino`) photos 55.8%, flat 80.7%, absent 88.0%: the figures quoted now
#: (photos 64.1% with the crop check, 148 of 231, reviewed key). The prompts, budgets, decoding and parser are ported
#: verbatim from VisionBench
#: `plan_c0_controls.py` and `lfm3_stage0.py` at `d2a30f4`: a paraphrase is a different arm, so any change means a
#: fresh gate.
LFM3_ONNX_MODEL: Final[str] = "LiquidAI/LFM3-VL-2B-ONNX"
LFM3_ONNX_REVISION: Final[str] = "66c9ffac70c3d986fe762cb59fb82372c58e97a9"
#: Bundle `q8`: the q8 decoder with the fp16 vision encoder.
LFM3_ONNX_FILES: Final[dict[str, str]] = {"decoder": "onnx/decoder_q8.onnx", "vision": "onnx/vision_encoder_fp16.onnx"}
LFM3_ONNX_META_FILES: Final[tuple[str, ...]] = (
    "config.json",
    "processor_config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)
#: The engine `count_objects` uses where OpenVINO is installed (`lfm3_openvino`, 2026-12-27): Intel's int8 export of the
#: same model. The ONNX one above is the fallback. The repository's Python files are left out: nothing runs them.
LFM3_OPENVINO_MODEL: Final[str] = "OpenVINO/LFM3-VL-2B-int8-ov"
LFM3_OPENVINO_REVISION: Final[str] = "af833bde22e1022b4af06245647f1cd3429fd395"
LFM3_OPENVINO_FILES: Final[tuple[str, ...]] = ("*.xml", "*.bin", "*.json", "chat_template.jinja")
#: Speed plan Q4 (2026-12-16, VisionBench `speed_q4_threads.py`): 12 threads gave the same 20/20 box replies as 18
#: and ran 7% faster (paired median x0.928; 24 was x1.104). LFM2.5-VL ONNX (`CAPTION_ONNX_THREADS`) was flat from 12 to 24.
LFM3_ONNX_THREADS: Final[int] = 12
#: The model card's decoding (`generation_config.json`), as Stage 0 ran it.
LFM3_DECODING: Final[dict[str, float]] = {
    "temperature": 0.1,
    "top_p": 1.0,
    "top_k": 50,
    "min_p": 0.0,
    "repeat_penalty": 1.1,
}
LFM3_MAX_GRID_SIDE: Final[int] = 4096
LFM3_BOX_MAX_IMAGE_TOKENS: Final[int] = 512
LFM3_BOX_MAX_ANSWER_TOKENS: Final[int] = 1536
LFM3_BOX_SYSTEM_PROMPT: Final[str] = (
    "When asked for bounding boxes for objects, return a valid JSON array. "
    "Each array item must be an object with: "
    '"bbox_2d": [xmin, ymin, xmax, ymax] normalized integer coordinates in [0, 1000], '
    'and "label": string name of the object. '
    "If no matching objects are present, return []. Return only the JSON array."
)
LFM3_BOX_USER_TEMPLATE: Final[str] = (
    'Locate every {target} in this image. Return a JSON array of objects with "bbox_2d" and "label".'
)

#: C3 (Wave 1, shipped 2026-11-29), `count_objects`' crop check: on a photo count (Grounding DINO path, defaults) of
#: 1 or 2 that `count_agreement` says LFM2.5 disagrees with, each box is cropped (`images.crop_region`) and LFM3-VL-2B
#: is asked COUNT_CROP_CHECK_TEMPLATE. Only on an explicit "NO: <other>" does CLIP (COUNT_CROP_CHECK_CLIP_PROMPTS) vote,
#: and the box is dropped when CLIP rates the asked name below the other name or "something else". Prompts, budgets and
#: parsing are VisionBench `wave1_c3_crop_denial.py` / `step3_c3_gate.py` verbatim; changing any of them needs a fresh
#: set. Gate (round 38, 2026-11-29, rules fixed before the run): look-alike absent objects counted 0 went 43.5 -> 63.0%
#: (+19.5, CI 12.0 to 28.3), present 1-2 exact 89.9 -> 88.4% (one item), no present object sent to 0, C0 controls held
#: (none triggered). It runs on ~24% of absent and ~9% of present photo counts; median 4.4 s added when it runs (the
#: plan's 3.5 s budget was missed; the user accepted it).
COUNT_CROP_CHECK_SYSTEM_PROMPT: Final[str] = (
    "You verify whether a cropped object matches a requested label. Be concise."
)
COUNT_CROP_CHECK_TEMPLATE: Final[str] = (
    "Is this a {name}, or a different object? If it is a {name}, reply YES. "
    "If it is a different object, reply NO: <name of what it is>."
)
COUNT_CROP_CHECK_IMAGE_TOKENS: Final[int] = 256
COUNT_CROP_CHECK_ANSWER_TOKENS: Final[int] = 32
COUNT_CROP_CHECK_CLIP_PROMPTS: Final[tuple[str, str, str]] = ("a {name}", "a {alt}", "something else")

#: P2 (Lagging_Tools Wave 1, shipped 2026-12-04): the crop check also runs on an *agreeing* Grounding DINO count of 1 or
#: 2 when the highest Grounding DINO score among the counted boxes is under COUNT_P2_SCORE_TRIGGER, or SAM 3 at its
#: 0.125 floor (`LOCATE_BOX_THRESHOLD`) boxes nothing (asked only when the score does not already fire). Screened on
#: seen round 38 (+7.7, `wave1_cnt2_screen.py` arm `p2`); fresh gate on round 40 (VisionBench `wave1_p2_gate.py`, rules
#: fixed before the run, 2026-12-03): look-alike absent counted 0 went 55.7 -> 72.9% (+17.2, CI 12.0 to 22.4) on 192
#: photos, present 1-2 exact 93.2 -> 92.4% (one of 118 sent to 0). Shipped source matched the gate on 71 of 71 photos
#: (`wave1_p2_src_parity.py`), adding a median 14.8 s where it did not fire (SAM 3) and 12.4 s where it did.
#: Since 2026-12-29 the crop check runs first and SAM 3 is asked only when a box would go: the same counts, and on round 48's
#: 143 such photos SAM 3 would run on 30, taking the median photo from 19.3 to 11.7 s (from saved timings).
COUNT_P2_SCORE_TRIGGER: Final[float] = 0.55

#: `caption(region=...)`: the caller's box is widened by this share of its width and height on each side, to at
#: least `REGION_MIN_SIDE` px each way, then clipped to the image. Exactly the crop VisionBench gate R measured
#: (`region_inspect_gate.py`, 2026-10-15): on 528 questions about a worker-chosen region, the default caption of the
#: crop named the answer 80.3% of the time against 67.8% for the whole image (+12.5, 95% CI 8.3 to 16.9).
REGION_PAD: Final[float] = 0.15
REGION_MIN_SIDE: Final[int] = 32

#: `classify_image`: each caller label is put through this template and CLIP ranks them by softmax of
#: `logit_scale` x cosine similarity. The template is gate Z's tune choice (`classify_gate.py`, 2026-10-15), and gate
#: Z2 (`classify_gate2.py`, 2026-10-16) measured exactly it: top-1 98.5% vs `query_image`'s 77.5% on 200 fresh
#: species, landmark and style images (CI +15.5 to +27.0). Changing it means re-running the gate on fresh images.
CLASSIFY_TEMPLATE: Final[str] = "a photo of {}"
#: More labels than this is a vocabulary search rather than a choice, and the text batch grows with it.
CLASSIFY_MAX_LABELS: Final[int] = 200

#: `detect_objects`' Grounding DINO score floor, deliberately higher than counting's
#: 0.15: locating a named object has to be able to say "not here". Swept on 143 COCO
#: scenes (VisionBench detect_backend_ab.py), querying each image once for its real
#: category and once for a category COCO says is absent. At 0.15 boxes came back for the
#: absent category on 31% of images; at 0.35 on 2.8%, while still matching Florence-2's
#: recall on scenes of 3 or fewer (66.4% vs 65.7%) and beating it on crowded ones (55.1%
#: vs 35.6%). Florence-2's grounding head boxed the absent category on every image.
#: Precision there is 62.7% against Florence-2's 83.7%: more stray boxes, but scored.
DETECT_BOX_THRESHOLD: Final[float] = 0.35

#: SAM 3 backs `detect_objects` on photographs (`sam3.py`); Grounding DINO at the 0.35 above
#: remains the fallback when SAM 3 cannot be loaded (it is gated on Hugging Face). 0.125 is the
#: threshold VisionBench sprint R chose on the tune half (`replacement_gate1.py`): the best mean of
#: COCO recall, phase 11 recall and 100 minus the plausible-neighbour boxing rate, with absent COCO
#: categories boxed on <= 5% of scenes. Confirmed on the held-out half (`replacement_gate2.py`).
LOCATE_BOX_THRESHOLD: Final[float] = 0.125
DEFAULT_SAM3_MODEL: Final[str] = "facebook/sam3"

DEFAULT_MOONDREAM_MODEL: Final[str] = "vikhyatk/moondream2"
#: Pinned rather than tracking `main`, since this repository ships its model code via
#: `trust_remote_code` and reshapes it between revisions. `2025-06-21` is chosen over the
#: earlier `2025-01-09` pin because it fixed a measured self-consistency failure: asked to
#: count the petals in the sample photo of the time (a paper flower) the old pin answered 12 and then listed 6 colours
#: for them, while this one answers 10 and lists exactly 10.
DEFAULT_MOONDREAM_REVISION: Final[str] = "5d6c926f44e26b07957b0dd315bbedcb4c17a5fe"
#: `Moondream.query` seeds torch's generator with this before each image (speed plan, 2026-12-16): the model samples
#: (temperature 0.5, top-p 0.3), so `measure_framing`'s subject name, busy hint and critique varied run to run. VisionBench
#: `speed_seed_moondream.py` on existing sets: seeded replies repeat 20/20 (unseeded critiques 15/20); subject box
#: IoU>=0.5 83.9 -> 83.9% (224), busy balanced accuracy 75.2 -> 75.2% (77), critique F1 18.1 -> 18.2 (CI -0.1 to +0.4).
MOONDREAM_SEED: Final[int] = 0

#: The `-large` checkpoint is the shipped default: it backs caption, OCR-with-region,
#: grounding and dense-region-caption. `-base` is used only by the CI server test, where
#: load time matters more than quality. Keep benchmarks on this value, or they
#: measure a model that never actually ships.
DEFAULT_FLORENCE2_MODEL: Final[str] = "florence-community/Florence-2-large"

#: Measured on CPU over tiny/small/base-plus: `small` costs ~0.06s more per call
#: and ~34MB more than `tiny` for a better mask, while `base-plus` roughly doubles
#: inference time for a marginal gain. `small` is the middle that earns its keep.
DEFAULT_SAM2_MODEL: Final[str] = "facebook/sam2.1-hiera-small"

#: Spans PP-OCRv6 reads below this confidence are dropped. Unfiltered, it read a lone
#: "S" (0.52) on a text-free photo and "0" (0.57) on a shapes fixture, and turned the last
#: line of a small-text paragraph into "chee o ee s s ns s eg ge." at 0.70. On 200 TextVQA
#: photos, recall is unchanged from no floor up to 0.70 and drops only one item at 0.80, so
#: 0.75 clears all three with margin rather than sitting exactly on the garbage line.
#: Calibrated for PP-OCRv6 only: EasyOCR's scores run lower and mean something different.
OCR_MIN_CONFIDENCE: Final[float] = 0.75

#: On a page `layout.reading_blocks` cuts into strips, PP-OCRv6's detector enlarges a strip no more than it would the whole
#: page, but to at least this many pixels on its short side (so rounding to multiples of 32 does not distort a thin strip).
#: Each strip used to be enlarged to 736 px, up to 22x a whole-page read. VisionBench `ocr_one_pass.py` (2026-12-28, 150
#: scored split pages): 49% less PP-OCR time, recall 71.66 -> 72.11 (CI -1.04..2.33), reading order level.
OCR_ZONE_MIN_SIDE: Final[int] = 256

#: A strip with a side under this many pixels is not read. RapidOCR enlarges any image until its short side is 30 px, so a
#: 1207x3 strip became 36 megapixels and 5 GB. Not higher: text 5 to 7 px tall is readable once enlarged (VisionBench
#: `ocr_sliver_skip.py`, `ocr_sliver_skip_3px.py`, 2026-12-28).
OCR_ZONE_MIN_READABLE: Final[int] = 4

#: `ocr` reads every page a second time after an unsharp mask (PIL, this radius and percent, threshold 0) and
#: appends the spans it finds that the first reading lacks, when their lower-case alphanumerics number at least
#: OCR_SHARPEN_MIN_CHARS and are not already in the first reading's. PP-OCRv6 only. VisionBench blur plan
#: (`ocr_blur_b2.py`, `ocr_blur_b2b.py`, `ocr_blur_b4.py`, 2026-10-30), confirm scored once: real-blur key phrases
#: 47.9 -> 51.9% (+4.0, CI 2.1 to 6.2; motion +9.1, defocus +3.6, heavy blur 0), Gaussian-2 photos 37.0 -> 45.1%,
#: sharp lines 79.5 -> 80.5% and phrases 73.0 -> 74.8%, TextVQA level, no text-free photo newly non-empty;
#: median 1.3 -> 2.7 s per photo. Without the 3-character rule it added lone letters ("A", "7") to text-free photos.
OCR_SHARPEN_RADIUS: Final[float] = 1.5
OCR_SHARPEN_PERCENT: Final[int] = 220
OCR_SHARPEN_MIN_CHARS: Final[int] = 3

#: A line the sharpened reading adds is marked `respells` when its box shares at least OCR_RESPELL_OVERLAP of the smaller box
#: with earlier line(s) and its letters and digits are at least OCR_RESPELL_ALIKE like theirs ("Nomal" / "Normal"). Both
#: stay: on 699 labelled pages keeping one spelling lost 16 right phrases for 1 won (VisionBench `ocr_repeat_lines.py`).
OCR_RESPELL_OVERLAP: Final[float] = 0.5
OCR_RESPELL_ALIKE: Final[float] = 0.8

#: `ocr` has a second recognizer, OpenOCRv2's CTC one (`second_reader.py`), read every line PP-OCRv6 found, from the same
#: pixels. A reading at least this sure whose letters or digits differ is added after PP-OCRv6's lines, before LFM2.5's.
#: Both stay: replacing ours lost more. Not for lines of the medium models. VisionBench `ocr_round51.py` (rules pushed before
#: any reading, one version, against v0.11.0 with LFM2.5's lines): 1,000 new photos 67.2 -> 69.7% of their words (+2.6, CI 2.1
#: to 3.1), 300 blurred by us 36.2 -> 37.7%, 801 words won and 1 lost; 51% of the new words it adds are right (LFM2.5's 48%);
#: on screens and documents a person picked its line over ours on 38 of 46. Median 1 line a page, mean 3, most 99.
OCR_SECOND_MIN_CONFIDENCE: Final[float] = 0.75
OCR_SECOND_MODEL: Final[str] = "Yesianrohn/OpenOCRv2"
OCR_SECOND_REVISION: Final[str] = "e315659c76f611c02b1062e11cc95d4d71aab605"
OCR_SECOND_THREADS: Final[int] = 12
#: Lines of one size read at once. 8 took 1.1 GB at its peak and were no faster; 2 took 0.36 GB (VisionBench
#: `ocr_second_reader_cost.py`).
OCR_SECOND_BATCH: Final[int] = 2

#: `ocr(lfm_read=true)`, the default: on a page where the reading above found any text, LFM2.5-VL-3B ONNX (the default
#: caption's model) is asked OCR_LFM_PROMPT (VQA_SEED, at most OCR_LFM_MAX_NEW_TOKENS tokens), and each reply line that
#: does not match OCR_LFM_NO_TEXT, has OCR_LFM_MIN_CHARS+ lower-case alphanumerics (or is all digits) and whose words
#: are not already a run of consecutive words in the reading is appended. A page read empty is never sent, so a
#: text-free photo stays empty. PP-OCRv6 only.
#: Since 2026-11-29 (Wave 1 OT0, `token_dedup_2char_or_digit`) a line is a repeat only when its words appear
#: consecutively in the reading, not when its letters appear anywhere inside it, and 2-character and digit-only lines
#: are kept: VisionBench `step3_ot_gate.py` (round 22 confirm, rules fixed before the run) TextVQA any-answer
#: 73.4 -> 78.6% (+8 / -0, CI 1.9 to 9.1), every control level or better, no text-free image newly non-empty; it adds
#: about 0.4 lines a page and lets exact repeats of an added line through (5.2% of added lines). Before that, VisionBench
#: `ocr_blur_lfm_screen.py` (tune) then `ocr_blur_lfm_confirm.py` (2026-10-30, rules fixed before each run; confirm
#: scored once): real-blur key phrases 51.9 -> 62.2% (+10.3, CI 6.7 to 14.3; heavy blur +8.3), Gaussian-2 photos
#: +7.1, TextVQA 57.4 -> 68.5%, sharp lines +2.6 and phrases +3.5, no text-free image newly non-empty; median 2.7 ->
#: 7.6 s per TextVQA photo (missing the plan's 5 s limit; the user chose it as the default anyway).
OCR_LFM_PROMPT: Final[str] = (
    "Transcribe all the text visible in this image exactly as written, one line of output per line of text. "
    "Do not describe the image. If there is no text, reply: NONE"
)
OCR_LFM_MAX_NEW_TOKENS: Final[int] = 512
OCR_LFM_MIN_CHARS: Final[int] = 2
OCR_LFM_NO_TEXT: Final[str] = r"^(none|no text|there is no text|the image does not contain)"

#: A page where no line the small PP-OCRv6 models read has this many letters or digits, in any script, is read again with
#: the medium ones (`AppContext.ocr_large_engine`, since 2026-12-30). `analysis._drop_stray` then removes what those invent on
#: images without text: a lone CJK character, unless some line has two, and everything when no line passes this same test.
#: VisionBench `ocr_round50.py`, version F (rules pushed before any reading, 1,065 images, against the small models alone):
#: photos 63.8 -> 66.7% of words and phrases (+3.0, CI 1.8 to 4.4; 49 won, 2 lost), photos blurred by us 36.7 -> 41.7%, no-text
#: photos returning text 5 -> 3 of 150. It runs on 8% of photos with text, 0 of 118 screens and documents, and nearly every
#: image without text. Reading every page with the medium models found more (70.3%) but lost 170 words and took twice as long.
OCR_STRAY_MIN_CHARS: Final[int] = 2
#: The medium detector takes about 0.26 GB per megapixel (the small one 0.13), and RapidOCR enlarges a thin strip until it is
#: 30 px high and then pads it to a quarter of its width: a 1920x6 strip becomes 23 megapixels, about 6 GB. It is shown no more
#: than this. No ordinary page gets there (at most 2000x2000, or 5888x736 for one 8 times as wide as high): only strips
#: more than about 140 times as long as thick do. VisionBench `ocr_large_cap.py`.
OCR_LARGE_MAX_PIXELS: Final[int] = 4_400_000

#: The `ocr` tool's ASCII-artifact map (`str.translate`): forms PP-OCRv6's Chinese-trained English reader returns where a
#: Latin page shows the plain characters. ℃ / ℉ -> °C / °F, full-width ASCII forms and the ideographic space -> ASCII,
#: Latin ligatures -> letters; superscripts, subscripts, fractions, ordinals, ™ and "…" are left alone (full NFKC would
#: flatten CO₂ and a footnote "$40¹" to "$401"). Only the `ocr` tool and the operations that must match it (batch "ocr",
#: `query_image`'s cross-check) apply it, on the PP-OCRv6 English engine: both readings span by span, LFM's reply before
#: its merge, and table-cell spans. `caption`'s text line and `query_image`'s OCR context do not (its CJK-noise filter
#: treats full-width forms as noise). VisionBench `ocr_ascii_map_gate.py` (rules `9d192bb`, amended `a721642` before any
#: run, result `5036e88`, 2026-12-23): fresh tables round 49, `aggressive` right 82 -> 91 of 93 (+115 cells, CI 49 to
#: 192), `tables=true` 52 -> 59 of 59, no cell or table lost; key phrases 874 = 874 of 1,150 on 249 pages. Real tables
#: (seen round 45) unchanged. Changing a code point needs the gate again.
OCR_ASCII_MAP: Final[dict[int, str]] = {
    0x2103: "°C",
    0x2109: "°F",
    0x3000: " ",
    **{c: chr(c - 0xFEE0) for c in range(0xFF01, 0xFF5F)},
    **dict(zip(range(0xFB00, 0xFB07), ("ff", "fi", "fl", "ffi", "ffl", "st", "st"), strict=True)),
}

#: `caption(read_text=true)` appends at most this many words of the `ocr` engine's text.
#: Fixed before measuring (VisionBench `caption_text_grounding.py`, 2026-10-10); on 280
#: held-out images it lifted the default caption's keyword recall 53.3% -> 60.9%.
#: Raised 40 -> 80 on 2026-10-18 (C4-2b stage 1b, `caption_text_cap_r18.py`, rule fixed
#: before the images existed): on 136 fresh text-heavy images key phrases 46.8% -> 57.5%
#: (default) and 53.9% -> 63.6% (`deep`), no image worse, no absent object named; COCO
#: CHAIR unchanged and round 11's line +6.6 points with no absent object added.
#: Raised 80 -> 160 on 2026-10-20 (C4-7, `caption_text_line_r20.py`, rule fixed before the
#: images existed), together with the clean-up and cut marker in `visible_text_line`: on 150
#: fresh text-heavy images key phrases 48.1% -> 60.0% (default, CI +9.1 to +14.9) and
#: 54.3% -> 63.0% (`deep`), no image worse, no absent object added; COCO CHAIR unchanged.
#: Raised 160 -> 400 on 2026-10-24 (`caption_text_cap_lfm.py`, rule fixed before the run, the user chose 400): with the
#: LFM ONNX default's prose, round 20's key phrases 62.5% -> 65.7 (240), 67.2 (320, CI +3.1 to +6.7), 67.8 (400), 68.5%
#: (uncapped); absent objects and COCO CHAIR unchanged. The median line stays ~117 words on text-heavy pages (10 on a
#: general mix); 400 bounds the dense ones (uncapped reached 1,985 words) and cuts 7% of text-heavy pages.
CAPTION_TEXT_WORDS: Final[int] = 400

#: `caption(deep=true)` stops Moondream2's long caption once it loops: when LOOP_RUN consecutive
#: LOOP_NGRAM-word spans all repeat earlier text, the caption is cut where that run began. The
#: sampled long caption loops on ~7% of images (hundreds of "effects, effects, ..." up to the
#: 768-token cap, 97-170 s). Replayed on cached tune captions (VisionBench `caption_c4_0.py`,
#: 2026-10-12) it cut 14 of 120 and cost 0.2 points of keyword recall (one group, hit only
#: inside a loop).
LOOP_NGRAM: Final[int] = 8
LOOP_RUN: Final[int] = 16

#: `caption(deep=true)` is LiquidAI's LFM2.5-VL-3B since 2026-10-22 (caption plan Track 4, VisionBench
#: `caption_track4.py`, rules fixed before each run). Against Moondream2's long caption on 280 confirm images:
#: keyword recall 69.0 -> 74.8% (+5.7, CI 3.4 to 8.0; matched length +8.0, CI 5.8 to 10.3), median 34.7 s, COCO
#: CHAIR-i 17.1 -> 16.5%, CHAIR-s 30.3 -> 31.0%. Measured exactly as below: this revision, bf16, the image processor's
#: max_tiles 4 (10 by default: 46.8 s on tune, over the 45 s cap, for no more recall), this prompt, the model card's
#: decoding. Changing any of them means re-running the gate.
DEFAULT_DEEP_CAPTION_MODEL: Final[str] = "LiquidAI/LFM2.5-VL-3B"
DEFAULT_DEEP_CAPTION_REVISION: Final[str] = "35a118d938ce6d123ac2d371649f24a8efb69058"
DEEP_CAPTION_MAX_TILES: Final[int] = 4
DEEP_CAPTION_PROMPT: Final[str] = "Describe this image in detail."
DEEP_CAPTION_MAX_NEW_TOKENS: Final[int] = 768

#: The default `caption` since 2026-10-23: LFM2.5-VL-3B on ONNX Runtime (Liquid AI's transformers.js export at this
#: revision: fp32 vision encoder and token embeddings, q8 decoder), one image of at most 256 tokens (no tiles),
#: CAPTION_PROMPT, the card's decoding with CAPTION_SEED. VisionBench `lfm_onnx.py` (rules fixed before each run): on
#: 280 held-out images 64.8% -> 71.0% of key facts against Florence-2-large bf16 (+6.2, CI 4.0 to 8.5; matched length
#: +9.1), fresh COCO CHAIR-i 13.3 -> 12.4%, CHAIR-s 27.7 -> 23.0%, median caption 11.4 s and caption + `ocr` 14.1 s on
#: CPU (Florence-2: 6.6 s), peak ~8.3 GB. Four tiles took 20 s; the prompt round's fuller prompts did not beat this one
#: on confirm. Changing any setting means re-running the gate. Florence-2 stays loaded for every other consumer.
DEFAULT_CAPTION_ONNX_MODEL: Final[str] = "LiquidAI/LFM2.5-VL-3B-ONNX"
DEFAULT_CAPTION_ONNX_REVISION: Final[str] = "020f9311343b8f3c6d9789b4dd300e749ec52cd1"
CAPTION_ONNX_FILES: Final[dict[str, str]] = {
    "vision": "onnx/vision_encoder.onnx",
    "embed": "onnx/embed_tokens.onnx",
    "decoder": "onnx/decoder_model_merged_q8.onnx",
}
CAPTION_PROMPT: Final[str] = "Describe only what is clearly visible in this image."
CAPTION_MAX_NEW_TOKENS: Final[int] = 768
#: Sampled, as measured; seeded so a caption repeats on the same image.
CAPTION_SEED: Final[int] = 0
#: Capped at the machine's count. The gate ran `-t 18` on a 24-thread CPU; speed plan Q4 (2026-12-16, VisionBench
#: `speed_q4_threads.py`) found 12 to 24 level (x0.998 at 12) with byte-identical replies, and 12 leaves threads to a
#: second client on the shared server (the user's choice).
CAPTION_ONNX_THREADS: Final[int] = 12
#: `--caption-model` choices.
CAPTION_MODELS: Final[tuple[str, ...]] = ("lfm-onnx", "florence2")

#: Since 2026-10-24 the default caption (LFM ONNX, not `deep` or `region`) starts with `Image type: <x>.`, x being CLIP's
#: top pick among these (prompts "a/an <type>", `Aesthetic.zero_shot`, the `score_aesthetics` model). VisionBench
#: `caption_type_line.py`, rules fixed before each run: tune 72.0 -> 74.5% (an LFM question instead: 74.0%, 4.4 s, its
#: answers vaguer), round 21 64.6 -> 67.0% (+2.4, CI 1.4 to 3.6; matched +1.1; game UI +10.4, app/web +6.2, no kind
#: worse), the 280 confirm images 71.3 -> 73.2%; 0.35 s. No label names a COCO object, so CHAIR is unchanged by
#: construction. The line agreed with the labelled kind on 69% of round 21. The list was written before looking at
#: which types the labels name; changing it means re-running the gate.
CAPTION_IMAGE_TYPES: Final[tuple[str, ...]] = (
    "photograph", "screenshot of a website", "screenshot of a mobile app", "screenshot of a desktop application",
    "video game screenshot", "chart or graph", "diagram", "infographic", "map", "satellite image", "scanned document",
    "text document", "poster", "logo", "product packaging", "street sign", "oil painting", "watercolor painting",
    "drawing or sketch", "cartoon or comic", "anime illustration", "digital illustration", "3D render", "pixel art",
)  # fmt: skip

#: `query_image` since 2026-10-24: the same LFM2.5-VL-3B ONNX model as the default caption (one loaded copy serves
#: both), answering the question verbatim, except that a question matching VQA_TEXT_QUESTION gets the `ocr` engine's
#: reading of the image in front (at most VQA_OCR_WORDS words) and VQA_TEXT_SUFFIX after; the card's decoding with
#: VQA_SEED, at most VQA_MAX_NEW_TOKENS tokens. VisionBench `vqa_premise.py` arm `ocr_text` (screened on phase 11, 82.4
#: vs Moondream2's 78.8%) and `vqa_round23.py` (rule fixed before round 23's questions existed): on 892 fresh questions
#: 78.5% vs 66.5% (+12.0), false-premise questions 66.4% vs 32.3% (text that is not there 65.7 vs 13.3%), no question
#: type worse, median 4.9 s vs 9.8 s per answer. The regex was fixed before phase 11's labels were looked at; changing
#: it or the prompts means re-running the gate. Moondream2 keeps measure_framing's hints and count_objects' estimate.
#:
#: 2026-11-02, Gate V5 (VisionBench `vqa_gate_v5.py`, Gate V1's pick `route_item_suffix_verbatim`): the regex has two
#: branches -- more text words anywhere, or a What/Which/Who/Where question (not "what colour") naming a name, number,
#: price, date, sign, logo, UI element and so on -- and the prompt trusts the OCR spelling (VQA_OCR_PREFIX) and covers an
#: absent item as well as absent text (VQA_TEXT_SUFFIX). On round 29 (917 fresh questions, rules fixed before they
#: existed) 80.2% vs 76.8% (+3.4, CI 1.6 to 5.1), false-premise questions 59.4 -> 71.2%, no type with 30+ questions
#: down more than 2.2 (position), routed 30 -> 43%, median 6.4 vs 6.1 s per answer with the OCR call. The old regex
#: and prompt are frozen in VisionBench `vqa_shipped_20261024.py`.
_VQA_TEXT_WORDS = (
    r"\b(text|written|writing|say|says|said|read|reads|title|titled|headline|subheading|subtitle|"
    r"label|labels|labell?ed|word|words|printed|print|inscription|inscribed|caption|slogan|"
    r"lettering|letters|spelled|spelt|brand\s+name|surname|username|filename|"
    r"numerals?|digits?|initials?|signature|signed|publisher|author|"
    r"stamped|engraved|stencill?ed|embroidered|handwritten|typed|underlined|"
    r"email|url|website|telephone|p-value|phrase|sentence|quote|quoted|leaderboard)\b"
)
_VQA_TEXT_LOOKUP = (
    r"^\s*(?:what|which|who|where)\b(?!\s+colou?rs?\b).*\b("
    r"brand|name|named|names|number|numbers|numbered|credit|"
    r"date|dated|year|time|price|priced|cost|rate|salary|amount|percentage|percent|value|score|version|"
    r"code|address|handle|phone|currency|symbol|temperature|"
    r"sign|banner|plaque|sticker|tags?|badge|logo|make|model|"
    r"menu|option|tab|button|heading|header|footer|legend|"
    r"affixed|listed|displayed|indicated|specified|mentioned|recorded|highlighted|"
    r"message|notice|warning|definition|suggestion)\b"
)
VQA_TEXT_QUESTION: Final[str] = _VQA_TEXT_WORDS + "|" + _VQA_TEXT_LOOKUP
VQA_OCR_PREFIX: Final[str] = "Text read from the image by OCR: "
#: `query_image(check_consistency=true)`'s agreement rule (`analysis._vqa_consistency`) since 2026-11-02: when no typed
#: comparison (polar, count, absent) decides, at least this share of the shorter answer's content words must be in the
#: longer one. Fitted on round 23's control answers (VisionBench `vqa_consistency_rule.py`; the midpoint of a 0.34-1.0
#: sweep), then confirmed once on round 29 (Gate V5).
VQA_AGREE_COVER: Final[float] = 0.5
VQA_TEXT_SUFFIX: Final[str] = (
    "\nUse the exact spelling and full name from the OCR text when it answers the question. "
    "If the question asks about text or an item that is not in the image, answer that there is none."
)
VQA_OCR_WORDS: Final[int] = 160
#: `query_image`'s OCR context since 2026-11-04 (`analysis.clean_ocr_page`, `smart_ocr_excerpt`; Gate V8 screen, NE arm,
#: VisionBench `vqa_gate_v8_screen.py`, rules fixed before any arm answer existed): a routed question's reading is
#: treated as empty when under 2 word characters (unless the question asks for a letter, digit, number, numeral or
#: initial and the reading is ASCII) or, from PP-OCRv6 English only, when it is CJK-only, at most VQA_OCR_CJK_NOISE_CHARS
#: characters, on a question that does not mention CJK; a reading over VQA_OCR_WORDS words keeps those and appends up to
#: VQA_OCR_WINDOWS windows of VQA_OCR_WINDOW_BEFORE / VQA_OCR_WINDOW_AFTER words around question anchors found only
#: past them. +17 of 3,789 questions, none lost (N +10, E +7; +0.45 pts, CI 0.24 to 0.66), screened on seen sets, not
#: gated: round 31 (Gate V9) confirms it on fresh questions. The prompts and rules are frozen in the screen script;
#: changing them means a fresh round. Engine-specific: the CJK noise is PP-OCRv6's, so re-check when `ocr` changes engine.
VQA_OCR_CJK_ONLY: Final[str] = r"^[一-鿿　-〿＀-￯\s/]+$"
VQA_OCR_CJK_QUESTION: Final[str] = (
    r"\b(chinese|japanese|korean|kanji|hanzi|hangul|mandarin|cjk|asian|character|characters)\b|"
    r"[一-鿿぀-ヿ가-힯]"
)
VQA_OCR_SINGLE_CHAR_QUESTION: Final[str] = r"\b(letter|digit|number|numeral|initial)\b"
VQA_OCR_CJK_NOISE_CHARS: Final[int] = 6
VQA_OCR_WINDOWS: Final[int] = 2
VQA_OCR_WINDOW_BEFORE: Final[int] = 6
VQA_OCR_WINDOW_AFTER: Final[int] = 18
VQA_ANCHOR_QUOTES: Final[str] = "'\"‘’“”"
VQA_ANCHOR_STOPWORDS: Final[frozenset[str]] = frozenset({
    "what", "which", "where", "when", "who", "whom", "whose", "why", "how",
    "does", "did", "is", "are", "was", "were", "has", "have", "had", "can",
    "will", "would", "should", "could", "the", "a", "an", "in", "on", "at",
    "to", "for", "of", "with", "by", "from", "into", "onto", "upon", "about",
    "above", "below", "under", "over", "between", "among", "through", "during",
    "before", "after", "inside", "outside", "near", "next", "beside", "behind",
    "front", "top", "bottom", "left", "right", "middle", "center", "side",
    "upper", "lower", "shown", "visible", "displayed", "written", "printed",
    "labeled", "labelled", "marked", "listed", "located", "seen", "found",
    "read", "reads", "say", "says", "said", "text", "word", "words", "number",
    "numbers", "name", "names", "title", "label", "heading", "caption", "line",
    "image", "picture", "photo", "photograph", "screenshot", "diagram", "chart",
    "table", "page", "screen", "window", "box", "button", "field", "column",
    "row", "value", "values", "many", "much", "there", "this", "that", "these",
    "those", "its", "their", "his", "her", "and", "or", "not", "according",
})  # fmt: skip
#: `query_image`'s presence check since 2026-11-02 (Track 8, Gate V6's pick `A_suffix`): a What/Which/Who/Where question
#: VQA_TEXT_QUESTION does not route first gets VQA_PRESENCE_CHECK (at most VQA_PRESENCE_CHECK_TOKENS tokens); when
#: `analysis._polarity` of the reply is "no", the question is answered with VQA_ABSENT_SUFFIX after it. Gate V6 screened
#: it on round 23, phase 11 and round 29; Gate V7 (VisionBench `vqa_gate_v7.py`, rules fixed before round 30 existed)
#: tested it on round 30's 780 fresh questions: 76.0 -> 81.2% (+5.2, CI 3.5 to 6.8; 43 gained, 3 lost), changed
#: `no_object` 49.4 -> 97.7%, slice b +7.5, but other changed questions 74.5 -> 72.8% (-1.7 against a -1.0 limit), so it
#: FAILED rule 3. Shipped on the user's decision: the user's look at the 3 losses judged 2 of them right (no train
#: visible; "oval" for a round window), leaving the hookah (asked as "on the low table", which is not there) -- a
#: one-sided review of the losses, not a gate pass. Changing the prompts or the "no" rule means a fresh round.
VQA_PRESENCE_CHECK: Final[str] = "Is the thing this question asks about in the image? Question: {q} Answer yes or no."
VQA_PRESENCE_CHECK_TOKENS: Final[int] = 8
VQA_ABSENT_SUFFIX: Final[str] = (
    "\nIf the question asks about something that is not in the image, answer that there is none."
)
VQA_WH_QUESTION: Final[str] = r"^\s*(?:what|where|which|who)\b"
VQA_MAX_NEW_TOKENS: Final[int] = 128
VQA_SEED: Final[int] = 0
#: `--vqa-model` choices.
VQA_MODELS: Final[tuple[str, ...]] = ("lfm-onnx", "moondream")

#: `caption(deep=true)` on Moondream2 (the fallback when no deep captioner is configured) tiles the image into at most DEEP_CROPS_TEXT local crops when the page's `ocr` text
#: has DEEP_TEXT_WORDS words or more, and DEEP_CROPS below that (Moondream2's own setting is 12; plan step
#: 1C-b, VisionBench `caption_1c_b.py`, 2026-10-21, both arms greedy). 6 crops: tune keyword recall 71.8 ->
#: 72.3%, COCO CHAIR-i 18.5 -> 18.2%, about 5 s faster. On 140 confirm images with 30+ OCR words it tied
#: (70.4 -> 70.6%, CI -1.8 to +2.3), but documents dipped on both sets (tune 72.5 -> 67.5%, confirm 79.3 ->
#: 77.2%), so text-heavy pages keep 12. The rule fixed before that run picked 6 for every call; the user
#: chose to keep 12 on text-heavy pages.
DEEP_CROPS: Final[int] = 6
DEEP_CROPS_TEXT: Final[int] = 12
DEEP_TEXT_WORDS: Final[int] = 30

#: `caption(deep=true)` also asks Moondream2 this on the image encoding its caption already made, and
#: adds `Theme: <answer>.` to the prose. Fixed before measuring (VisionBench `caption_theme.py`,
#: 2026-10-10): +1.3 points of keyword recall on tune and on 280 held-out images (CI 0.6 to 2.0),
#: 0 images worse. On a fresh encode it cost ~13 s; on the reused one ~2 s (`caption_c4_1.py`).
THEME_PROMPT: Final[str] = "In one sentence, what idea, theme or message does this image convey?"

#: Without a `target_subject`, `measure_framing` asks Moondream2 this and boxes the answer with
#: Florence-2. Fixed before measuring (VisionBench `composition_critique.py`, 2026-10-11).
MAIN_SUBJECT_QUESTION: Final[str] = (
    "What is the main subject of this photo? Answer with a short noun phrase, "
    "or 'none' if there is no single main subject."
)

#: `measure_framing(check_background=true)` asks Moondream2 this, word for word. Fixed before
#: measuring (VisionBench `composition_critique.py`, 2026-10-11): against a person's blind calls it
#: agreed 88.1% (balanced) on 25 tune photos and 69.2% on 52 held-out ones.
BUSY_BACKGROUND_QUESTION: Final[str] = (
    "Is the background busy or cluttered, with things that compete with the main subject for "
    "attention? Answer yes or no."
)

#: PP-OCR's detector keeps a candidate text box when its mean probability reaches this.
#: RapidOCR's default, 0.5, is tuned for documents; on 200 TextVQA photos, answer recall
#: climbs 55.0% (0.5) -> 57.0 (0.45) -> 58.5 (0.4) and plateaus (58.0 at 0.35 and 0.3).
#: Held constant: rendered pages 97.5% of lines, the held-out sourced images' lines 75.6% ->
#: 76.2%, text-free fixtures still empty -- the 0.75 recognition floor above still decides
#: what is returned. VisionBench `benchmarks/ppocr_det_sweep.py`, 2026-10-03.
OCR_DET_BOX_THRESHOLD: Final[float] = 0.4

#: EasyOCR language codes (`--ocr-languages`) that PP-OCRv6's one multilingual recognizer covers: rapidocr 3.9.2's
#: `PP_OCRV6_LANGS` reached through its `COMMON_LANG_ALIASES`, with EasyOCR's `ch_sim`/`ch_tra`/`ja` spelled as
#: rapidocr's `ch`/`chinese_cht`/`japan` (`tests/test_ppocr_engine.py` checks it against both libraries). A server whose
#: languages all fall here reads with PP-OCRv6, not EasyOCR: NEXT_GEN M-N6 (VisionBench `ocr_mn6_multilingual.py`,
#: rules `e786e66`, result `8f2e0dc`) found 83.7% of truth lines vs EasyOCR's 61.2% on 44 images (+22.5, CI +16.4 to
#: +29.4; fr, de, pt, es, it, ja, nl, id, eu, cs, pl measured; Chinese not in the set). Korean, Cyrillic, Greek and the
#: rest stay on EasyOCR (EasyOCR 56.3% vs 37.3% there).
PPOCR_V6_LANGUAGES: Final[frozenset[str]] = frozenset(
    {
        "af", "az", "bs", "ch_sim", "ch_tra", "cs", "cy", "da", "de", "en", "es", "et", "fr", "ga", "hr", "hu", "id",
        "is", "it", "ja", "ku", "la", "lt", "lv", "mi", "ms", "mt", "nl", "no", "oc", "pl", "pt", "ro", "rs_latin",
        "sk", "sl", "sq", "sv", "sw", "tl", "tr", "uz", "vi",
    }
)  # fmt: skip

#: `ocr(tables=true)` (`tables.py`, tables round 44 arm C, shipped 2026-12-17 on the user's decision): img2table 2.0.0's
#: ruled tables kept only where Table Transformer finds one of the same rows x columns at box IoU >= `TABLE_AGREE_IOU`.
#: The checkpoints, sizes, normalisation and 0.5 floor are VisionBench `tatr_stage0.py`'s (MIT, Microsoft). Round 44
#: (`tables_round44_gate.py` rules `685eca1`): returned tables right 89.8% on 96 rendered screens and PDFs, 5 of 6 on
#: real images, none on 110 no-table pages; found 12% of real tables, no partly ruled one. With `OCR_ASCII_MAP` on the
#: cell spans (2026-12-23, fresh tables round 49, VisionBench `ocr_ascii_map_gate.py`): rendered 52 -> 59 of 59 right.
#: A change is a fresh round.
TABLE_AGREE_IOU: Final[float] = 0.5
TATR_DET_MODEL: Final[str] = "microsoft/table-transformer-detection"
TATR_DET_REVISION: Final[str] = "2357cbe2b5a5d1c03e54f32764f06058933b65ab"
TATR_STR_MODEL: Final[str] = "microsoft/table-transformer-structure-recognition-v1.1-all"
TATR_STR_REVISION: Final[str] = "7587a7ef111d9dcbf8ac695f1376ab7014340a0c"
TATR_DET_SIZE: Final[int] = 800
TATR_STR_SIZE: Final[int] = 1000
TATR_PAD: Final[int] = 10
TATR_THRESHOLD: Final[float] = 0.5
TATR_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
TATR_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)
TABLES_NOTE: Final[str] = (
    "Tables are returned only where two independent readers (img2table, Table Transformer) agree on the same rows x "
    "columns. A returned table was right (shape and 90% of cells exact) 59 of 59 times on a fresh round of rendered "
    "screens and PDFs, and 5 of 6 times on real images, with none returned on 110 pages without a table. But it found only "
    "12% of real tables, mostly fully ruled ones, and never a partly ruled one: an empty list does not mean there is no "
    "table. Merged cells repeat their text in each position they span."
)
#: `ocr(tables="aggressive")` (shipped 2026-12-18 on the user's decision): IBM's Heron layout model
#: (docling-project/docling-layout-heron, Apache-2.0, RT-DETRv2) finds tables, each `table` detection scoring >=
#: `HERON_TABLE_THRESHOLD` is structured by Table Transformer's structure model as `tables=true` does. Tables round 45's
#: arm H1 (VisionBench `tables_round45_gate.py` rules `a6aef58`, fresh): found 63.0% of 46 real tables, 14 of 29 returned
#: right (48.3%; 15 of 29, 51.7%, with the line classifier off, Track T go/no-go 2026-12-22); rendered 85.4% right,
#: all found (with `OCR_ASCII_MAP` on the cell spans, fresh tables round 49: rendered 82 -> 91 of 93 right, 97.8%); a
#: table on 1 of 108 no-table pages. It failed the round's bars (80% right) and is shipped as a separate,
#: labelled mode. Post-processing floor and revision are the gate's verbatim.
HERON_MODEL: Final[str] = "docling-project/docling-layout-heron"
HERON_REVISION: Final[str] = "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"
HERON_FLOOR: Final[float] = 0.25
HERON_TABLE_THRESHOLD: Final[float] = 0.65
TABLES_AGGRESSIVE_NOTE: Final[str] = (
    "Aggressive mode: IBM's Heron layout model finds the tables and Table Transformer reads their rows and columns. On "
    "fresh real images it found 63% of tables but only 15 of the 29 it returned (52%) had the right shape and 90% of "
    "cells exact; on a fresh round of rendered screens and PDFs 91 of 93 (98%) were right, and it returned a table on 1 "
    "of 108 pages without one. "
    "Treat each table as a guess at the layout: check its cells against the page's OCR text before relying on it. "
    "Merged cells repeat their text in each position they span."
)
TABLES_UNAVAILABLE_NOTE: Final[str] = (
    "Table reading is unavailable: a model it needs could not load (missing `ocr-specialist` extra, failed "
    "download, or too little free memory: see `server_status`)."
)
TABLES_ENGINE_NOTE: Final[str] = (
    "Table reading was measured on PP-OCRv6's English reading only; this server reads other languages "
    "(`--ocr-languages`), so no tables are returned."
)

#: SAM2 decodes masks on a fixed grid regardless of input size. Masks are upscaled
#: to the image's own pixels for reporting, but detail finer than
#: `max(image side) / MASK_DECODE_RESOLUTION` pixels is not actually resolved.
MASK_DECODE_RESOLUTION: Final[int] = 256

#: `detect_objects(cutouts=true)` (Track N 1b, shipped 2026-12-20 on the user's decision): ViTMatte refines the SAM2
#: mask's edge. Every figure is VisionBench `cutout_matting_gate.py`'s verbatim (rules `df902d6`, result `b828c82`):
#: matting runs with the image's longest side at `CUTOUT_SIDE`, over a trimap of the mask eroded / dilated by
#: `CUTOUT_BAND_PX` there, on the crop of the dilated mask's box padded by twice that. Change any of them and re-run it.
VITMATTE_MODEL: Final[str] = "hustvl/vitmatte-small-composition-1k"
VITMATTE_REVISION: Final[str] = "6a58ad7646403c1df626fbd746900aec7361ea1d"
CUTOUT_SIDE: Final[int] = 1024
CUTOUT_BAND_PX: Final[int] = 10
#: At most this many boxes get a cutout per result (the first ones, best first); later entries are null.
CUTOUT_MAX: Final[int] = 10

#: `segment` (prompted SAM2 with no name; Track N 1b, shipped 2026-12-20 on the user's decision). VisionBench
#: `prompted_segment_gate.py` (rules `830fb83`, result `f0636fe`; 281 COCO photos, the largest instance of each item's
#: category, prompts made from the truth): mean mask IoU against COCO's outline per prompt kind. One click scored 0.602
#: and failed its bar (0.65); the user shipped clicks only in threes or more (0.718, a figure read after the verdict).
SEGMENT_MIN_POINTS: Final[int] = 3

#: `estimate_depth` (Track N item 4). DPT-Hybrid (Intel, MiDaS 3.0, Apache-2.0) since 2026-12-21, on the user's decision
#: after depth round 47. VisionBench `depth_stage0.py` (rules `51eea02`, result `46ca9c9`, DIODE val 771, MIT): pixel pairs
#: whose true depths differ by 25%+ ordered right 89.7% (indoor 93.3, outdoor 87.0); Depth Anything V2 Small 90.3%, which
#: shipped 2026-12-20 to 12-21 (`83da005`). `depth_round47_gate.py` (rules `7d46e56` + comparison arm `56f9080`, result
#: `0e92702`; 183 clear object pairs in Commons photos, labelled blind by Gemini, boxes checked by SAM 3 and the user): box
#: ranking 97.3% (indoor 97.9, outdoor 96.6) vs Depth Anything's 96.2% (paired -1.1, CI -4.4 to +1.6). Two ties: the
#: user's preference for a non-Chinese model decided it.
DEPTH_MODEL: Final[str] = "Intel/dpt-hybrid-midas"
DEPTH_REVISION: Final[str] = "11eaf7a1cf4bd70740697dbc216f98980c0aeb03"
#: `closeness` is the inverse depth rescaled so the image's 2nd percentile is 0 and its 98th is 1, then clipped.
DEPTH_CLOSENESS_PERCENTILES: Final[tuple[float, float]] = (2.0, 98.0)
DEPTH_RELIABILITY: Final[dict[str, Any]] = {
    "object_pairs_ranked_right_pct": 97.3,
    "n_object_pairs": 183,
    "pixel_pairs_ordered_right_pct": 89.7,
    "n_images": 771,
    "basis": (
        "object pairs: two boxed objects a person called clearly at different distances, in fresh photos; pixel pairs: "
        "pixels whose laser-scanned depths differ by 25% or more"
    ),
}
DEPTH_NOTE: Final[str] = (
    "Relative depth only: not metres, and not comparable between images. Things at about the same distance (within ~25%) "
    "are not reliably ordered. A box is read by its median, background included, so use a tight box, or points, for a thin "
    "or open object."
)
SEGMENT_RELIABILITY: Final[dict[str, float]] = {"box": 0.796, "points": 0.718, "box_and_points": 0.798}
SEGMENT_RELIABILITY_N: Final[int] = 281
SEGMENT_RELIABILITY_BASIS: Final[str] = (
    "mean mask IoU against COCO's outlines on 281 photos, prompts placed on the true object; 'points' measured with "
    "exactly 3 clicks, 'box_and_points' with 1"
)

#: Memory each model needs to load and run once, in GB, keyed by the name its `IdleReleased`
#: cache is given in `app_lifespan`. `memory.MemoryManager` checks this against live free memory
#: before a load. Measured 2026-10-25 on CPU (VisionBench `model_memory.py`: one fresh process per
#: model, one representative call on a 2,000 px image), by a rule fixed before running: max(peak
#: commit, peak working set) above the post-import baseline, x 1.1, rounded up to 0.1 GB. Peaks,
#: not after-load sizes: SAM 3 (fp32 then) held 3.2 GB once loaded but peaked at 6.5 GB inside a call.
#: A size measured on load in the running process can raise a figure there, never lower it.
MODEL_MEMORY_GB: Final[dict[str, float]] = {
    "Florence-2": 2.9,
    "Moondream": 5.0,
    "LFM2.5-VL": 7.0,
    # NEXT_GEN R2 (2026-12-22, `model_memory.py --one`, load + one call): the threaded session build peaks 62 MB higher
    # in working set than the serial one (+7.95 vs +7.90 GiB; commit +7.71 both), which crosses this table's rounding
    # step: 8.8 by its rule (serial: 8.7).
    "LFM2.5-VL ONNX": 8.8,
    # Speed plan M2 (2026-12-16, VisionBench `speed_m2_ort_memory.py`, this table's rule over 20 box calls on images of
    # different sizes): 4.5 with memory patterns off. With them on it had grown to 5.4 (one call: 4.5), which is why
    # they are off (`lfm3_onnx`). Was 5.0, from `lfm3_stage0.py memory`.
    "LFM3-VL ONNX": 4.5,
    # 2026-12-27, this table's rule over 10 box calls: the peak is the working set, which includes the mapped weights
    # file (4.2 measured). Windows can reclaim those pages; the memory it holds privately is the 2.6 below.
    "LFM3-VL OpenVINO": 4.7,
    "SAM2": 1.5,
    "SAM 3": 3.8,  # bf16 since speed plan Q3 (2026-12-16): 3.6 measured plus the cached encoding (S2); was 7.3 in fp32
    "Aesthetic": 2.0,
    "Grounding DINO": 2.1,
    "DINOv2": 1.4,
    "EasyOCR": 1.7,
    # Was 0.5, one page. Whole-process peaks since the 1-3 px strip skip (2026-12-28): 1.21 GB over 42 pages (VisionBench
    # `ocr_sliver_skip.py`), 1.40 over 40 others (`ocr_medium_clean.py mem A`). The worst pages, with strips of 4-7 px,
    # reach 2.85: rare, so not reserved for every load.
    "PP-OCRv6": 1.4,
    # Whole-process peaks: 2.12 GB over the same 40 pages (`ocr_medium_clean.py mem C2`), 2.36 over the 16 with the thinnest
    # strips, once `OCR_LARGE_MAX_PIXELS` is in place (`ocr_large_cap.py`).
    "PP-OCRv6 medium": 2.4,
    # VisionBench `ocr_second_reader_parity.py memory` (2027-01-01, Linux, 4 cores): 0.46 GB at the peak, loading included, over
    # 40 pages with up to 289 lines; 0.35 on Windows with 12 threads.
    "OpenOCRv2": 0.6,
    "ImageQuality": 0.2,
    "Table Transformer": 1.2,  # detection + structure; VisionBench `tatr_stage0.py`: 1.15 GB whole-process peak
    "Heron": 0.9,  # VisionBench `model_memory.py --one Heron`, 2026-12-18: peak commit +0.82 GB
    # VisionBench `model_memory.py --one ViTMatte` (2026-12-20): +0.45 GB peak on a half-frame mask at 1024 (0.5 by the
    # table's rule), doubled because the crop, and so the call, grows with the mask (up to the whole 1024 frame).
    "ViTMatte": 1.0,
    # VisionBench `depth_ship_parity.py` memory pass (2026-12-20): DPT-Hybrid +1.19 GB peak commit; 1.4 by the table's rule.
    "DPT-Hybrid": 1.4,
}

#: What each model holds once loaded, between calls, in GB: the same 2026-10-25 run's after-load
#: figures by the same rule. A call needs `MODEL_MEMORY_GB` minus this on top (SAM 3 in fp32: 3.8 held,
#: 3.5 more inside a call; since Wave 0B `S2` it holds the last image's encoding, 235 MB, measured 2026-12-02). PP-OCRv6, EasyOCR and ImageQuality build their sessions on first call,
#: so they are left out: taken to hold their peak once used. So is anything unmeasured.
MODEL_RESIDENT_GB: Final[dict[str, float]] = {
    "Florence-2": 2.3,
    "Moondream": 4.1,
    "LFM2.5-VL": 6.6,
    "LFM2.5-VL ONNX": 7.7,
    "LFM3-VL OpenVINO": 2.6,
    "LFM3-VL ONNX": 4.0,  # M2: 3.96 after 20 calls (4.74 with memory patterns on); was 4.4
    "SAM2": 0.3,
    "SAM 3": 2.4,  # bf16 since Q3: 2.3 measured plus the cached encoding; was 3.8 in fp32
    "Aesthetic": 1.9,
    "Grounding DINO": 0.8,
    "DINOv2": 1.3,
    "Heron": 0.4,  # 2026-12-18: +0.35 GB after load
    "OpenOCRv2": 0.3,  # the same run: 0.22 after the last page
    "ViTMatte": 0.2,  # 2026-12-20: +0.14 GB after load
    "DPT-Hybrid": 0.6,  # 2026-12-20: +0.53 GB after load
}

#: Models released last when making room, if releasing the others frees enough. LFM2.5-VL took 47-66 s to reload on a
#: 4-core server; the other models `count_objects` uses took 0.2-9 s (clean Debian 12, 16 GB, 2026-12-27).
SLOW_RELOAD_MODELS: Final[frozenset[str]] = frozenset({"LFM2.5-VL ONNX"})

#: A call adding less than this over the model's resident size is neither checked nor reserved.
#: CLIP and DINOv2 calls add about 0.1 GB; every other measured model adds 0.4 GB or more.
CALL_CHECK_MIN_GB: Final[float] = 0.25

#: The memory watcher (`MemoryManager.relieve_pressure`) reads free memory this often, in seconds.
MEMORY_WATCH_INTERVAL_S: Final[float] = 5.0

#: Free commit or RAM under this, in GB, is critical: the watcher releases idle models until
#: `MEMORY_WATCH_TARGET_GB` is free again. Twice the load reserve, so a load would already be
#: releasing to fit here.
MEMORY_WATCH_CRITICAL_GB: Final[float] = 4.0
MEMORY_WATCH_TARGET_GB: Final[float] = 6.0

#: Under critical RAM (not commit), only models idle at least this long go: a tool calls several
#: models in turn, and the one between steps is idle for a moment without being done with.
MEMORY_WATCH_MIN_IDLE_S: Final[float] = 30.0

#: Free RAM under this share of the total is tight: models idle `MEMORY_WATCH_TIGHT_IDLE_S` or
#: longer are released, as if the idle timer ran faster. 25% of 31.5 GB is about 7.9 GB.
MEMORY_WATCH_TIGHT_FRACTION: Final[float] = 0.25
MEMORY_WATCH_TIGHT_IDLE_S: Final[float] = 120.0

#: Paging pressure, which free RAM alone misses on Windows: under a squeeze the OS keeps a few GB free by
#: paging other programs out (VisionBench memory_stress S3, 2026-10-25: squeezed to 3.05 GB free, held at ~4.6 GB,
#: above `MEMORY_WATCH_CRITICAL_GB`, while 10 GB of idle models stayed loaded). Windows: `\Memory\Pages Output/sec`
#: at or above this, which read 0 at idle on the development laptop; Pages Input/sec is not used, as it also counts
#: memory-mapped file reads such as this server's own model loads. Set before the re-run, not tuned.
MEMORY_WATCH_PAGES_OUT_PER_S: Final[float] = 500.0
#: Linux: `/proc/pressure/memory` "some avg10" (percent of the last 10 s some task stalled on memory) at or above this.
MEMORY_WATCH_PSI_SOME_AVG10: Final[float] = 10.0
#: High paging on this many consecutive watcher checks is a burst.
MEMORY_WATCH_PAGING_CHECKS: Final[int] = 2

#: A burst is remembered this long, in seconds: while it is, with free RAM under the tight level, the watcher releases
#: one model per check as it passes `MEMORY_WATCH_MIN_IDLE_S` idle. On Windows a squeeze is a short burst (the S3
#: re-run, 2026-10-25: 70,622 then 27,562 pages out/s, then 0 within 10 s), usually while the models were just used,
#: so requiring the burst and a 30 s-idle model at the same moment missed. Set before its run, not tuned.
MEMORY_WATCH_PAGING_MEMORY_S: Final[float] = 60.0

#: How many recent loads, releases and refusals `server_status` reports.
EVENT_LOG_SIZE: Final[int] = 20

#: Used for a cache name missing from `MODEL_MEMORY_GB`.
DEFAULT_MODEL_MEMORY_GB: Final[float] = 1.0

#: Free memory a load must leave behind, in GB, for the OS, the client and inference buffers.
MEMORY_RESERVE_GB: Final[float] = 2.0

#: `query_image`'s per-answer reliability block (Tool_Assertions_Plan step B). Every figure below is from VisionBench
#: `benchmarks/vqa_round32.py kinds` -> `benchmarks/results/vqa_round32_kinds.json` (round 32: 916 fresh questions, the
#: shipped tool, grader v2 with the user's decided flips), refreshed by re-running that subcommand when `query_image`
#: or `question.question_kind` changes. `question.question_kind`'s precision per kind on round 32 was yes_no 100%,
#: colour 97.6%, text 93.4% (quoted) and count 87.2%, object 84.3%, position 55.6% (under the 90% floor, so they report
#: "other"). The rate is by the kind the *classifier* gives, over all the questions it gives it to, false-premise
#: questions included (the tool cannot tell them apart). `basis` says which round the figure comes from; a kind with
#: fewer than 30 questions on round 32 would pool rounds 31 + 32 (none did).
QUERY_KIND_REPORTED: Final[dict[str, str]] = {
    "yes_no": "yes_no",
    "colour": "colour",
    "text": "text",
    "count": "other",
    "position": "other",
    "object": "other",
    "other": "other",
}
QUERY_KIND_RELIABILITY: Final[dict[str, dict[str, float | int | str]]] = {
    "yes_no": {"pct": 94.4, "n": 72, "basis": "916 fresh questions"},
    "colour": {"pct": 81.9, "n": 171, "basis": "916 fresh questions"},
    "text": {"pct": 75.1, "n": 457, "basis": "916 fresh questions"},
    "other": {"pct": 81.0, "n": 216, "basis": "916 fresh questions"},
}
#: The "there is none" note (same script, `check3_none` in `results/vqa_round32.json`): on a question that is not
#: yes/no, an answer matching this regex (lower case; `NONE_RE` in `vqa_round32.py`, copied exactly) was right 186 of
#: 200 times (93.0%) on round 32.
QUERY_NONE_ANSWER_PATTERN: Final[str] = r"\b(none|no text|there is no|not visible|cannot|no visible)\b"
QUERY_NONE_ANSWER_PCT: Final[float] = 93.0
QUERY_NONE_ANSWER_RIGHT: Final[int] = 186
QUERY_NONE_ANSWER_N: Final[int] = 200
QUERY_NONE_ANSWER_BASIS: Final[str] = "fresh questions"

#: `query_image(verify_presence=true)` (Q2-F, Query_Image_Improvement_Plan_3 section 5; Q2 arm B, waived by the user
#: 2026-11-30). On an "Is/Are there X?" question (`question.presence_target`) answered yes, `detect_objects` at its
#: defaults runs, then, if it boxed nothing, `count_objects` at its defaults; if neither finds X the answer becomes
#: VERIFY_PRESENCE_NO. Gate: VisionBench `q2f_gate.py` (383e5a7) on fresh round 39 (262 absent, 256 present names,
#: Commons photos), results fa7ea4a, 2026-12-01: false yes 17.6% -> 6.9% (drop CI 7.3 to 14.5), recall 100% -> 99.6%,
#: scenes/materials recall 100%, +11.2 s median on yes answers. Round 39's absent objects were easier than C4's
#: (shipped said yes to 17.6% of them, against 41.9% on C4), so quote the drop, not a C4-sized gain.
VERIFY_PRESENCE_NO: Final[str] = (
    "No. The model first answered yes, but neither detect_objects nor count_objects found {target} in the image."
)
VERIFY_PRESENCE_FIGURES: Final[dict[str, float | int | str]] = {
    "false_yes_pct_before": 17.6,
    "false_yes_pct_after": 6.9,
    "recall_pct_before": 100.0,
    "recall_pct_after": 99.6,
    "absent_n": 262,
    "present_n": 256,
    "basis": "518 fresh photo questions",
}

#: `count_objects`' `count_reliability` (Tool_Assertions_Plan step B, item 4): how often a photo count was exact, by the
#: count the tool REPORTED (plan section 1's figures are by true count, which a caller does not know). VisionBench
#: `benchmarks/count_reported_r26.py` -> `benchmarks/results/count_reported_r26.json`: round 26's cached rows, the shipped
#: defaults (`lfm_check` on, threshold `COUNT_BOX_THRESHOLD`, Grounding DINO path), the pairs whose true count is 1 or
#: more and exact (134; the same pairs `count_gate2_round26.py` scores, 68.1% exact on 1-5 as it reports). Reported 0
#: has one such pair, so it carries no figure; "4+" pools every reported count of 4 or more. Round 28's flat-image
#: figures are by true count only (`count_gate5_round28.json`), so flat counts carry no `count_reliability`.
#: Small n: read them as rough.
COUNT_RELIABILITY_BY_REPORTED: Final[dict[str, tuple[float, int]]] = {
    "1": (70.5, 61),
    "2": (67.7, 31),
    "3": (62.5, 16),
    "4+": (64.0, 25),
}
COUNT_RELIABILITY_BASIS: Final[str] = (
    "fresh photo counts of objects that were present, by the count reported; 4+ pools every count of 4 or more"
)
#: The same, for a count C1 replaced with LFM3's boxes (`count_basis: "lfm3_boxes"`). VisionBench
#: `benchmarks/lfm3_same_label_gate.py` -> `results/lfm3_same_label_gate.json`, from the C1 gates' cached rows, on objects
#: that were present (truth >= 1), the population the round 26 table uses: photos round 33, flat round 35. A count C1
#: did not replace (0, an unparsed reply, LFM3 unavailable) keeps the round 26 table on photos and none on flat images.
#: Since 2026-12-27 on OpenVINO's replies (`ov_new`); the ONNX fallback's are `ort_new` in the same file.
COUNT_RELIABILITY_LFM3: Final[dict[str, dict[str, tuple[float, int]]]] = {
    "grounding_dino": {"1": (84.0, 50), "2": (72.4, 29), "3": (61.1, 18), "4+": (57.1, 35)},
    "florence2": {"1": (84.8, 79), "2": (93.1, 29), "3": (80.0, 15), "4+": (73.8, 65)},
}
#: The same with absent objects included; see `COUNT_AGREEMENT_FUSED_ALL` for the source and the mix.
COUNT_RELIABILITY_LFM3_ALL: Final[dict[str, dict[str, tuple[float, int]]]] = {
    "grounding_dino": {"1": (61.8, 68), "2": (58.3, 36), "3": (57.9, 19), "4+": (47.6, 42)},
    "florence2": {"1": (77.9, 86), "2": (87.1, 31), "3": (80.0, 15), "4+": (70.6, 68)},
}
COUNT_RELIABILITY_LFM3_BASIS: Final[dict[str, str]] = {
    "grounding_dino": (
        "photo counts made by LFM3's boxes, by the count reported: `exact_pct` for objects that were present, "
        "`exact_pct_including_absent` with absent look-alikes mixed in; 4+ pools every count of 4 or more"
    ),
    "florence2": (
        "flat-image counts made by LFM3's boxes, by the count reported: `exact_pct` for objects that were present, "
        "`exact_pct_including_absent` with absent objects mixed in; 4+ pools every count of 4 or more"
    ),
}
#: `count_objects`' `count_agreement` (Tool_Assertions_Plan step C2, 2026-11-07): whether LFM2.5-VL's own count
#: (`COUNT_CHECK_COUNT`, parsed by `analysis._reply_count`) equals the detector's count before the LFM step, and how often
#: the reported count was exact in each case. VisionBench `benchmarks/step_c2_agreement.py` -> `results/c2_agreement.json`
#: (rule fixed before the run: agree exact >= 15 points more often than disagree, each n >= 20, on round 26 and round 27):
#: photo counts at the defaults, objects that were present. Round 26 +54.0 points, round 27 +70.2. Pairs: (pct, n).
COUNT_AGREEMENT_EXACT: Final[dict[str, tuple[tuple[float, int], tuple[float, int]]]] = {
    "agree": ((89.7, 78), (97.8, 91)),
    "disagree": ((35.7, 56), (27.6, 29)),
}
#: The same question asked of the count C1 reports (2026-11-27, VisionBench `plan_c2_fused_agreement.py` ->
#: `results/plan_c2_fused_agreement.json`, the original C2 rule committed before the run, each path judged on its own):
#: LFM2.5-VL's count against the fused count, on objects that were present. Photos round 33: agree exact 85.6% (n 97),
#: disagree 29.8% (n 47). Flat round 35: 87.8% (n 131), 44.9% (n 69). Both passed ("passed on one set" each).
#: Re-scored 2026-12-27 with the same-label box rule (`lfm3_same_label_gate.py`, the same rounds, so images seen before),
#: on OpenVINO's replies (`ov_new`). The ONNX fallback (`ort_new`) is within 4 points on each.
COUNT_AGREEMENT_FUSED: Final[dict[str, dict[str, tuple[float, int]]]] = {
    "grounding_dino": {"agree": (85.1, 94), "disagree": (36.8, 38)},
    "florence2": {"agree": (94.3, 123), "disagree": (58.5, 65)},
}
#: The same with the pairs whose object is absent (38% of round 33, chosen to resemble something visible; 33% of round
#: 35), since a caller does not know which case it has. Both tables, and the two below, cover reported counts of 1 or more
#: that the crop check did not lower: VisionBench `benchmarks/count_agreement_by_reported.py` (2026-12-28, saved replies).
COUNT_AGREEMENT_FUSED_ALL: Final[dict[str, dict[str, tuple[float, int]]]] = {
    "grounding_dino": {"agree": (66.7, 120), "disagree": (31.1, 45)},
    "florence2": {"agree": (89.2, 130), "disagree": (54.3, 70)},
}
COUNT_AGREEMENT_FUSED_BASIS: Final[str] = (
    "how often a reported count of 1 or more was exact when a second model (LFM2.5-VL) gave the same count, or a "
    "different one: `exact` when the object was present, `exact_including_absent` with absent look-alikes mixed in"
)
COUNT_AGREEMENT_ZERO_NOTE: Final[str] = "no figure for a count of 0: these were measured on counts of 1 or more"
COUNT_AGREEMENT_BASIS: Final[str] = (
    "how often the reported count was exact when a second model (LFM2.5-VL) gave the same count, or a different one; two "
    "sets of photo counts, objects that were present"
)
#: `count_objects`' `presence_note`: C4 (VisionBench `absent_c4.py` -> `results/absent_c4.json`, 229 checked-absent
#: objects that fit the scene and 230 present ones; 69.1% from round 26's look-alike absent stratum,
#: `count_gate2_round26.json`), all measured before C1's LFM3 boxes and the crop check. Worded as the tool's docstring
#: opening words it.
COUNT_PRESENCE_NOTE: Final[str] = (
    "A count of 0 is the best local sign that something is absent, not proof, and a count of 1 or more is not proof that "
    "it is there: absent objects that fit the scene were counted 30% of the time, look-alikes 69%, present ones 95% "
    "(measured before later checks that can turn a count into 0 but never a 0 into a count)."
)

#: `detect_objects`' `top_box_reliability` (Tool_Assertions_Plan step B, item 5): how often the first (highest-scoring)
#: SAM 3 box landed on a labelled instance. VisionBench `benchmarks/detect_top_box.py` -> `results/detect_top_box.json`
#: (sprint R's tune half, 330 queries: 70.9%; confirm half, 354 queries: 72.9%; COCO and phase 11 photos, the
#: shipped 0.125 post-processing). `detect_wrong_boxes.py`'s docstring quotes the same two figures.
DETECT_TOP_BOX_PCT: Final[tuple[float, float]] = (70.9, 72.9)
DETECT_TOP_BOX_BASIS: Final[str] = "684 queries on photos, how often the first box landed on a labelled instance"

#: The defect probe's operating figures, quoted with every probe anomaly and every `structured_analysis` result
#: (Tool_Assertions_Plan step B, item 6). VisionBench `benchmarks/defect_round10.py` -> `results/defect_round10.json`,
#: probe `dinov2-large-clspmean__r7__std` (the shipped one; the rule's primary): round 10, 299 user-graded images from
#: six generators no probe trained on, at the probe's own (round 7) threshold: 44.8% of the 154 defective images
#: flagged, 84.1% of the 145 clean ones left alone (image level: any hand or face crop above threshold).
#: (The plan's handoff names `ai_defect_e2e.py`; that script's round 8/10/11 figures are a different, smaller set.)
DEFECT_PROBE_CATCH_PCT: Final[float] = 44.8
DEFECT_PROBE_CLEAN_LEFT_PCT: Final[float] = 84.1
DEFECT_PROBE_N_DEFECTIVE: Final[int] = 154
DEFECT_PROBE_N_CLEAN: Final[int] = 145
DEFECT_PROBE_BASIS: Final[str] = "299 images from six generators the probe never trained on"
DEFECT_NOT_FLAGGED: Final[str] = "not flagged (misses about half of defective images)"
DEFECT_FLAGGED: Final[str] = "flagged for a look"

#: `caption(verify_objects=true)`'s notes (Wave 1 CAP-3, 2026-12-04; VisionBench `wave1_cap3_confirm.py` on fresh
#: coco_chair3). Only the COCO object types CHAIR's matcher finds are checked (`caption_objects.mentioned`).
VERIFY_OBJECTS_NOTE: Final[str] = (
    "Checked with SAM 3: on fresh photos an object it could not box was invented 92.7% of the time (6.7% for a boxed "
    "one). It flags about half of invented objects, so an empty unverified list does not mean nothing was invented. "
    "Only the 80 COCO object types are checked; other things the caption names are not."
)
VERIFY_OBJECTS_FLAT_NOTE: Final[str] = (
    "Not checked: this looks like a flat image (clip art, chart, screenshot or document), where the check was not "
    "measured."
)
VERIFY_OBJECTS_UNAVAILABLE_NOTE: Final[str] = (
    "Not checked: SAM 3 could not load (it is gated on Hugging Face, or there was too little free memory)."
)

#: MUSIQ, the technical quality model (`image_quality.py`).
DEFAULT_IQA_MODEL: Final[str] = "86Cao/IQA-ONNX-Models"

#: The commit each default model is loaded at, so a change pushed to the model's repository cannot reach a user before
#: it has been checked here. These are the commits every measurement was made on. The remaining models are pinned beside
#: their own names (`*_REVISION`).
MODEL_REVISIONS: Final[dict[str, str]] = {
    DEFAULT_FLORENCE2_MODEL: "4271c66b88cdbc05735372ec13b2360108de5317",
    DEFAULT_GROUNDING_DINO_MODEL: "a2bb814dd30d776dcf7e30523b00659f4f141c71",
    DEFAULT_SAM3_MODEL: "3c879f39826c281e95690f02c7821c4de09afae7",
    DEFAULT_SAM2_MODEL: "ee5bba1d82bb8749febdf90f45e84b687142ba03",
    DEFAULT_AESTHETIC_MODEL: "32bd64288804d66eefd0ccbe215aa642df71cc41",
    #: Named by `data/defect_probe.json`'s `backbone_model`.
    "facebook/dinov2-large": "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
    DEFAULT_IQA_MODEL: "2e32ab1ad40c592da9d199f4c7fb8a2383bbae94",
}


def model_revision(model_id: str) -> str:
    """The pinned commit of a default model; `main` for a model the user chose with a command-line option."""
    return MODEL_REVISIONS.get(model_id, "main")
