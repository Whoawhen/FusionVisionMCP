# CV_QUALITY_IMPROVEMENT_PLAN.md

Status: **CLOSED by the user 2026-12-24.** P6 shipped; P1 and P7 failed (R.6); P2 closed; P5 never run; P3 and P4 are
parked in `Open_Ideas_By_Tool.md`. Before that: **reviewed 2026-12-23 (Opus 5.5). Review Section R supersedes everything below where they disagree.** Written
by another model (Ergo). The review read only cached data: no model calls, nothing run, no source changed.
Second pass the same day (Opus 5.6): P6's, P1's and P7's inputs were re-checked against the raw rows, three points were corrected in place
(marked "corrected"), and step 1's harness was written and checked. **Step 1 ran 2026-12-23 and PASSED (R.4); R.5, the `boxes` argument, SHIPPED the same day
(parity 159 / 159). P1 and P7 were screened 2026-12-24 and both FAILED (R.6). Nothing here is left to run: P5 waits on a
user decision, P3 and P4 are parked.**

## R. Review (2026-12-23, Opus 5.5): supersedes below

**Verdict.** None of the seven proposals is needed for the GitHub release. The user is wrapping the project up and does
not want its scope widened, so every step below is optional and waits for the user's go.

- **Three are worth a cheap screen if the user wants them:** P6 (caller boxes), P1 (flat images only) and P7.
- **One needs a decision before anything runs:** P5 is a coverage claim, the same kind of thing the user declined on
  2026-12-19 ("no count probability field").
- **Two are parked as too large for a wrap-up:** P3 needs a calibrator refit and a fresh VQA round; P4 adds a new
  1.3B model, and its bars are already out of date.
- **One drops:** P2 cannot meet its own time limit.

The call sites the plan cites were spot-checked and hold (`locate_related` 435, `lfm3_box_count` 913, `finish_count`
1069, `vqa_answers` 1754, `verify_presence` 2182). `crop_features` and `answer` exist with the signatures the PoCs
use. `Kosmos2_5ForConditionalGeneration` imports in this `.venv` (transformers 5.19).

### R.1 Offline checks run in this review (cached rows only)

- **P6: instance choice explains all of the false touching.** Source: `gd_sam2_held_compare.json` rows, split by
  `gd_sam2.labelled_instances`.

  | Rows | Contacts agreed | Separate pairs called touching |
  | --- | --- | --- |
  | labelled instance located | **80 / 87 (92.0%)** | **0 / 10** |
  | wrong instance located | 9 / 24 | **23 / 43** |

  - Every one of the 23 false touches comes from a wrong instance. So the plan's premise holds: geometry is not the
    bottleneck.
  - On this proxy, the plan's oracle bar of "contacts >= 95%" would fail at about 92%. The bar is too high. The
    proxy's masks come from Grounding DINO boxes, not truth boxes, so the oracle run itself may land a little
    differently.
- **P1: only flat overcounts can be fixed.** The proposal can only merge boxes, so it can only lower a count. Source:
  the ORT 1.32 LFM3 rows (`plan_c1_flat_r35_lfm3_boxes_ort132.jsonl`, `plan_c1_confirm_r33_lfm3_rows_ort132.jsonl`,
  parsed replies, raw LFM3 count).

  | Set | Over | Under |
  | --- | --- | --- |
  | Flat 6+ (41 parsed) | 7 | 14 |
  | Photo 6+ (21) | **1** | **10** |

  - Corrected: the photo row first read 41 rows, 1 over and 30 under, because it pooled the file's two arms. The 21 rows
    above are the shipped `lfm3_boxes` arm alone. The conclusion is the same.
  - **Drop the photo half.** Photo crowds are undercounted, not fragmented.
  - On flat images the ceiling is 7 rows, so the plan's +4-point bar (about 2 rows) can be reached.
- **P3:** the 23.4% out-of-fold confident coverage holds (`x1_vqa_calibrator_v2.json` → `oof_coverage_pct`, 96.0%
  right).

### R.2 Errors and problems in the sections below

- **P1's PoC does not do what the text says.** The merge test needs `iou(mi, selected[i]) >= 0.9` and
  `iou(mj, selected[j]) >= 0.9` as well as `iou(mi, mj) >= 0.9`. Together these say the two boxes' own masks are
  already about the same mask. That is a near-duplicate, which `geometry.nested_indices` already drops. It is not a
  whole-object parent that covers two different fragments.
  - The rule the text describes is containment: the parent mask covers each selected mask, and is clearly larger.
    Write that before fixing any rules.
  - **The technical risk the plan does not name:** SAM2's candidate masks for a box prompt mostly stay inside the box.
    A candidate that covers the whole spotted ball when prompted with a box around one spot may simply never appear.
    The controls-first step tests exactly this, so keep it first.
  - **The likelier failure is the positives.** Petals of one flower, or same-coloured discs that touch, also share a
    whole-object parent (the ring). Nothing in the masks separates "spots on a ball" from "petals on a flower"; only the
    asked-for name does. Expect the touching and overlapping ring fixtures to merge into one, and score them in the
    first run, not after the negatives.
  - Corrected: on onnxruntime 1.32 the literal spotted ball counts **18**, not 19 (`plan_c0_controls_rows_ort132.jsonl`).
  - The 20.2 s in the closed Stage 0 was automatic mask generation, not box-prompted SAM2. So the 2 s budget here is
    plausible.
- **P2 cannot meet its own time limit.** SAM 3's image encode is about 6 s on this CPU: in Wave 0B S2, four names on
  one image took 26.6 s uncached and 8.9 s cached. The flipped view is a different image, so the encode cache cannot
  serve it. The plan's 3 s limit would therefore fail by design, and batching the two views does not halve CPU work.
  - The idea is also weak in principle. The C4 false boxes are mostly real look-alike objects (a fork-like utensil, a
    phone-like screen), and those stay put under a mirror.
  - **Drop**, unless the user would accept about +7 s on an opt-in flag. Even then, the 100-item AUROC screen would
    have to come first.
- **P3's screen sample is biased.** The 50 misses were chosen because the answer is in the OCR text, so the catch
  rate on them says little about questions in general. Score the signal on all 341 run #6 text questions instead,
  against `check_consistency` on the same questions.
  - The refit means re-asking 1,834 questions with a blank image (about 2 to 3 h of CPU), then a fresh VQA round that
    the user has to label. That is too large for a wrap-up.
- **P4's baseline is from before the ASCII map.** The map shipped today (`0a0f755`).
  - Of the 20 diagnosed tables, NFKC alone made **12** right, and **106** of the 166 lost cells were Unicode forms
    (VisionBench `a24d6df`). About 60 lost cells and about 8 tables remain, so "+3 tables, +20 of 166 cells" has to be
    restated against the shipped pipeline.
  - Stage 2's bar of "real returned-right > 15/29" is **already met by the baseline**: the NFKC re-score with the
    classifier off gave 16/29 (`19e04a0`).
  - The plan says nothing about generation speed. A 1.3B decoder writing up to 1024 tokens on CPU will probably take
    tens of seconds per page against its 8 s limit, so Stage 0 timing is the likely stop.
  - It would also be a new model with a new `MODEL_MEMORY_GB` entry. **Parked.**
- **P5 runs into a user decision.** On 2026-12-19, after the count calibrator failed, the user closed the confidence
  work with no count probability field. A `count_interval` with `level: 0.9` is a coverage claim of the same kind,
  even though it is not a probability.
  - Two problems with the method:
    - The width test compares a two-sided 90% interval with `[count, possibly_more.upper]`, which points upward only
      and covers about 80%. That is not a like-for-like width comparison.
    - Rounds r40 (look-alike absent) and r33 (generalist) are not exchangeable. That is exactly what leave-one-round-out
      will expose, so expect the r40 fold to fail coverage.
  - The replay costs no model calls, but per the "no runs without a decision" rule it waits for the user to say an
    interval is in scope at all.
- **P7's bar is tighter than it reads.** On the 47 defective / 47 clean set:
  - Specificity is 38/47, and >= 85.9% means **41/47**: 3 of the 9 false positives fixed.
  - "Sensitivity falls by <= 2 points" means **no** detected defect lost, since one is 2.1 points.
  - The probe's threshold was set on single-crop scores. A median over 5 crops shifts the score distribution, so also
    report specificity at matched sensitivity. Otherwise a lower-variance score could pass by moving the operating
    point.
  - Corrected again 2026-12-24: the hand and face detections **are** cached, for all 94 images
    (`ai_defect_rescore_gdino_boxes.json`), so the screen ran DINOv2 only.
  - The threshold is 0.964, so a median over jittered crops can easily pull a true defect under it. With no lost defect
    allowed, a fail is the likely result.
  - That set is the probe's only unseen end-to-end set. Screening on it uses it up, so any ship needs the fresh
    user-graded set the plan already names.
- **Governance line 40.** The repo treats Chinese-developed models as a preference since 2026-12-20, not a bar. The
  plan applies a stricter bar because its own brief said so. No proposal here depends on the difference; it only
  changes why LightOnOCR is excluded, and that is not proposed during a wrap-up.

### R.3 What survives, and the order

Pause for the user's go between steps. "Sonnet" means a new session with a handoff; models are never switched
mid-session. None of these steps is needed for the release.

| # | Step | Model | Cost | Stops for |
| --- | --- | --- | --- | --- |
| 1 | **P6 oracle run. DONE 2026-12-23: PASS** (R.4; VisionBench `benchmarks/p6_oracle_boxes.py`). It earns the opt-in `boxes` argument specified in R.5, quoted as an upper bound. | Opus (run, verdict); Sonnet 5.5 (API) | minutes of CPU (SAM2 only); then the API | the user's go; the user deciding whether the API is worth adding to a release |
| 2 | **DONE 2026-12-24: FAILED (R.6).** **P1 controls-only screen, flat images.** Fix the PoC to the containment rule first (R.2). Then run the 18 C0 fixtures, both prompt modes, on the cached ORT 1.32 boxes (SAM2 only): `neg_spotted_ball` (literal) and the touching / overlapping rings first. Stop on any broken negative, on any positive that was exact and no longer is, or if the spotted ball does not fall from 18 to 1. Only a pass earns the cached r35 replay, with the plan's rules restricted to flat images. | Opus 5.5 | minutes of CPU | the user's go |
| 3 | **DONE 2026-12-24: FAILED (R.6).** **P7 jitter screen.** Use the plan's rules as restated in R.2 (41 / 47 clean, 0 defects lost), plus parity (the single-crop arm gives 27 / 47 caught and 38 / 47 left alone), the matched-sensitivity report and a median added time <= 1.5 s per image. A pass earns a fresh user-graded set, not a ship. | Opus 5.5 (rules); Sonnet (harness) | about 1 h CPU | the user's go; a pass also needs the user's labelling time |
| 4 | **P5 replay.** Run it only if the user says a count interval is in scope despite the 2026-12-19 decision. Fix the width comparison first: compare at matched coverage, or report coverage only. | Opus 5.5 | seconds | **the user's decision** |
| — | P3 (modality dropout) | parked: refit plus a fresh VQA round; rescope the screen to all 341 text questions if it is ever reopened | — | the user, after the release |
| — | P4 (Kosmos-2.5) | parked: new model, stale bars (R.2); Stage 0 timing comes first if it is ever reopened | — | the user, after the release |
| ✗ | P1's photo half, P2 | closed in R.1 / R.2 | — | — |

### R.4 Step 1: the harness, and what changed from the first review

**Result (2026-12-23, rules `51df035`, one run, 3 min): PASS, all four rules.**

| Arm | Contacts (106) | with a distractor (67) | one of each (39) | Separate called touching (53) |
| --- | --- | --- | --- | --- |
| Shipped | 88 | 51 | 37 | 23 |
| Correct boxes | **99** (+10.4 points, CI 4.7 to 17.0; 11 gained, 0 lost) | 62 | 37 | **5** |
| Boxes off by up to 10% a side (reported, no rule) | 91 | 60 | **31** | 4 |

- Rule 4 passed exactly at its limit (5 of 5). 4 of the 5 are all of the `held_distractor` pairs labelled separate.
- **Inexact boxes hurt when there is one of each object:** 6 contacts lost, 0 gained. With a distractor they still help
  (11 gained, 2 lost). So `boxes` is for picking between several instances, not a general improvement, and the tool
  description must say so.
- This is an upper bound on seen photos. It does not measure whether a caller picks the right box.

Before the run: `check` (no model) passes: 106 held and 53
separate pairs, every image and box usable, and the cached baseline is 88 / 106 and 23 / 53. The scorer was tried on
made-up rows: "no change", a parity break and an incomplete run all fail, and a perfect result passes.

- **Data is round 12 only.** The first review said r12 and r12b, but all 159 pairs are r12's. r12b's images are on D:
  and are not needed.
- **The bar changed.** "Contacts >= 92%" equalled what the proxy predicts (80 / 87), so it would have been a coin flip.
  The rules now ask whether caller boxes beat the shipped path:
  1. the shipped arm reproduces the P5 screen's result on every row;
  2. the contact gain's paired 95% interval is above 0;
  3. `held_single` loses at most 1 pair;
  4. at most 5 of 53 separate pairs are called touching (shipped: 23).
- **Grounding DINO is not run.** The shipped arm reuses the boxes the P5 screen recorded the same day, whose parity with
  `locate_related` was checked on every row.
- **One arm is reported only:** labelled boxes with each edge moved by up to 10%, because a caller's box is not exact.
- Four of the six contacts missed with the right instances have a gap of 2.8 to 4 px, just over the 2 px rule. Caller
  boxes cannot fix those, and the 5 px tolerance is already closed.

```
cd C:\AI\Projects\VisionBench
C:\AI\MCP\FusionVisionMCP\.venv\Scripts\python.exe benchmarks\p6_oracle_boxes.py check
git add benchmarks/p6_oracle_boxes.py    # commit the rules before the run
C:\AI\MCP\FusionVisionMCP\.venv\Scripts\python.exe benchmarks\p6_oracle_boxes.py
```

### R.5 Step 1b: the `boxes` argument: SHIPPED 2026-12-23 on the user's decision

- **Signature:** `spatial_relations(..., boxes: list[list[float] | None] | None = None)`, pixels `[x1, y1, x2, y2]`,
  aligned with `objects`; `null` means locate that name as today.
- **Where:** give `analysis.locate_related` an optional `boxes=None`, so ids, order, the 12-object ceiling, `not_found`
  and `truncated_objects` stay in one place. `_spatial_measurement` does not pass it, so `query_image` is unchanged.
- **Box handling:** `segment`'s, not the PoC's. Reject a wrong length, x2 <= x1, y2 <= y1 or a box wholly outside the
  image; otherwise clip and floor/ceil to int pixels. The PoC truncates and refuses any box that crosses the edge.
- **Output:** a supplied entry carries `score: null` and `box_source: "caller"`. The key is absent when `boxes` is not
  given, so the default output stays byte-identical.
- **Tests** (stub detector and segmenter): default output unchanged; all boxes supplied means no detector call; a mixed
  list; each rejected input; two entries with the same name keep distinct ids.
- **Parity:** the shipped tool against the oracle run's T arm, all 159 pairs.
- **Docs:** the tool description, `manifest.json`, README and `CLAUDE.md`. State the figure as "with the correct boxes
  supplied", never as the tool's own accuracy, and say to pass boxes only when a name has several instances (R.4).

### R.6 Screens of 2026-12-24: P1, P7 and CountGD on crowds, all FAILED

Rules were committed before each run (VisionBench `aafebbf` for P1 and P7, `acb28e0` for CountGD).

- **P1** (`p1_parent_mask_controls.py`, 18 controls x 2 name modes): the literal spotted ball went 18 -> **15** (needed 1),
  and `row5_overlap30` broke (5 -> 4) in both modes. None of 12 cover / size settings passed: the best got the ball to 8
  and broke 5 correct counts. SAM2 mostly does not propose the whole ball from a box around one spot. **Closed.**
- **P7** (`p7_crop_jitter_screen.py`, 47 defective / 47 clean; single-crop parity 94 / 94): clean images left alone
  38 -> **40** (needed 41), defects caught 27 -> **25** (3 lost, 1 gained), **+4.4 s** a picture (limit 1.5). At the same
  number caught it leaves the same 38 alone, so it only moves the operating point. **Closed.** The set is now used up.
- **CountGD on crowds** (`countgd_crowd_screen.py`; the user's question, not part of this plan). It had only been tried on
  synthetic shapes. Its count replaced the shipped one on the 64 photos of rounds 36 and 37 where `crowd_range` shows.
  - Exact 40 -> **34** (7 gained, 13 lost; -9.4 points, CI -21.9 to +4.7), mean error 1.45 -> **2.95**, too high on 19
    (shipped: 2), and 2 correct small counts broke. The best of 18 threshold / filter settings only tied (40).
  - It did better on the 17 photos of 10+ objects (exact 8 -> 10, error 3.41 -> 1.76), too few to act on, and it is
    unreliable below that: 4 mangoes counted as 85, 6 chess pieces as 0.
  - No ONNX export was found; it ran in PyTorch, 5.3 s an image with two processes sharing the CPU. **Closed.**

---

**Audit date:** 2026-12-23
**Repository:** `C:\AI\MCP\FusionVisionMCP`
**Scope:** CV quality, accuracy, recall, and hallucination audit; no source changes.
**Benchmark location:** `C:\AI\Projects\VisionBench` — `CLAUDE.md:10-23` confirms the old `benchmarks/` tree is no longer in this checkout.

---

## 0. Executive Result

Seven proposals survive the anti-duplication and constraint checks:

1. **SAM2 multi-mask consensus** to repair LFM3’s sub-object fragmentation in `count_objects`.
2. **Horizontal-flip self-consistency** as an opt-in verification signal for `detect_objects`.
3. **Modality-dropout consistency** to improve `query_image` reliability and confidence calibration.
4. **Kosmos-2.5 as a non-Chinese document/table reader**, beginning with the already-diagnosed table-cell error slice.
5. **Split-conformal count intervals** that report calibrated sets instead of brittle point estimates, without reopening the closed count-probability work.
6. **Caller-grounded boxes for `spatial_relations`**, using the missing signal that automatic instance selection could not infer.
7. **Crop-jitter stability for the AI-defect probe**, targeting false-positive hand/face crops without another model.

No proposal lowers an existing confidence floor, changes LFM prompts or token budgets, introduces a Chinese-developed model/base, requires GPU execution, uses a ToS-restricted training set, or fine-tunes a model.

The following frequently suggested ideas are **not** proposed because they are already completed, rejected, or blocked: CountGD, tiling, visual exemplars, CLAHE/RL/Wiener/Restormer, lowered counting floors, OWLv2/SAM3 as the primary counter, PP-OCR medium-model swaps, Windows OCR, docTR, Surya, Granite-Docling, TableFormer/TableReadLab, DePlot, 5 px spatial tolerance, automatic proximity-based instance selection, MediaPipe whole-body anatomy, and the previous margin-only/nested-box/PDF/TableFormerV2 proposals in `CV_Quality_Improvement_Plan_2.md`.

---

## 1. Governance, Repository, and Pipeline Map

### 1.1 Governance actually applied

Read and applied:

- `CLAUDE.md` in full, including per-tool measured rules.
- `Future_Ideas/README.md`, `frontier_capability_gaps.md`, `Open_Ideas_By_Tool.md`, both existing `CV_Quality_Improvement_Plan*.md` files, `Lagging_Tools_Improvement_Plan_2026-12-18.md`, `Handoff_And_Specialists_Plan.md`, `NEXT_GEN_IMPROVEMENT_PLAN.md`, `Chinese_Models_Gate_Plan.md`, and the archived counting/OCR/table/status records.
- `Future_Ideas/archive/counting_problem_statement.md`.
- Raw results in `C:\AI\Projects\VisionBench\benchmarks\results\`, `scratch\`, and `reports\`.

**Important delta:** the repository relaxed “no Chinese models” to a preference on 2026-12-20 (`Future_Ideas/Open_Ideas_By_Tool.md:13-17`; `Chinese_Models_Gate_Plan.md:17-21`). The user’s instruction for this audit is stricter, so this plan treats **no Chinese-developed model or base as a hard exclusion**, not a preference.

Also applied:

- Local CPU only; no model larger than the current 3B-class envelope.
- No fine-tunes/LoRAs.
- No training on synthetic distillation data; all model use here is inference-only.
- No images or crops returned as a workaround for the caller’s vision.
- Every output-changing idea requires a VisionBench gate, with rules fixed before the run and a fresh confirmation round before shipping.
- Existing floors and thresholds remain unchanged unless a proposal explicitly says otherwise.

### 1.2 Entry points and MCP surface

- CLI: `src/fusion_vision_mcp/cli.py:61-279`; executable entry: `src/fusion_vision_mcp/__main__.py:12-15`.
- Server construction: `src/fusion_vision_mcp/__init__.py:319-361`; lazy model/memory lifespan: `__init__.py:84-316`.
- Tool registration: `src/fusion_vision_mcp/tools/__init__.py:43-50`; every result is wrapped by `finite_json` at `tools/__init__.py:19-40` and `jsonsafe.py:14-27`.
- Image/PDF ingestion: `images.get_images` at `src/fusion_vision_mcp/images.py:134-159`; crop preprocessing: `images.crop_region` at `images.py:35-41`.
- Photo/flat routing: `routing.choose_count_backend` at `src/fusion_vision_mcp/routing.py:168-254`.
- Shared detection execution: `detection_policy.execute_detection` at `src/fusion_vision_mcp/detection_policy.py:29-103`.

Registered tools, in client order:

| Module | Tool definition |
|---|---|
| `tools/text.py` | `ocr` `:42`, `caption` `:163`, `process` `:414` |
| `tools/detection.py` | `detect_objects` `:126`, `dense_region_caption` `:273`, `count_objects` `:295`, `segment` `:658`, `estimate_depth` `:733`, `spatial_relations` `:798` |
| `tools/vqa.py` | `query_image` `:36`, `classify_image` `:364`, `batch_analyze_images` `:407` |
| `tools/aesthetics.py` | `score_aesthetics` `:23`, `measure_framing` `:136` |
| `tools/status.py` | `server_status` `:11` |

### 1.3 Model and post-processing pipelines

| Capability | Current path |
|---|---|
| **OCR** | `PPOCREngine.readtext` `ppocr_engine.py:51-66`; layout zoning `layout.reading_blocks` `layout.py:255-316`; orchestration `analysis.ocr_pages` `analysis.py:1467-1520`; orientation `_read_upright_turn` `analysis.py:1402-1417`; sharpened pass `_sharpened_extra` `analysis.py:1527-1539`; LFM extra reading `_lfm_extra` `analysis.py:1545-1557`; non-English fallback `EasyOCREngine` `easyocr_engine.py:9-71`. |
| **Caption** | `caption_parts_with_regions` `analysis.py:1909-1991`; default ONNX LFM2.5 `lfm_onnx.py:64-251`; deep bf16 `lfm.py:26-67`; Florence-2 fallback `florence2.py:19-157`; `visible_text_line` `analysis.py:1846-1861`; object verification `verify_objects` `analysis.py:1994-2035`. |
| **VQA** | `vqa_answers` `analysis.py:1754-1814`; OCR prompt `lfm_vqa_prompt` `analysis.py:1727-1735`; consistency `_vqa_consistency` `analysis.py:325-342`; presence verification `verify_presence` `analysis.py:2182-2246`; confidence features `vqa_confidence.py:40-82`; answer token probabilities `lfm_onnx.py:242-251`. |
| **Detection** | SAM3 `sam3.py:48-127`; Grounding DINO `grounding_dino.py:77-220`; photo route `_photo_detect` `detection_policy.py:149-180`; flat route `_flat_locate` `detection_policy.py:129-146`; per-name wrapper `_detect_one` `tools/detection.py:80-110`. |
| **Counting** | Post-detection `finish_count` `analysis.py:1069-1122`; LFM3 boxes `lfm3_box_count` `analysis.py:913-957`; parser/filter `lfm3_boxes.py:38-103`; box-only deduplication `geometry.nested_indices` `geometry.py:822-860`; crop arbitration `crop_check` `analysis.py:996-1066`; shared report `count_report` `analysis.py:1125-1154`; cross-check-only `count_image` `analysis.py:1157-1172`. |
| **Tables** | `read_tables` `tables.py:314-342`; aggressive mode `aggressive_tables` `tables.py:300-307`; Heron `tables.py:148-176`; Table Transformer `tables.py:126-146`; cell assignment `cell_text` `tables.py:266-276`. |
| **Spatial** | `locate_related` `analysis.py:435-466`; `Sam2.segment` `sam2.py:37-62`; `geometry.relation` `geometry.py:200-272`; tool wiring `tools/detection.py:797-913`; VQA cross-check `_spatial_measurement` `analysis.py:469-485`. |
| **Defect/artifact** | `analyze_inspection` `inspection.py:459-483`; crop probe `_check_defect_probe` `inspection.py:378-455`; DINOv2 features `_probe_features` `inspection.py:362-375`; crop extraction `defect_probe.padded_box` `defect_probe.py:51-58`; scoring `defect_probe.score` `defect_probe.py:61-64`. |

---

## 2. Verified Scoreboard and Discrepancies

### 2.1 Metrics used by this plan

All values below were read from raw JSON/JSONL through DuckDB or directly from the small data files. “Exact” means exact object count; OCR “answer read” is not VQA accuracy; table “right” means correct shape plus at least 90% of cells exact.

| Area | Verified baseline | Exact source |
|---|---|---|
| Photo counting, current P2 replay | **64.5% exact** (`149/231`); absent **63.2%** (`55/87`); 1–3 **78.1%**; 6+ **47.6%** (`20/42`); median **22.64 s** | `C:\AI\Projects\VisionBench\benchmarks\results\wave_a_r33_p2_rerun.json` → `strata.all`, `strata.absent`, `strata."1-3"`, `strata."6+"`, `seconds_median` |
| Flat counting, ORT 1.32 | **78.7% exact** (`236/300`); 6+ **44.4%** (`20/45`); vector charts **51.5%**; absent **88.0%** | `C:\AI\Projects\VisionBench\benchmarks\results\plan_c1_flat_confirm_ort132.json` → `metrics.all.cand_exact_pct`, `metrics.by_truth_band."6+"`, `metrics.by_kind."vector charts"`, `metrics.absent_truth0.cand_exact_pct` |
| Look-alike absent counts, round 40 | P2 absent-zero **72.9%** (`140/192`); present 1–2 exact **92.4%** (`109/118`); trigger cost **15.77 s** | `C:\AI\Projects\VisionBench\benchmarks\results\wave1_p2_gate.json` → `absent`, `present`, `median_s.trigger_added_per_checked` |
| Counting controls | Fixture-name LFM3: negatives **8/8**, positives **9/10**, `neg_spotted_ball=1`; literal names: negatives **7/8**, positives **9/10**, `neg_spotted_ball=19`; shipped gate: fixture **8/8 + 8/10**, literal **7/8 + 9/10**, spotted ball **19** | `C:\AI\Projects\VisionBench\benchmarks\results\plan_c1_controls_prod.json` → `fixture.lfm3_boxes`, `literal.lfm3_boxes`, `fixture.gate_shipped0_lfm3_boxes`, `literal.gate_shipped0_lfm3_boxes` |
| Detection, C4 | False presence **21.0%** (`48/229`); present recall **84.3%** (`194/230`) | `C:\AI\Projects\VisionBench\benchmarks\results\absent_c4.json` → `tools.detect_objects.false_presence`, `tools.detect_objects.recall` |
| Detection, phase 11 run #6 | Absent boxed **9.5%**; first box **67.6%**; overall recall **65.3%**; app/web **40.2%**, game UI **55.0%**, everyday photos **91.5%** | `C:\AI\Projects\VisionBench\reports\visionbench_report_20261221_225314.json` → `sourced.detect_absent_boxed_pct`, `detect_first_box_precision_pct`, `detect_recall_pct`, `by_kind.detect_recall_pct` |
| Detection, held-out gate | SAM3 detect recall **76.4%**; phase-11 absent boxed **9.0%**; first box on separate held set **72.9%** (`258/354`) | `C:\AI\Projects\VisionBench\benchmarks\results\replacement_gate2_confirm.json` → `metrics.sam3`; `detect_top_box.json` → `confirm` |
| OCR photos | OT0 answer-read rate **78.6%** on 154 round-22 confirm questions; pre-OT0 **73.4%**, +8/−0, CI **1.9–9.1** | `C:\AI\Projects\VisionBench\benchmarks\results\step3_ot_gate.json` → `r22_confirm`, `r22_confirm.ci_any` |
| OCR real blur | Key phrases **51.9% → 62.2%**, +10.3, CI **6.7–14.3**; heavy subset **20.8% → 29.2%** | `C:\AI\Projects\VisionBench\benchmarks\results\ocr_blur_lfm_confirm.json` → `confirm.pool_confirm`, `confirm.by_severity.heavy` |
| Tables, round 45 H1 | Real: found **63.0%** (`29/46`), shape-right **43.5%** (`20/46`), returned-right **14/29 = 48.3%**; rendered returned-right **82/96 = 85.4%**; one table on 108 negatives | `C:\AI\Projects\VisionBench\benchmarks\results\tables_round45_gate.json` → `H1.S_all`, `H1.R`, `H1.neg_with_table*` |
| Table-cell loss diagnosis | On 20 shape-right/wrong tables: **166** lost cells; **134 misread**, 16 empty, 9 box misses, 5 crossing, 2 spill | `C:\AI\Projects\VisionBench\benchmarks\results\p3a_cell_loss_diagnosis.json` → `tables`, `lost_cells`, `causes` |
| VQA, run #6 | Text accuracy **70.7%** (`241/341`); **50 of 100** text misses already had the answer in OCR | `C:\AI\Projects\VisionBench\benchmarks\results\plan1218_run6_mining.json` → `vqa.by_type.text`, `vqa.text_misses` |
| VQA confidence | Strict v1: **194/916 = 21.2%** confident, **95.4%** right, Wilson **91.4–97.5**; remaining **79.4%**; AUROC **0.744** | `C:\AI\Projects\VisionBench\benchmarks\results\x1_vqa_confirm_r34.json` → `v1.*` |
| VQA consistency | Flagged **8.7%**; quiet on **96.7%** of right answers; caught **30.8%** of wrong; error ratio **4.65×** | `C:\AI\Projects\VisionBench\benchmarks\results\wave0a_consistency_ocr_control.json` → `after_all` |
| Spatial relations | Held contacts **88/106 = 83.0%**; distractor **51/67 = 76.1%**; single **37/39 = 94.9%**; separate pairs falsely touching **23/53 = 43.4%** | `C:\AI\Projects\VisionBench\benchmarks\results\gd_sam2_held_compare.json` → `summary`; separate figure computed from `rows` where `label="separate"` |
| Defect probe | Round 10: sensitivity **44.8%**, specificity **84.1%**, image AUC **0.686**, on 299 images, 154 defective | `src\fusion_vision_mcp\data\defect_probe.json` → `measured.round10_test` |
| Defect probe end-to-end | Pooled 47 defective/47 clean: all checks **68.1% / 76.6%**; probe-only **57.4% / 80.9%** | `C:\AI\Projects\VisionBench\benchmarks\results\ai_defect_e2e.json` → `pooled` |
| Caption | Run #6 key phrases **79.9%**; only **40/316** missed phrases were already in OCR, so a fuller OCR consumer has a theoretical **2.55-point** ceiling before any other loss | `C:\AI\Projects\VisionBench\benchmarks\results\plan1218_run6_mining.json` → `caption.key_phrases_by_kind` |

### 2.2 Discrepancies and stale figures

1. **Flat 6+:** the older scoreboard says **40.0%**; the ORT 1.32 result says **44.4%** (`20/45`). Use **44.4%** for new work and preserve the old value only as history.
2. **Tables:** round-45 H1 raw is **14/29 = 48.3%** with the line classifier on. Later shipped notes use **15/29 = 51.7%**, rounded to **52%**, with the classifier off (`constants.py:544-559`). Fresh rendered round 49 with the ASCII map is **91/93**, not the same set as round-45’s **82/96**.
3. **Count reliability tables:** `COUNT_RELIABILITY_LFM3` and `COUNT_AGREEMENT_FUSED` were not recomputed for ORT 1.32; the current tool text still describes those older tables (`tools/detection.py:407-411`). Do not mix them with the new exact-count baseline.
4. **Run #6 rounding:** raw report values are OCR **80.8%**, caption keyword **71.9% / 72.9%**, key phrases **79.9%**. Some prose records round or restate these differently.
5. **VQA confidence:** strict v1 has **79.4%** below the cut; v2_auto has **80.1%**. Use v1 because `x1_vqa_confirm_r34.py` makes strict v1 primary and the shipped documentation uses it.
6. **Current `possibly_more` coverage is 80.0%** in run #6, while older `crowd_range` figures use different denominators and trigger states. They are not interchangeable.
7. **Caption OCR consumer:** only **40/1,569** missed phrases were already present in full OCR, a maximum **2.55-point** upside. A second OCR reading is not an automatic caption win; the earlier sharpened-only attempt was already rejected on time.

### 2.3 Current thresholds that must not drift silently

- Detection: SAM3 locate floor **0.125** (`constants.py:195`); fallback Grounding DINO **0.35** (`:188`).
- Counting: Grounding DINO **0.425** (`:52`); ordinary Grounding DINO default **0.15** (`:41`); candidate range floor **0.18** (`:59`); SAM3 crowd floor **0.3**, show at **4**, run when upper **≥3** (`:67-72`); weak count score **0.6** (`:82`); P2 score trigger **0.55** (`:163`).
- Counting geometry: duplicate IoU **0.55**, nested inside **0.90**, size ratio **0.85**, group mutual IoU **0.1** (`geometry.py:812-819`).
- OCR: detector box threshold **0.4** (`constants.py:499`); recognizer floor **0.75** (`:228`); line classifier off (`ppocr_engine.py:78-83`).
- Tables: agreement IoU **0.5** (`constants.py:523`); TATR floor **0.5** (`:531`); Heron detection floor **0.25**, table threshold **0.65** (`:551-552`).
- Nested box reorder replay moved **0** counts, so it is not an easy fix: `p7a_nested_replay.json` → `variants.A.pooled_gain_pts`, `variants.B.pooled_gain_pts`.

---

## 3. Anti-Duplication Registry

### 3.1 Completed work to build on—not re-propose

- **C1/C3/P2 counting:** LFM3 recount and crop arbitration are shipped. New work must compose with them, not replace them by default.
- **OT0 / sharpened / LFM extra OCR:** already shipped. A second reading exists in `ocr`; only the exact consumer and merge rule are gated.
- **Caption verification:** `verify_objects` is real and measured; do not claim cross-model caption verification is missing.
- **VQA verification:** `verify_presence`, `check_consistency`, and `answer_confidence` already exist.
- **ASCII table-cell map:** shipped. Re-run the current baseline before attributing cell gains to a new model.
- **Masks, segment, cutouts, depth, tables:** shipped capabilities; none is a greenfield idea.
- **Prior Plan 2 surviving items:** margin-only crop arbitration, PDF text-layer truth scoping, TableFormerV2 card verification, typed extraction, and UI grounding are already owned there. This plan does not rename them as new.

### 3.2 Rejected or closed approaches that must not return as “new”

| Family | Closed approach and evidence |
|---|---|
| Counting | **CountGD:** 8/10 positives but only 4/8 negatives, MAE 0.75 (`VisionBench\benchmarks\results\countgd_ported.json` → `summary`). |
| Counting | **2×2/3×3 tiled inference:** 5–12× latency and controls fell to 5/8 (`Future_Ideas/archive/counting_problem_statement.md:48`; historical record, not a current baseline). |
| Counting | **Visual exemplars** and **CIELAB interior boundaries:** broke the patterned negative controls; **lowered floors** fragmented the spotted ball and rod (`counting_problem_statement.md:49-55`). |
| Counting | **SAM3/OWLv2 as primary counter:** failed literal-name controls and/or accuracy (`replacement_gate2_confirm.json` → `metrics.sam3.count_exact`; `Open_Ideas_By_Tool.md:180-185`). |
| Counting | **Chart colour oracle:** fixed 4 of 38 misses and broke 44 (`Open_Ideas_By_Tool.md:124-127`). |
| Counting | **SAM2 + shape-class Stage 0:** positives **9/10 → 6/10**, mask median **20.2 s**, negatives held (`stage0_flat_geom_controls.json` → `positives_exact`, `positives_shipped`, `mask_seconds_median`). |
| Counting | **P7a nested reorder / group-IoU:** moved **0** counts; both variants failed (`p7a_nested_replay.json` → `variants`). |
| Counting | **C-Crowd 2-of-3 display:** round-36 coverage **80.556%**, level with shipped, verdict drop (`step3_ccrowd_gate.json` → `sets.round36`, `verdict`). |
| Counting | **Unconditional crop-check-all on agreeing counts:** round-40 screen passed, but generalist round-33 sent **3** present objects to zero (`q1b_crop_all_r33_screen.json` → `absent_zeroed`, `present.sent_to_0`, `safe_on_generalist_photos=false`). |
| Counting confidence | Calibrator failed: test AUROC **0.762**, verdict **FAIL** (`x1_count_calibrator.json` → `test_auroc`, `verdict`). No count-probability field is reopened here. |
| OCR | VLM on empty pages; `region=` cropping; grey-zone rescue below 0.75; crop re-readers (`TrOCR`, PARSeq, EasyOCR, WinOCR); medium models; Laplacian blur flag; `unread_regions`/`degraded_text` (**6.4%** of missed phrases located, `ocr_unread_degraded.json` → `unread_regions`); ink/OCR-box grouping. |
| OCR preprocessing | CLAHE, Richardson-Lucy, Wiener, 1.5× upscale, loose DBNet, line classifier re-enable. Restormer gained **0.8** at **14.47 s** added per page and failed Stage 1 (`wave2_ocr3_screen.json` → `deciding`, `seconds_added`, `stage1_passes`). |
| OCR models | Windows OCR **20.8%** on photo answers and non-empty on text-free controls (`wave_b_winocr_screen.json` → `r22_metrics.A`, `textfree`); docTR/TrOCR did not advance; Surya hallucinated and had licence/base problems; PP-OCR medium net gain collapsed to **+1** with 18.3% exact repeats (`wave1_ocr1b_screen.json` → `arms.B1`). |
| Tables | TableFormer v1, Granite-Docling, TableReadLab port, Track T grid, unconditional span splitting. Real table structure remains open. |
| Charts | DePlot eventually failed round 46 despite an early Stage 0 advance; chart colour/geometry counters are closed. |
| Detection | **Gate V** CLIP rejection of boxes cost too much recall. **Q1(a)** cross-detector contested reorder was too weak and added a detector. **P5** automatic instance-pick/proximity screen failed: distractor **51→53**, false touch **23→27**, verdict false (`p5_instance_pick_screen.json` → `arms.S`, `arms.C`). |
| VQA/caption | Unconditional LFM3 swaps, wider text regex, `lfm_read=True` in VQA, prompt/tile/token sweeps, `cut_loop`, Gemma 3/4, SmolVLM2, PaliGemma, LFM3 caption/VQA swaps. |
| Spatial | SAM3 masks (54/106 vs 88/106), **5 px contact tolerance** (net −2), automatic near-top instance selection. |
| Defect | MediaPipe whole-body/hand pose stopped: probe+pose **0.646 vs 0.662** for probe alone; DINOv2-base lost on the unseen set; more of the same labels worsened the probe. |

### 3.3 Research candidates rejected or held back

- **LightOnOCR-3-1B:** Apache-2.0 and European, but its config names `Qwen3ForCausalLM`/`qwen3`; the 0.8B/4B cards name Qwen3.5. Fails the user’s base-model boundary.
- **RF-DETR:** Apache-2.0, Roboflow/DINOv2, CPU-friendly. The official model card states standard **COCO 80-class** training. It is not open-vocabulary without a fine-tune, which is deferred.
- **OWLv2:** Apache-2.0, Google, but already tested and rejected for the counting role.
- **Gemma 4 E2B/E4B:** current cards are Apache-2.0, but the repo already measured E4B ONNX at **−5.5 points** versus LFM2.5 and E2B at **−15.25** (`gemma4_onnx_vqa_screen.json` → `e4b_screen`). Do not re-screen.
- **PaliGemma 2:** parked after the bake-offs. No official `google/paligemma-3*` entry was verified through the Hugging Face API search.
- **LFM2.5-VL-1.6B / 450M:** smaller variants, not an accuracy upgrade; 1.6B was already found too terse for `deep`.
- **Nemotron 3.5 Parse:** 0.631B and OpenMDW-1.1, but its C-RADIOv4 encoder carries NVIDIA’s separate Open Model License, including indemnity and update obligations. It needs an explicit licence decision before benchmarking; not silently treated as MIT/Apache.
- **FastVLM:** Apple AMLR licence and Qwen2-family tags; fails both licence and base requirements.
- **Molmo2-O:** Apache/OLMo and useful pointing, but 7B exceeds the size cap; 4B variants use Qwen3.
- **OmDet-Turbo:** already ruled Chinese-developed in the verified replacement research.
- **VLX-Seek:** 10B and nonstandard licence; exceeds the cap.
- **SmolDocling:** permissive, but the same small-document-VLM family/architecture class that produced the Granite-Docling CPU failure; not an independent high-value retry without new evidence.

---

## 4. Ranked Proposals

## Proposal 1 — SAM2 Multi-Mask Consensus for Count Anti-Fragmentation

### Failure mode and exact call sites

LFM3’s box list is filtered with boxes alone (`lfm3_boxes.py:90-93`) and then used as the count (`analysis.py:932-956`). `Sam2.segment` already computes multiple candidate masks per box but keeps only `argmax` (`sam2.py:55-61`). The lost candidates can represent alternative whole-object parses, which is exactly the signal needed when spots, petals, or repeated parts become separate boxes.

Consumers and hooks:

- `analysis.lfm3_box_count` `analysis.py:913-957`, called at `analysis.py:1107` and `analysis.py:1119`.
- Count agreement/crop check consume the resulting boxes at `analysis.py:1112-1113`.
- `count_report` `analysis.py:1125-1154`; `count_objects` calls it at `tools/detection.py:599-608`; batch count calls it at `analysis.py:2086-2100`.
- `verify_presence` also invokes `finish_count(..., box_count=True)` at `analysis.py:2227-2239`, called from `tools/vqa.py:311`; it must either receive the same gated behaviour or an explicit off switch.
- `count_image` calls `finish_count` without C1 at `analysis.py:1171`; it remains unchanged.

### Verified baseline

- Flat 6+ **44.4%** (`20/45`); photo 6+ **47.6%** (`20/42`).
- Literal-name `neg_spotted_ball` **19**, while fixture-name is **1** (`plan_c1_controls_prod.json`).
- Current filters are box-only; P7a’s alternative ordering moved **0** counts (`p7a_nested_replay.json`).

### Technique

Add a `Sam2.segment_candidates` method returning all candidate masks and IoU scores from the existing forward pass. For each LFM3 box, examine its alternatives. Merge boxes only when at least two boxes share a high-IoU **parent candidate** that also covers each box’s selected mask. Use union-find to form groups and replace only those groups with the parent mask’s box.

This is not the failed automatic mask generator or shape-class counter:

- It uses the already-shipped LFM3 boxes as prompts.
- It uses SAM2’s alternative *whole-object* masks to remove duplicates.
- It does not inspect colour, interior contrast, or zoom.
- Distinct circles should not share one parent; a spotted ball’s fragments may share a whole-ball parent.

### Falsifying experiment

1. **Controls first, both prompt modes.** Implement only in a VisionBench script. Run the 18 C0 fixtures. Drop immediately if any negative regresses, or if literal `neg_spotted_ball` does not fall from 19 to **1**, or fixture positives fall below **8/10** / literal below **9/10**.
2. **Seen-set ceiling check:** replay the cached round-35 LFM3 boxes and run one batched SAM2 call per triggered image. Drop if flat 6+ does not improve by **≥4 points**, if more than 2 of all 300 exact counts break, if flat absent falls below **88.0%**, or if median added time exceeds **2 s/triggered image**.
3. Only after both pass, run a fresh flat+photo count round with the rule frozen.

### Licence and constraints

SAM2 is Meta, Apache-2.0, already shipped, CPU-compatible. One batched model call; no new model, no LFM prompt/token changes, no Grounding DINO/PP-OCR tuning, no fine-tune. Memory and latency must be measured before integration.

### Proof of concept

```python
import numpy as np

def mask_box(m):
    y, x = np.nonzero(m)
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]

def iou(a, b):
    inter = np.logical_and(a, b).sum()
    return inter / max(1, np.logical_or(a, b).sum())

def consensus_groups(boxes, candidates, pred_iou, threshold=0.90):
    """candidates[i] is [3,H,W]; return groups sharing a whole-object mask."""
    selected = [candidates[i][pred_iou[i].argmax()] for i in range(len(boxes))]
    parent = list(range(len(boxes)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(boxes)):
        for j in range(i):
            match = any(
                iou(mi, mj) >= threshold
                and iou(mi, selected[i]) >= threshold
                and iou(mj, selected[j]) >= threshold
                for mi in candidates[i] for mj in candidates[j]
            )
            if match:
                parent[root(i)] = root(j)

    groups = {}
    for i in range(len(boxes)):
        groups.setdefault(root(i), []).append(i)
    merged = [g for g in groups.values() if len(g) > 1]
    return {"groups": merged, "selected_masks": selected,
            "parent_iou": threshold, "merged_boxes": len(merged)}
```

---

## Proposal 2 — Horizontal-Flip Self-Consistency for `detect_objects`

### Failure mode and exact call sites

SAM3’s raw outputs are post-processed once (`sam3.py:73-127`). A false box can be stable under score thresholding but not under an exact geometric transformation. Horizontal reflection is a safe equivariance test: a real object should map to itself, while unstable false positives should not.

Consumers and hooks:

- `Sam3Detector._raw` `sam3.py:73-86`; `detect_objects` `sam3.py:110-127`.
- `execute_detection` `detection_policy.py:29-103`; photo call `_photo_detect` `detection_policy.py:149-180`; flat call `_flat_locate` `detection_policy.py:129-146`.
- Tool wrapper `_detect_one` `tools/detection.py:80-110`.
- Batch detect `analysis.py:2057-2069`; default remains off.
- `verify_objects` calls `locator.detect_objects` at `analysis.py:2014`; `verify_presence` calls `execute_detection` at `analysis.py:2196`. Both remain on default-off parity unless separately gated.

### Verified baseline

- C4 false presence **21.0%** (`48/229`), recall **84.3%** (`194/230`) (`absent_c4.json`).
- Run #6: absent boxed **9.5%**, first box **67.6%**.
- SAM3 held-out detect recall **76.4%**, median **7.33 s**.

### Technique

Add an opt-in `tta_consistency=true` to `detect_objects`. Run SAM3 on the original and horizontally flipped image in one batch, map flipped boxes back with `x1' = W - x2`, `x2' = W - x1`, and compute per-box maximum IoU against original-image boxes. Return `flip_iou` and a `stable` flag; do not remove boxes by default. A later gate can test stable-first ordering or an opt-in stable subset.

### Falsifying experiment

- Quick screen: 50 absent + 50 present C4 items. Drop if flip stability has AUROC **<0.65** for separating false-present from present detections, or if median added time exceeds **3 s/image**.
- Full seen gate: all 459 C4 objects with threshold frozen. Drop unless false presence falls from **21.0% to ≤15.0%** while recall stays **≥83.0%**, or unless first-box-right improves **≥2 points** at unchanged recall.
- Confirm on a fresh detection round. No default output change without that confirmation.

### Licence and constraints

Same Meta SAM3 model and license, no new weights, no fine-tune, no threshold changes. Cost is one additional image encode; batch both views and measure memory/time before shipping.

### Proof of concept

```python
from PIL import Image
from fusion_vision_mcp.geometry import box_iou

def flip_boxes(boxes, width):
    return [[width - x2, y1, width - x1, y2] for x1, y1, x2, y2 in boxes]

def flip_consistency(detector, image, name):
    original = detector.detect_objects([image], name)[0]
    mirrored = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    flipped = detector.detect_objects([mirrored], name)[0]
    mapped = flip_boxes(flipped["bboxes"], image.width)

    checks = []
    for box, score in zip(original["bboxes"], original["scores"]):
        best = max((box_iou(box, other) for other in mapped), default=0.0)
        checks.append({"box": box, "score": score, "flip_iou": best,
                       "stable": best >= 0.5})
    return {**original, "flip_consistency": checks,
            "tta": {"transform": "horizontal_flip", "iou": 0.5}}
```

---

## Proposal 3 — Modality-Dropout Consistency for VQA Text Grounding

### Failure mode and exact call sites

`vqa_answers` sends image + OCR text on text questions (`analysis.py:1780-1785`). If the model answers from the wrong span, more OCR or a larger prompt does not help. A counterfactual answer using the **same prompt but a blank image** measures whether the answer is supported by the supplied text rather than by pixels.

Call sites:

- `vqa_answers` `analysis.py:1754-1814`; prompt construction `lfm_vqa_prompt` `analysis.py:1727-1735`.
- Typed agreement `_answers_agree` `analysis.py:297-322`; existing consistency `_vqa_consistency` `analysis.py:325-342`.
- Query confidence path `tools/vqa.py:228-241`; control-question path `tools/vqa.py:344-350`.
- Calibrator features `vqa_confidence.py:40-55`; confidence output `:67-82`; LFM probability path `lfm_onnx.py:242-251`.
- Batch query `analysis.py:2077` does not request confidence signals and stays unchanged unless separately gated.

### Verified baseline

- Run #6 text accuracy **70.7%** (`241/341`); **50/100** text misses already contain the answer in OCR.
- Current consistency catches **30.8%** of wrong answers and is quiet on **96.7%** of right ones.
- Strict confidence: **21.2%** coverage at **95.4%** accuracy; text subset **82.5%** accurate, **73** confident at **94.5%**.

### Technique

Add an opt-in `modality_check=true`. Reuse the exact OCR-context prompt but pass a blank 32×32 image. Record `ocr_only_answer` and agreement with the original answer. The first stage is an honesty flag only. Only if the signal is complementary to existing consistency and token confidence should a later logistic calibrator add it as a feature and be refit.

This is not the closed spell-snap, regex extractor, or prompt rewrite: it changes neither the answer nor the prompt.

### Falsifying experiment

- Signal screen: the **50** text misses whose answers are in OCR, plus 50 matched right answers from run #6. Compute blank-image answers and agreement.
- Drop if disagreement catches **<20%** of wrong answers that current consistency misses, if error ratio is **<3×**, or if median added latency exceeds **3 s/question**.
- If it survives, fit on rounds 31+32 and evaluate out-of-fold. Require confident coverage at **≥95% accuracy** to improve from **23.4% OOF** without lowering text-confident accuracy below **94.5%**.
- Round 34 may be used only as a seen-signal diagnostic; final confirmation needs a fresh VQA round.

### Licence and constraints

Uses the shipped LFM2.5 ONNX model and its existing licence; no new model, no prompt/routing edit, no image handoff. A fixed blank image also avoids sending the original pixels to any external service. Any calibrator change requires the fresh round stated above.

### Proof of concept

```python
from PIL import Image
from fusion_vision_mcp.analysis import (
    _answers_agree, _english_ocr, lfm_vqa_prompt,
)

def modality_check(app, image, page, question, answer):
    if not getattr(app, "answerer", None):
        return {"skipped": "no LFM answerer"}
    prompt = lfm_vqa_prompt(
        question, page["text"], english_engine=_english_ocr(app)
    )
    blank = Image.new("RGB", (32, 32), "white")
    ocr_only = app.answerer.answer([blank], [prompt])[0]
    agrees = _answers_agree(question, answer, ocr_only)
    return {
        "answer": answer,
        "ocr_only_answer": ocr_only,
        "consistent": agrees,
        "modality": "ocr_context_vs_image_plus_ocr",
    }
```

---

## Proposal 4 — Kosmos-2.5 as a Non-Chinese Table/Document Reader

### Failure mode and exact call sites

Real-table structure remains open, and the current cell-reading path is PP-OCRv6:

- `ocr(tables=...)` calls `read_tables` at `tools/text.py:156-159`.
- `read_tables` `tables.py:314-342`; aggressive structure `tables.py:300-307`; TATR structure `tables.py:126-146`; cell assignment `cell_text` `tables.py:266-276`; PP-OCR spans `_page_spans` `tables.py:310-312`.
- `p3a_cell_loss_diagnosis.json` shows **134/166** lost cells were misreads, so a better reader has a measurable slice even before attempting structure.
- Caption and VQA deliberately use first-reading-only OCR at `analysis.py:1933-1935` and `analysis.py:1782`; they are out of scope for the table-only stage.

### Verified baseline

- Round-45 H1: real found **63.0%**, shape-right **43.5%**, returned-right **14/29**; rendered returned-right **82/96**.
- Cell diagnosis: 20 shape-right/wrong tables, **134 misreads** and 16 empty cells out of 166 losses.
- Current shipped notes use **15/29** with the classifier off and **91/93** on fresh rendered round 49; the gate must recompute the current head-to-head baseline rather than mixing it with raw H1.

### Technique

Use **Microsoft Kosmos-2.5**, 1.3B, MIT:

1. **Cell-reader gate:** run `<ocr>` mode, convert its bbox/text blocks to the same span schema as `PPOCREngine`, and feed them to `cell_text` on the 20 diagnosed tables. This isolates reading from structure.
2. **Structure gate only if stage 1 passes:** evaluate `<md>` table output on round 45, with a parser that preserves row/column shape and a truthful cell-box story. If exact cell boxes cannot be produced, do not invent them; keep the output in the experiment and do not alter the tool contract.

Kosmos is a single unified reader, not another TATR structure head behind Heron. Its model card also warns of generative hallucination, so text-free and table-free controls are mandatory.

### Falsifying experiment

- Stage 1: on the 20 shape-right/wrong tables, using the current pipeline baseline, require **≥3 additional tables right**, **≥20 of the 166 lost cells recovered**, and **0 cells lost**. Drop if not met or median time **>8 s/table**.
- Stage 2: on all 46 real round-45 tables and 108 table-free pages, require real returned-right **>15/29** without a table appearing on more than **1/108** negatives. Otherwise drop the structure arm.
- CPU gate first: if bf16/fp32 CPU loading or inference cannot fit the current memory/latency envelope, stop before accuracy testing.

### Licence and constraints

- Microsoft (US), MIT, no external base named in the config/card; the paper states 1.3B.
- Official Transformers documentation supports `device_map="cpu"` and dtype-controlled loading; actual Windows CPU speed/peak is **unverified** and part of Stage 0.
- Model weights are about 5.5 GB in fp32 on the Hub; bf16 should reduce memory but must be measured.
- No training or synthetic distillation set is used. No Chinese base, no fine-tune, no GPU requirement.

### Proof of concept

```python
import re
import torch
from transformers import AutoProcessor, Kosmos2_5ForConditionalGeneration

repo = "microsoft/kosmos-2.5"
model = Kosmos2_5ForConditionalGeneration.from_pretrained(
    repo, device_map="cpu", dtype=torch.bfloat16
).eval()
processor = AutoProcessor.from_pretrained(repo)
BBOX = re.compile(r"<bbox><x_(\d+)><y_(\d+)><x_(\d+)><y_(\d+)></bbox>")

def parse_spans(raw, scale_x, scale_y):
    parts = BBOX.split(raw)
    spans = []
    for i in range(1, len(parts), 5):
        x0, y0, x1, y1 = map(int, parts[i:i + 4])
        text = parts[i + 4].strip()
        if text and x1 > x0 and y1 > y0:
            spans.append({"text": text, "box": [
                x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y
            ]})
    return spans

def read_spans(image):
    inputs = processor(text="<ocr>", images=image, return_tensors="pt")
    height, width = inputs.pop("height"), inputs.pop("width")
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=1024)
    raw = processor.batch_decode(ids, skip_special_tokens=True)[0]
    return parse_spans(raw, image.width / float(width), image.height / float(height))
```

---

## Proposal 5 — Split-Conformal Count Intervals, Not Count Probabilities

### Failure mode and exact call sites

`possibly_more` and `crowd_range` are useful but are heuristic and upward/density-specific. A caller still receives a brittle `count` even when models disagree.

Call sites:

- `finish_count` computes current ranges at `analysis.py:1082-1122`.
- `count_report` `analysis.py:1125-1154`, called by `count_objects` at `tools/detection.py:599-608` and batch count at `analysis.py:2086-2100`.
- `count_image` `analysis.py:1157-1172` is a separate cross-check path and remains untouched.

### Verified baseline

- Run #6: count exact **72.6%**, MAE **0.71**, truth in `[count, possibly_more.upper]` **80.0%**.
- Current `count_reliability` gives per-count tables but not an interval with coverage control.

### Technique

Add `count_interval: {lower, upper, level, basis}` using **split-conformal residual quantiles**:

- Separate calibration by photo/flat and zero/nonzero.
- Calibration residual is `truth - reported_count`.
- Use outward integer quantiles at 5% and 95%.
- Keep the point `count` unchanged.
- Keep `possibly_more` and `crowd_range` unchanged.
- Do not emit a probability, confidence status, or “chance this count is right.”

This is a set-valued output, not the closed logistic count-confidence field.

### Preliminary audit-only feasibility screen

These are new DuckDB calculations over existing raw rows, **not** a VisionBench gate:

- Round-33 231 rows, two-fold global residual intervals: **90.5% coverage**, mean width **3.89**.
- Round-33 count-bucket intervals: **91.3%**, mean width **3.84**, median **2.25**.
- Round-35 LFM3-called 202 rows, global: **89.1%**, mean width **4.30**; count-bucket intervals under-covered at **85.6%**, mean width **6.03**.

Conclusion: naive per-count buckets overfit small calibration strata. The proposal must use simple backend/zero-specific calibration with a global fallback and be rejected if it cannot meet coverage on both routes.

### Falsifying experiment

Run leave-one-round-out over cached r33, r35, r40, and run #6 rows, recomputing `possibly_more` on the same items for a fair width comparison. Drop unless every held-out fold achieves **88–92% empirical coverage at nominal 90%**, the median interval is no wider than the current range on the same rows, and point exact count is unchanged. Then confirm once on a fresh multi-route count round.

### Licence and constraints

No model, no new dependency if implemented with NumPy quantiles, no fine-tune, milliseconds per result, fully local. No count probability or correctness claim.

### Proof of concept

```python
import numpy as np

def split_conformal_interval(residuals, count, *, alpha=0.10, min_n=30):
    residuals = np.asarray(residuals, dtype=float)
    if residuals.size < min_n:
        raise ValueError("calibration set too small")
    lo = np.quantile(residuals, alpha / 2, method="lower")
    hi = np.quantile(residuals, 1 - alpha / 2, method="higher")
    return {
        "lower": max(0, int(np.floor(count + lo))),
        "upper": max(0, int(np.ceil(count + hi))),
        "level": 1.0 - alpha,
        "basis": "split_conformal_residual_v1",
        "calibration_n": int(residuals.size),
    }
```

---

## Proposal 6 — Caller-Grounded Boxes for `spatial_relations`

### Failure mode and exact call sites

`locate_related` picks one best-scoring box per name (`analysis.py:435-466`), which fails when same-class distractors exist. Automatic alternatives have already failed:

- proximity/near-top selection moved distractor agreement only **51→53/67** and increased false touch **23→27/53** (`p5_instance_pick_screen.json`).

Call sites:

- Tool `spatial_relations` `tools/detection.py:797-913`, especially `locate_related` at `:872`, segmentation at `:891`, relations at `:898-903`.
- Cross-check `_spatial_measurement` `analysis.py:469-485`; `_vqa_cross_check` `analysis.py:351-390`.
- Existing box/point prompt precedent: `segment_prompted` `analysis.py:2412-2454` and `Sam2.segment_prompt` `sam2.py:64+`.

### Verified baseline

- Overall held contacts **88/106 = 83.0%**.
- Distractor **51/67 = 76.1%**, single **37/39 = 94.9%**.
- Separate false touch **23/53 = 43.4%**.
- `H_labelled_instances` **86/106**, confirming the wrong-instance component.

### Technique

Add an optional, index-aligned `boxes` argument to `spatial_relations`. If provided:

- each box is validated and clipped;
- `locate_related` is skipped for those entries;
- result objects carry `box_source: "caller"`;
- missing entries can still use automatic locating;
- no image or crop is returned.

This supplies the missing “which instance?” signal rather than guessing via score or proximity. The caller can use boxes already returned by `detect_objects` without receiving any image data from this server.

### Falsifying experiment

1. **Oracle upper bound:** use normalized ground-truth boxes in `VisionBench\benchmarks\held_relations_r12\manifest.json` and the round-12b manifest, convert to pixels, and run the unchanged SAM2 + `geometry.relation` path.
2. Drop the feature if oracle contact agreement is **<95%**, or if false touch on separate pairs remains **>5%**. That would prove geometry/segmentation, not instance selection, is the bottleneck.
3. If the oracle passes, test whether callers can select the right boxes from `detect_objects` output on the tune split, then run one fresh relation round. Do not claim an automatic accuracy gain for callers who omit the boxes.

### Licence and constraints

Same SAM2, Apache-2.0, no new model, no fine-tune, one segmentation call per supplied box. No image/crop hand-off. This is an opt-in API extension, not a change to the automatic scorer.

### Proof of concept

```python
def caller_boxes(objects, boxes, width, height):
    if boxes is None:
        return None
    if len(boxes) != len(objects):
        raise ValueError("boxes must align with objects")

    located = []
    for i, (name, box) in enumerate(zip(objects, boxes)):
        x1, y1, x2, y2 = map(int, box)
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"box outside image: {box}")
        located.append({
            "id": f"{name}#{i}", "label": name, "box": [x1, y1, x2, y2],
            "box_norm": [round(x1 / width * 1000, 1), round(y1 / height * 1000, 1),
                        round(x2 / width * 1000, 1), round(y2 / height * 1000, 1)],
            "score": None, "box_source": "caller",
        })
    return located

# In spatial_relations:
# supplied = caller_boxes(objects, boxes, image.width, image.height)
# located = locate_related(app, image, objects)["located"] if supplied is None else supplied
```

---

## Proposal 7 — Crop-Jitter Stability for the AI-Defect Probe

### Failure mode and exact call sites

`_check_defect_probe` scores one fixed padded crop per detected hand/face (`inspection.py:391-411`). A borderline false positive can come from crop alignment rather than a real defect.

Call sites:

- Crop construction `inspection.py:391-398`; embeddings `:409`; scoring `:410-417`; threshold and anomaly creation `:418-455`.
- DINOv2 feature path `_probe_features` `inspection.py:362-375`.
- `defect_probe.padded_box` `defect_probe.py:51-58`; `defect_probe.score` `defect_probe.py:61-64`.
- `analyze_inspection` `inspection.py:459-483`; structured-analysis consumer `tools/vqa.py:250-305`; status `defect_status` `analysis.py:2479-2482`.

### Verified baseline

- Probe-only round 10: sensitivity **44.8%**, specificity **84.1%**, AUC **0.686**.
- End-to-end pooled 47/47: all checks **68.1% / 76.6%**; probe-only **57.4% / 80.9%**.

### Technique

For each detected part, evaluate five deterministic crop windows: the existing padded crop and four ±10% width/height shifts. Compute the **median** probe probability across crops and use it in place of the single score, leaving the existing threshold unchanged. Record min/max/median for evidence.

A genuine malformed hand should persist under small crop shifts; an alignment-driven false positive should be unstable. No retraining, no new landmark model, no change to Grounding DINO detections.

### Falsifying experiment

- Run on the pooled 47 defective/47 clean end-to-end images using cached detections.
- Drop unless probe-only specificity rises from **80.9% to ≥85.9%** while sensitivity falls by **≤2 points**, and median added time is **≤1.5 s/image**.
- Evaluate all checks afterward to ensure the change does not merely trade one anomaly source for another.
- Confirm on a fresh user-graded defect set; round 10 is a screen only.

### Licence and constraints

Current Meta DINOv2, Apache-2.0, already shipped. Five crops are batched into one DINOv2 call; no new model, no fine-tune, no external data, no change to the probe weights. Latency is the main risk.

### Proof of concept

```python
from statistics import median
import fusion_vision_mcp.defect_probe as defect_probe

def jitter_crops(image, box, pad, fraction=0.10):
    x1, y1, x2, y2 = defect_probe.padded_box(
        box, image.width, image.height, pad
    )
    dx, dy = (x2 - x1) * fraction, (y2 - y1) * fraction
    for ox, oy in ((0, 0), (-dx, -dy), (-dx, dy), (dx, -dy), (dx, dy)):
        yield image.crop((
            max(0, int(x1 + ox)), max(0, int(y1 + oy)),
            min(image.width, int(x2 + ox)), min(image.height, int(y2 + oy)),
        ))

def stable_probability(app, probe, image, box):
    crops = list(jitter_crops(image, box, probe["crop_pad_px"]))
    embeddings = app.defect_embedder.crop_features(crops)
    probs = [defect_probe.score(e, probe) for e in embeddings]
    return {"probability": float(median(probs)), "min": min(probs),
            "max": max(probs), "n": len(probs)}
```

---

## 5. Tune / Confirm Evaluation Plan

### 5.1 Common protocol

For every proposal:

1. **Write a VisionBench script first**, including the metric, controls, stop rules, dataset IDs, and commit hash. No ad-hoc benchmark harness in FusionVisionMCP.
2. **Parity first:** reproduce the current output from cached replies before testing a variant.
3. **Controls before accuracy:** the 18 C0 count controls, text-free OCR fixtures, table-free pages, spatial separate negatives, and defect clean images are gates, not afterthoughts.
4. **Tune on seen data only.** Never tune on a failed confirm set.
5. **Confirm once** on the named confirm split if it is genuinely untouched for that tool. Otherwise use a new fresh round. Round 49 tables, round 40 look-alikes, round 34 VQA, and round 10 defects are all seen for their respective uses.
6. Report paired bootstrap 95% CIs for accuracy/recall changes, plus median and p90 latency, peak memory, resident memory, errors, parse failures, and fallback/refusal counts.
7. Any changed measured figure updates the tool opening, `manifest.json`, README tiers, and `CLAUDE.md` per the repository contract.
8. Run the relevant unit/replay tests only after implementation, while no benchmark holds a model, plus the torch-free import check.

### 5.2 Proposal-specific splits

| Proposal | Tune/screen | Confirm |
|---|---|---|
| 1. SAM2 mask consensus | C0 controls; cached r35 LFM3 boxes for ceiling and latency; r33 as secondary seen check | Fresh flat+photo count round, both prompt modes |
| 2. Flip consistency | 100-item C4 signal screen; full C4 gate after threshold freeze | Fresh detection/presence round |
| 3. Modality dropout | Run #6 miss slice; fit on rounds 31+32; r34 only as seen diagnostic | Fresh VQA round with confidence recalibration |
| 4. Kosmos reader | 20 diagnosed tables; then round-45 real/negative pages if earned | Fresh tables round with real/partly-ruled/table-free pages |
| 5. Conformal intervals | Leave-one-round-out over r33, r35, r40, run #6 | Fresh multi-route count round |
| 6. Caller boxes | Oracle boxes from r12/r12b manifests; caller-selection tune test | Fresh same-class distractor relation round |
| 7. Crop jitter | Pooled 47/47 E2E defect set as screen | Fresh user-graded defect set |

### 5.3 Required output-equivalence guards

- If a proposal is marked “opt-in,” all default outputs must remain byte-identical.
- `count_image` must not inherit C1/C3/P2 or new interval fields accidentally.
- `verify_presence` must not silently inherit new C1 box behaviour without the Q2-F replay and its own gate.
- Non-English OCR paths must retain their current no-tables/no-second-reading behaviour (`tables.py:328-329`).
- Every new box/interval field must pass `finite_json` through the existing tool wrapper (`tools/__init__.py:19-40`; `jsonsafe.py:14-27`).

---

## 6. Execution Roadmap

### Quick wins — under one hour each

1. **Proposal 5 conformal replay:** zero model calls; determine whether simple route/zero-specific intervals meet coverage without excess width.
2. **Proposal 1 controls-only screen:** the spotted ball is the first gate; stop immediately on a broken control.
3. **Proposal 6 oracle box replay:** run SAM2 + geometry with manifest truth boxes. If geometry is not the bottleneck, the API is not worth building.
4. **Proposal 7 jitter screen:** one batched DINOv2 call per crop; stop quickly if specificity does not move.

### High-leverage quality refactors — half-day each

1. **Proposal 2 flip consistency:** implement the opt-in flag, run C4 signal/full gates, verify batch/default parity.
2. **Proposal 4 Kosmos Stage 0:** model load, CPU timing/memory, span parser, cell-reader gate before any structure work.
3. **Proposal 1 full integration:** add `segment_candidates`, replay all C1 consumers, add memory accounting only after the controls and ceiling pass.
4. **Proposal 3 signal extraction:** add `modality_check` output field and evaluate complementarity before touching the calibrator.

### Experimental research — multi-day

1. **Proposal 3 recalibration and fresh VQA confirmation.**
2. **Proposal 5 cross-round calibration and fresh count confirmation.**
3. **Proposal 4 structure mode**, only if the cell reader passes.
4. **Proposal 7 fresh defect round**, only if the jitter screen passes.
5. Any promotion of opt-in verification to default behaviour requires its own fresh gate.

---

## 7. Final Constraint and Verification Statement

- No source file was modified; `git diff --name-only` is empty. The untracked images and Playwright artifacts were pre-existing and were not touched.
- No unit tests or model benchmarks were run because no code changed. Existing results were queried read-only through DuckDB; code call sites were verified with Serena.
- Every proposal above has an explicit failure condition. None is claimed as an improvement until its gate passes.
- The most uncertain items are **Kosmos CPU performance** and **SAM2 parent-mask quality**. Both are deliberately placed behind cheap kill gates rather than assumed to work.
- Recommended first actions: **Proposal 1 controls-only** and **Proposal 5 zero-model replay**. They can eliminate two attractive but invalid directions in under an hour.
