# Open ideas, by tool

The one list of ideas that are still worth doing, gathered 2026-11-02 from every plan that is now in
[`archive/`](archive/). Each line names where its detail lives. An idea that gets picked up becomes its own plan
at the top of `Future_Ideas/`; when that plan is done it moves to `archive/` and its line here goes.

Live improvement plans in `Future_Ideas/`:

- **Master orchestration (the 4 `🔻` rows):** [Frontier_Gaps_Orchestration_Plan.md](archive/Frontier_Gaps_Orchestration_Plan.md)
  - `query_image`: [Query_Image_Improvement_Plan_3.md](archive/Query_Image_Improvement_Plan_3.md) (supersedes [Query_Image_Improvement_Plan_2.md](archive/Query_Image_Improvement_Plan_2.md) post-`ROUND34`)
  - `ocr` (TextVQA photos): [OCR_TextVQA_Improvement_Plan_2.md](OCR_TextVQA_Improvement_Plan_2.md)
  - `ocr` (real blur): [OCR_Blur_Improvement_Plan_2.md](OCR_Blur_Improvement_Plan_2.md)
  - `count_objects`: [Counting_Improvement_Plan_3.md](Counting_Improvement_Plan_3.md) (supersedes [Counting_Improvement_Plan_2.md](archive/Counting_Improvement_Plan_2.md) post-C1)
- `caption` (`≈ near par`): [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md)

Standing rules that shape every line below: no Chinese-developed models in new work, and no heavy tuning on
Grounding DINO or PP-OCRv6 while they wait for replacement ([frontier_capability_gaps.md](frontier_capability_gaps.md),
"Replacing Chinese-developed models"); fine-tunes and LoRAs wait until the suite meets the agreed "good" bar (same
file, "What good means").

## `caption`

- **Live v2 plan ([Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md)):** `LFM3-VL-2B` ONNX for default and `deep` (A1, A5), CLIP-routed prompts (A2), opt-in SAM 3 `verify_objects` (A3), `deep` second-pass additions (A4), and **`Image type:` on `deep`** (A5; the open reminder from [docs/history.md](../docs/history.md)).
- **Escalate some images to `deep`** (old step 2A). Worth about +2 points when the default was Florence-2 and `deep`
  Moondream2; both slots are LFM2.5-VL now (and moving to LFM3 under A1/A5), so the premise would have to be re-derived from cached captions before anything runs. Source: [archive/Caption_Improvement_Plan.md](archive/Caption_Improvement_Plan.md) 0.3 and 0.12.

## `ocr`

- **Live v2 plans ([OCR_TextVQA_Improvement_Plan_2.md](OCR_TextVQA_Improvement_Plan_2.md), [OCR_Blur_Improvement_Plan_2.md](OCR_Blur_Improvement_Plan_2.md), orchestrated by [Frontier_Gaps_Orchestration_Plan.md](archive/Frontier_Gaps_Orchestration_Plan.md)):** `_lfm_extra` dedup/min-chars audit (`OT0`/`OB0`), native-res `LFM3-VL-2B-ONNX` `lfm_read` + contextual thinking (`OT1`/`OB1`), two-signal `PP-OCR == ""` gate (`OT2`/`OB2`), unseen `round 22` confirm (`154`) + Frontier `M` transcription (`OT-Gate`), and conditional `Restormer` MIT ONNX crop deblurring (`OB3`, behind Wave 1).
- **`LFM3-VL-2B` non-inferiority gate for `ocr(lfm_read=true)`** before retiring `LFM2.5-VL-3B-ONNX` (if Stage 0 and Plans A–C pass; measured via VisionBench `ocr_blur_lfm_confirm.py`). Tracked in [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md).
- **A stray filter for PP-OCRv6's medium models.** They read more (+8 net on round 22 tune) but emit stray single
  characters and CJK glyphs on text-free images, and the strays score like real text, so a confidence floor can't
  remove them. Needs a new idea for telling strays from text. Round 22's 154 confirm questions are still unseen and
  held in reserve. Source: [archive/OCR-TextVQA_Improvement_Plan.md](archive/OCR-TextVQA_Improvement_Plan.md) 0.18.
- **Replace PP-OCRv6** (no-Chinese rule). docTR, the preferred candidate, trailed by 13 points in sprint R gate 1;
  Windows' built-in OCR (`Windows.Media.Ocr`, local) is untried and would need its own gate 0. A docTR fine-tune on
  scene text waits for the "good" bar. Sources: [archive/detector_ocr_replacement_plan.md](archive/detector_ocr_replacement_plan.md),
  [archive/sam3_expansion_plan.md](archive/sam3_expansion_plan.md) "Not in scope".
- **Block ids on `ocr(detail=true)` spans** (which zone or column each span was read in). Failed the owner's look
  2026-12-05: 6 b of 24 cards with text in 2+ blocks (limit 3) and 8 b of 19 with one text block or none (limit 1),
  verdicts mostly low-confidence. `layout.reading_blocks` splits on any ink, so on photos and flat graphics its zones
  follow pictures rather than text, and it misses columns the owner saw. A retry needs zoning built from the OCR
  boxes themselves (text-only geometry), not the ink-based column splitter, and a fresh look. Source:
  [archive/Structured_Output_Plan.md](archive/Structured_Output_Plan.md) step 4; VisionBench `ocr_blocks_review.py`.
- **Learned deblur.** Allowed if a non-Chinese, CPU-friendly model can be shortlisted (NAFNet is excluded); none
  was. Heavy blur is still +0 on every preprocessing arm. Source: [archive/ocr_blur_improvement_plan.md](archive/ocr_blur_improvement_plan.md) 0.3, B2 arm 7.

## `count_objects`

- **Live v3 plan ([Counting_Improvement_Plan_3.md](Counting_Improvement_Plan_3.md), post-C1):** Frontier `M` baselines on `count_round33` and `flat_round35` (`C-M`), `neg_spotted_ball` part-fragmentation guard (`C-Part`), disagreement-gated per-box look-alike crop check (`C3`), and 3-way `crowd_range` calibration (`C-Crowd`). **Falcon Perception** (`C5`, crowds) remains parked/blocked on Windows CPU (`triton` + CUDA `flex_attention`).
- **`crowd_range`'s 0.3 SAM 3 floor** was picked by looking; any change needs a fresh crowd set. Source: [docs/history.md](../docs/history.md),
  "`crowd_range` brackets crowds with SAM 3".
- **Adaptive threshold prevalence** (opt-in `adaptive_threshold`, default off). It provably drops a real but weaker
  second instance for some score pairs; how often real photos produce that pair was never measured. Low priority
  while it stays opt-in. Source: [archive/ADAPTIVE_THRESHOLD_RISK_ANALYSIS.md](archive/ADAPTIVE_THRESHOLD_RISK_ANALYSIS.md).

## `spatial_relations`

- **A 5 px contact tolerance for SAM 3 masks**, which stop a few pixels short of a hand. Gate T's guard was
  written wrongly and waits on a fresh held-object set (round 12b). Source:
  [archive/sam3_expansion_plan.md](archive/sam3_expansion_plan.md).

## `query_image`

- **Live v3 plan ([Query_Image_Improvement_Plan_3.md](archive/Query_Image_Improvement_Plan_3.md), post-`ROUND34`):** C1 `LFM3` box count routing + qualifier preservation (`Q0`/`Q1`), presence by grounding (`Q2`), photo empty-OCR fallback fix (`Q3`), `SAM 3` top-box crop zoom (`Q4a`), and conditional `Ministral-3-3B` / `MolmoE-1B` Stage 0 behind Wave 1 (`Q4b`).
- Prior plan done 2026-11-05 ([archive/Query_Image_Improvement_Plan.md](archive/Query_Image_Improvement_Plan.md)). Routing multiple-choice questions to `classify_image` was closed 2026-11-05 without a gate: only 62 of the 3,789 seen questions offer a choice (mostly "left or right"), the shipped tool already gets 55 of them right, and most of the 7 misses have "yes" as their label, which a pick among the options cannot give. At most 2-3 were winnable.

## `measure_framing`

- **Retiring Moondream2** (`MAIN_SUBJECT_QUESTION`, `BUSY_BACKGROUND_QUESTION`, low-score prose) failed with `LFM2.5-VL` (gate K3, [archive/Critique_Composition_Improvement_Plan.md](archive/Critique_Composition_Improvement_Plan.md)) and remains an open follow-up if `LFM3-VL-2B` succeeds.

## `query_image(structured_analysis)` and the defect probe

- **DINOv2-base instead of large** (a quarter of the size; 0.709 vs 0.686 on round 10, within noise). Waits on a
  fresh reviewed AI-defect set, with the rule fixed before it runs. Source: [frontier_capability_gaps.md](frontier_capability_gaps.md),
  candidate 11.
- **Hand and face crops without Grounding DINO.** Swapping the locator means retraining the probe and re-scoring
  round 10. Source: [archive/sam3_expansion_plan.md](archive/sam3_expansion_plan.md) "Not in scope".
- **Specificity** is the open gap (66.7% of clean images left alone end to end). Fine-tuning DINOv2 itself is
  lower priority: more labels already made the linear probe worse on unseen images. Source: [docs/history.md](../docs/history.md), the defect
  probe sections; [archive/model_variants_and_loras.md](archive/model_variants_and_loras.md) section 5.

## Grounding DINO's remaining callers

`count_objects`, `spatial_relations`, the defect probe's crops and `query_image`'s cross-checks still run on it.
OWLv2 and SAM 3 both fail the literal-name counting controls (they return 0 boxes for "ball" or "rod"), and SAM 3
lost on held objects in `spatial_relations`. No candidate is in hand. Source:
[archive/detector_ocr_replacement_plan.md](archive/detector_ocr_replacement_plan.md) gates 1-2.

## Server and memory

- **M5, a cross-process memory lock**, only if the memory manager proves not enough. Probably moot: since
  2026-10-25 one shared HTTP server serves every client, so one manager sees every call. Source:
  [archive/memory_manager.md](archive/memory_manager.md).

## New capabilities (none built)

From the scoreboard's "Candidate additions" ([frontier_capability_gaps.md](frontier_capability_gaps.md); numbers
are its rows): 1 tables and document layout (RapidOCR's table and layout packages, Chinese-origin, so this needs
another route), 3 image diff (no new model), 4 chart to data table (DePlot), 5 UI element detection (OmniParser's
detector is AGPL), 7 handwriting OCR (needs handwriting test images), 8 multilingual OCR (PP-OCR's multilingual
recognisers are barred; waiting on round 6's language tags), 9 depth (Depth Anything V2 is ByteDance/HKU, so
barred; needs a non-Chinese model).

## Parked

- **Gemini as an optional backend** for `caption` and `query_image`. Built on branch `feat/gemini-optional-backend`
  (`9757a88`), never merged. It was written to replace Moondream2 and Florence-2, which LFM2.5-VL has since
  replaced in both tools, so it needs re-justifying before it is revived. Source:
  [archive/gemini-optional-backend.md](archive/gemini-optional-backend.md).
- **PaliGemma 2 mix 3B**, tested for counting 2026-10-15 and parked by the user (3B too big for the gain).

## Dropped on this review

These appear as open in archived plans but no longer apply:

- **Florence-2 caption LoRA (C4-4).** Florence-2 is no longer the default captioner.
- **Gemma 3 4B for `deep` (C4-3b), Moondream2 tiling (1C-b), Florence-2 beam changes (C4-2a, 1B).** `deep` and the
  default are LFM2.5-VL now.
- **`model_variants_and_loras.md` matrix items 1-4.** All measured or ruled out (its own status table, 2026-10-11).
- **OWLv2 and docTR as drop-in replacements.** Both failed sprint R gate 1; kept above only as the open
  replacement problems they belong to.
- **Gemma 4 E4B `UD-IQ2_M` (`llama.cpp` CPU).** Tested and retired 2026-11-24: passed Stage 0 memory/speed (`2.68/3.1 GB`, `11.05 s`), but failed Plan A1 caption (`-13.2` matched recall, `15/120` loops), Plan C0 controls (`3/8` & `5/8` negatives, `0.17` IoU), and Plan B1 (`7/20` parse errors); see [archive/gemma_4_e4b_iq2_xxs_iq2_xs_cpu_vision_guide.md](archive/gemma_4_e4b_iq2_xxs_iq2_xs_cpu_vision_guide.md).
