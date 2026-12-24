# Open ideas, by tool

The one list of ideas that are still worth doing, gathered 2026-11-02 from every plan that is now in
[`archive/`](archive/). Each line names where its detail lives. An idea that gets picked up becomes its own plan
at the top of `Future_Ideas/`; when that plan is done it moves to `archive/` and its line here goes.

No improvement plan is live (2026-12-07). The last one, [Lagging_Tools_Improvement_Plan.md](archive/Lagging_Tools_Improvement_Plan.md),
and its child plans are archived; its status table says what shipped, failed or closed. The lines below are what is
still open. Since 2026-12-16 [Handoff_And_Specialists_Plan.md](Handoff_And_Specialists_Plan.md) is proposed and picks up
several of them (flat counts and charts, `ocr` blur, caption A4, tables, image diff, masks); caption A4 was closed
there 2026-12-23.

Standing rules that shape every line below: Chinese-developed models are a preference against, not a bar, since
2026-12-20 (the ship gates that followed shipped nothing: [Chinese_Models_Gate_Plan.md](Chinese_Models_Gate_Plan.md)); no heavy tuning on
Grounding DINO or PP-OCRv6 while they wait for replacement ([frontier_capability_gaps.md](frontier_capability_gaps.md),
"Replacing Chinese-developed models"); fine-tunes and LoRAs wait until the suite meets the agreed "good" bar (same
file, "What good means").

## `caption`

No open caption ideas. Closed 2026-12-23 (details in [Handoff_And_Specialists_Plan.md](Handoff_And_Specialists_Plan.md)
section 5, `caption`):

- **A4, a checked second pass on `deep`**: closed by the user without a run. Offline, 9-12% of the key facts `deep`
  misses name a COCO object, so the ceiling is a few points, and `deep` alone already fills A4's 35 s bar.
- **Escalate some images to `deep`**: closed as measured. `deep`'s gain (+2.6 to +4.3 raw, negative at equal length)
  is spread thinly; three runtime-signal rules picked on round 21 did not hold on the confirm 280 (OCR 11-60 words
  +7.5 -> -0.3).

## `ocr`

- **Closed 2026-12-07 (Lagging_Tools; detail in its status table):** LFM3 for `lfm_read` (OT1 -2.1 on photos; OB1
  +4.0 on blur, CI 0.0 to 9.2), the two-signal empty-page gate (OT2 failed its text-free control; OCR-2 confirmed on
  round 41 but not shipped, +3 of 578 for 6.75 s on every empty photo), LFM zoom and sharpened OT0 (OCR-1a).
- **Circle back: real-world tables (photos and scans).** The user asked to return to this (2026-12-18). Rendered
  screens and PDFs are in good shape (`tables=true` right 89.8%, `tables="aggressive"` 85.4%), but on real images
  `tables=true` finds about 1 table in 8 and no partly ruled one, and `tables="aggressive"` finds 63% but only 14 of 29
  returned are right. The missing piece is rows and columns on real tables, not cell text. Two structure readers behind
  Heron failed on 2026-12-18 (VisionBench `tables_structure_screen.py`: TableFormer 41 vs Table Transformer's 40, bar
  +5; `tables_granite_stage0.py`: Granite-Docling 258M unfinished on 8 tables after 62 min on CPU), so another reader of
  the same kind is unlikely to help. A retry needs a different approach (e.g. a grid built from OCR line and word
  geometry inside Heron's box, checked against Table Transformer) and a fresh, larger labelled set of real tables,
  partly ruled ones included (rounds 44-45 had only 6 and 29 returned tables). Detail: `docs/history.md` (tables
  sections) and [Handoff_And_Specialists_Plan.md](Handoff_And_Specialists_Plan.md).
  - **Unicode forms cost cells, not structure (2026-12-23, VisionBench `p3a_cell_loss_diagnosis.py`, `a24d6df`,
    seen round 45).** On the 20 tables `aggressive` got the right shape but scored wrong, splitting spans across columns
    would fix 7 of 166 lost cells (4.2%), so that idea is closed. But 106 of the 166 hold the right text in another
    Unicode form: PP-OCRv6 reads "°C" as U+2103 (97 times on 10 pages; ª, º and ½ make up most of the rest), and the
    tables scorers' [0-9a-z] filter cuts it to the digits. With NFKC on both sides, 12 of the 20 would be right (10
    rendered, 2 real). **(a) Re-scored 2026-12-23** (VisionBench `tables_nfkc_rescore.py`, rules `83ed5c7`, result
    `19e04a0`; parity with both published JSONs; only PP-OCRv6 re-run): under NFKC no arm lost a cell in any condition
    and no verdict changed. On today's classifier-off reading, N0 -> NFKC: `aggressive` (round 45 H1) rendered 83 -> 93
    of 96 right (86.5 -> 96.9%), real 15 -> 16 of 29 (55.2%); `tables=true` (round 45 C0) rendered 59 -> 62 of 62, real
    5 -> 6 of 6; round 44 C rendered 59 of 59 (was 89.8%), real 5 of 6. Seen data: a restatement, not a ship figure; the
    quoted figures in `constants.py` are unchanged until the user decides. Real tables stay a shape problem. (b) Not
    full NFKC (it flattens CO₂, footnote ¹, ½, ™): a targeted map (℃/℉, full-width ASCII, ligatures) **passed**
    VisionBench `ocr_ascii_map_gate.py` (`5036e88`) and **shipped 2026-12-23** in the `ocr` tool. Still open: real
    tables, which are a rows-and-columns problem.
  - **Start from TableReadLab** (`C:\AI\Projects\TableReadLab`, `HANDOFF.md`, commit `d421399`, built 2026-12-18 by
    another agent; its figures are its own and not yet re-checked here). A hybrid around `tables="aggressive"` with
    the same models and no new dependencies: tiered detection rescue (Heron mid scores, img2table, Table Transformer
    detection, blocked by Heron's form/list/index regions) and structure clean-up (1-D NMS, empty columns dropped,
    gutter snapping, edge-row recovery, guarded spanning cells, overlap-aware cell text), with a per-table
    `confidence` and `source`. Developed on rounds 43-44, scored once on round 45: real tables found 34 vs H1's 29,
    rendered right 84 vs 83, negatives 1 of 108 both, but **real tables right 15 vs 15** (paired CI -4 to +4; right
    44.1% of returned vs 51.7%), median +0.09 s. So it finds more and its gridded-table structure is a little better
    (8 vs 6 of 15), but structure on partly ruled tables is still the bottleneck (7 vs 9 of 31). It suggests the
    Heron-high clean-ups as a safe upgrade to `aggressive` and the rescue tiers as optional. Before any port: re-run
    its round 45 numbers here, note that round 45 has already been looked at (H1's gate and the single-arm analysis),
    and gate it on a fresh round. Its "did not work" list (heuristic row splitting, span splitting, unconditional
    snapping, low rescue floors) saves repeating those.
    **Re-checked and closed as a port (2026-12-18):** VisionBench `tables_trl_equal_score.py` (rules `b45142e`) ran
    it against the shipped `aggressive_tables` on round 45 with one scorer for both: real tables right 15 vs 15
    (CI -4 to +4), its own figures reproduced exactly, report cells scored the same as VisionBench's cell rule. No
    port. Its code is still the place to start if a later retry needs the detection rescue tiers.
  - **Surya 2.5's table blocks (parked 2026-12-19; built on a Chinese base; the rule became a preference 2026-12-20, so it can be gated on merit).** In the
    Surya OCR screen (VisionBench `wave_b_surya_screen.py`, result `dd3efdd`) it marked a `Table` block on 88 of 746
    pages and returned each as HTML with rows, columns and spanning cells, in one full-page call (6-10 s a page on
    CPU, 2.4 GB with one llama-server slot and `--cache-ram 0`). **Not scored as tables.** A retry would score its
    table HTML with round 45's real-table rule against `tables="aggressive"` (round 45 has been looked at, so a screen),
    then a fresh round. Weights are under a modified OpenRAIL-M with competing-product and share-alike clauses, and
    they were deleted after the screen (`datalab-to/surya-ocr-2.5-gguf`).
- **A stray filter for PP-OCRv6's medium models.** They read more (+8 net on round 22 tune) but emit stray single
  characters and CJK glyphs on text-free images, and the strays score like real text, so a confidence floor can't
  remove them. Needs a new idea for telling strays from text. Gated to non-empty pages (OCR-1b, 2026-12-04) they
  added +1 net: `lfm_read` and the sharpened pass already cover most of the October +8. Round 22's 154 confirm questions were used by the OT0 gate and the Sonnet baseline (2026-11-29), so a
  retry needs a fresh set. Source: [archive/OCR-TextVQA_Improvement_Plan.md](archive/OCR-TextVQA_Improvement_Plan.md) 0.18.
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
  **That retry failed too (2026-12-07).** Lines, paragraphs and columns were grouped from the OCR boxes alone and
  judged on the same 43 pages: 16 b of 36 multi-group cards (limit 3), 1 b of 7 for the rest (limit 1). It passed
  every column fixture but did worse than the ink zones on real pages. Both kinds of geometry fail on photos,
  screenshots and flat graphics. Another rule set is unlikely to differ; it would need a layout model, which means a
  new model. Source: [archive/Output_And_Ingestion_Plan.md](archive/Output_And_Ingestion_Plan.md) step 5; VisionBench
  `ocr_groups_review.py`, `text_groups_5a.py`.
- **Heavy blur** (Sonnet 84.4%, Opus 96.2% vs 62.2% on real blur). Every preprocessing arm gave about +0, and the one
  learned deblurrer shortlisted, Restormer (MIT, MBZUAI + Google), failed: +0.8 on 342 pages at ~41 s a page, heavy
  pages +0.0 (OCR-3, 2026-12-07). No candidate in hand; another restorer is unlikely to differ. Sources:
  [archive/ocr_blur_improvement_plan.md](archive/ocr_blur_improvement_plan.md) 0.3, [archive/OCR_Blur_Improvement_Plan_2.md](archive/OCR_Blur_Improvement_Plan_2.md).
  - **Surya 2.5 as an extra reading on blurred pages (parked 2026-12-19; built on a Chinese base; the rule became a
    preference 2026-12-20, so it can be gated on merit).** VisionBench `wave_b_surya_screen.py` (rules `a777d04`, result `dd3efdd`), on the 121-page real-blur
    pool. Appending Surya's lines to today's `ocr` reading (OT0's filter) lifted key phrases from 68.6 to 75.4% (+6.7,
    CI 4.2 to 9.5). Mild pages went +9.2 and moderate +5.5, but **heavy pages +0** (12 pages). It added 5.4 lines a
    page (median 1). The same addition on scene photos failed its noise cap (2.9 lines a page), and Surya read alone
    was worse than PP-OCR on every set. A retry needs a noise bar and a fresh blur round. It costs 6-10 s a page and a
    llama-server process (2.4 GB), and non-ASCII text can come back as U+FFFD. For comparison, the other worker's
    partial GLM-OCR screen ([Potential_Chinese_Models.md](Potential_Chinese_Models.md) section 5.4, not re-checked here)
    reported its gain on heavy pages, the bucket where Surya gave none.

## `count_objects`

- **Flat 6+ counts and vector charts**, the largest measured gap left (40.0% vs Sonnet's 88.9%; charts 51.5% vs
  94.1%; round 35). LFM3 at 1024 tokens moved neither (CNT-1); CNT-0 split the misses into LFM3 undercounts (12),
  overcounts (13), one full-frame box (4) and the filters (4). Re-ordering scoreless boxes smallest-first in `nested_indices`, and a 0.25
  group IoU, moved no count on C1's 531 cached replies (2026-12-23, VisionBench `p7a_nested_replay.py`, `1d1fc7c`). A next attempt needs a different kind of method
  (for example counting chart marks from geometry) rather than another LFM3 setting. Counting marks by colour
  regions failed its ceiling check (2026-12-07: 4 of 38 misses fixed even with an oracle colour, 44 broken): marks of
  one class differ in colour or touch, and Commons chart renders are not pixel-flat. A retry needs a different
  definition of "one mark". Source: [archive/Chart_Counter_Plan.md](archive/Chart_Counter_Plan.md). Source:
  [archive/Lagging_Tools_Improvement_Plan.md](archive/Lagging_Tools_Improvement_Plan.md), Wave 0B and Wave 1 sprint 1.
- **Photo absent look-alikes**, narrowed by C3 (2026-11-29) and P2 (2026-12-04: 72.9% counted 0 on fresh round 40).
- **Falcon Perception** for crowds stays parked: it needs Triton and CUDA `flex_attention`, which don't run on
  Windows CPU.
- **`crowd_range`'s 0.3 SAM 3 floor** was picked by looking; any change needs a fresh crowd set. Source: [docs/history.md](../docs/history.md),
  "`crowd_range` brackets crowds with SAM 3".
- **Adaptive threshold prevalence** (opt-in `adaptive_threshold`, default off). It provably drops a real but weaker
  second instance for some score pairs; how often real photos produce that pair was never measured. Low priority
  while it stays opt-in. Source: [archive/ADAPTIVE_THRESHOLD_RISK_ANALYSIS.md](archive/ADAPTIVE_THRESHOLD_RISK_ANALYSIS.md).

## `detect_objects`

- **Tiled detection for tiny objects in large images** (SAHI-style: overlapping tiles plus the full image, boxes merged),
  opt-in only, after the release (user, 2026-12-24). Never measured here for detection. First step: measure how much
  shipped SAM 3 misses on small objects in large photos; stop if there is no gap. Then compare against the shipped call
  on fresh photos, with absent objects included, since each tile is another chance of a false box. Cost: SAM 3 takes
  about 7 s a view, so 2x2 plus the full image is about 35 s. A caller can already crop and call again.
  **Not for counting:** tiling failed there (`neg_spotted_ball` 1 -> 6 at 2x2, 15 at 3x3), on synthetic shapes with our
  own merge, not SAHI's. Source: [docs/history.md](../docs/history.md), "Tiling and exemplar prompting"; VisionBench
  `benchmarks/tiling.py`.

## `spatial_relations`

No open ideas. Closed 2026-12-23 by the user:

- **A 5 px contact tolerance**, written for SAM 3 masks, which stop a few pixels short of a hand. `spatial_relations`
  has used SAM2 masks since the 2026-10-13 revert, and SAM2 does not share the shortfall. On rounds 12 + 12b with
  Grounding DINO + SAM2 (VisionBench `results/gd_sam2_held_compare.json`, 167 rows, seen data), the 22 pairs
  labelled contact but measured separate sit a median 54.9 px apart, only 5 within 5 px; 7 of the 30 correctly separate
  pairs are within 5 px. The tolerance would gain 5 contacts and lose 7 (net -2). SAM2's contact misses are locating
  errors, and its larger error runs the other way (23 of 53 separate pairs measured touching or overlapping).
  Sources: [archive/sam3_expansion_plan.md](archive/sam3_expansion_plan.md),
  [CV_Quality_Improvement_Plan.md](CV_Quality_Improvement_Plan.md) 0.1.
- **Keeping more than one box per name** (failed screen 2026-12-23, VisionBench `p5_instance_pick_screen.py`, rules
  `a173bd5`, result `618c9f5`, round 12 seen data). Shipped picks reproduced October's figures. Moving a name off a box
  the other name took changed no pair (the two names never shared a box). Preferring the closest near-top pair moved
  distractor agreement 51 -> 53 of 67 (bar +4) but false touch on separate pairs 23 -> 27 of 53 (limit +1). A retry
  needs a signal for *which* instance the question means, not proximity.
  Source: [CV_Quality_Improvement_Plan_2.md](CV_Quality_Improvement_Plan_2.md) 0.3.

## `query_image`

- **No open step.** Plan 3 closed 2026-12-01 (Q2-F `verify_presence` shipped); Lagging_Tools VQA-1, VQA-2, VQA-3
  and VQA-4 (Granite Vision 5.0-4B and 3.2-2B; Phi-4-multimodal has no CPU ONNX build) all failed or were dropped,
  2026-12-03 to 12-07. Reopen only for a new candidate that first passes a CPU Stage 0 on speed and answer format.
- Prior plan done 2026-11-05 ([archive/Query_Image_Improvement_Plan.md](archive/Query_Image_Improvement_Plan.md)). Routing multiple-choice questions to `classify_image` was closed 2026-11-05 without a gate: only 62 of the 3,789 seen questions offer a choice (mostly "left or right"), the shipped tool already gets 55 of them right, and most of the 7 misses have "yes" as their label, which a pick among the options cannot give. At most 2-3 were winnable.

## `measure_framing`

- **Retiring Moondream2** (`MAIN_SUBJECT_QUESTION`, `BUSY_BACKGROUND_QUESTION`, low-score prose) failed with `LFM2.5-VL` (gate K3, [archive/Critique_Composition_Improvement_Plan.md](archive/Critique_Composition_Improvement_Plan.md)) and with `LFM3-VL-2B`
  (2026-12-07: subject -10.3, busy 42.3% vs 69.2%, "no" on all 77). No candidate in hand.

## `query_image(structured_analysis)` and the defect probe

- **Hand and face crops without Grounding DINO.** Swapping the locator means retraining the probe and re-scoring
  round 10. Source: [archive/sam3_expansion_plan.md](archive/sam3_expansion_plan.md) "Not in scope".
- **Specificity** is the open gap (66.7% of clean images left alone end to end). Fine-tuning DINOv2 itself is
  lower priority: more labels already made the linear probe worse on unseen images. Source: [docs/history.md](../docs/history.md), the defect
  probe sections; [archive/model_variants_and_loras.md](archive/model_variants_and_loras.md) section 5.
- **C2PA manifests** are not read by the metadata check (`forensics.py`), which reads generators' own records
  (A1111/Forge, ComfyUI, InvokeAI, XMP) and generator names. Reading them needs a new dependency. Source:
  [archive/Output_And_Ingestion_Plan.md](archive/Output_And_Ingestion_Plan.md) step 14.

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
another route), 3 image diff (a per-pixel version failed its screen 2026-12-07: compression and resizes look
like edits at every threshold; a retry needs a structural comparison, see docs/history.md), 4 chart to data table (DePlot), 5 UI element detection (OmniParser's
detector is AGPL), 7 handwriting OCR (needs handwriting test images), 8 multilingual OCR (PP-OCR's multilingual
recognisers are barred; waiting on round 6's language tags), 9 depth (Depth Anything V2 is ByteDance/HKU, so
barred; needs a non-Chinese model).

- **An anatomy check tool** (the user's idea, 2026-12-14): a tool of its own that checks people and creatures for
  anatomy errors (extra or missing fingers and limbs, impossible joints, mismatched sides), possibly with
  MediaPipe's pose, hand and face landmarks (Google, so not barred; `mediapipe` is already in `.venv`, outside
  `uv.lock`). Today the only anatomy signal is the defect probe inside `query_image(structured_analysis=true)`.
  Know before starting: **MediaPipe hand landmarks were tried on the probe's hand crops and gave nothing**: they
  landmarked only 17% of crops, defective or not ([docs/history.md](../docs/history.md), "the probe reads
  DINOv2-large", 2026-10-09). A retry needs a different angle, such as whole-body pose on the full image (limb
  count, joint angles, left/right consistency) rather than hand crops, and a Stage 0 on round 10's user-graded
  images, scored against the shipped probe, before anything is built. GeminiVisionMCP's `analyze_character` and
  `detect_generation_errors` are the cloud analogs.
- **Pixel-level output and layer isolation** (the user's idea, 2026-12-15): masks, depth, surface normals, RGBA layers
  and SVG. Most of it is code on top of models already loaded; only depth needs a new model.
  - *Code only:*
    - **Instance masks.** Export the SAM 3 / SAM2 masks the tools already compute (PNG or run-length encoded).
      SAM 3's masks stop short of hands, which is why `spatial_relations` stayed on SAM2.
    - **Masks from box or point prompts.** SAM2 takes boxes and points natively, so a caller can pass a
      `detect_objects` box or a point and get a mask back, with no text label.
    - **"Segment everything."** SAM2's automatic mask generator, with regions named by CLIP over each crop or by
      Florence-2's dense regions.
    - **Part decomposition for game assets** (a target use, not a separate tool): name the parts ("hat", "belt",
      "cloak"), mask each with SAM 3 as `detect_objects` does, and return cutouts, plus normals once those exist.
    - **Character-level segmentation** (minor): split PP-OCR word boxes into characters and threshold each, to mask
      every instance of a letter. Rough on clean print, poor on stylised text.
    - **RGBA cutouts.** The mask becomes the alpha channel. Soft edges (hair, fur) can be refined with closed-form
      matting (`pymatting`, an algorithm, MIT), using an eroded and dilated mask as the trimap. BiRefNet and
      ViTMatte are Chinese, so they are barred.
    - **Flat-image layers.** Colour quantisation plus connected components on images the router's pixel test calls
      flat.
    - **SVG.** Trace the masks or colour layers with vtracer (MIT) or OpenCV contours and curve fitting. Not potrace:
      it is GPL. Clip art traces well; a photo comes out as a poster.
  - *Needs a model:*
    - **Depth** (row 9 above). Non-Chinese candidates to vet: MiDaS/DPT (Intel, MIT), Depth Pro (Apple, check its
      licence), Marigold (ETH, built on Stable Diffusion, heavy on CPU).
    - **Normals.** Can be computed from depth as gradients in numpy, assuming a field of view; noisy at edges. Clean
      normals need their own model (Marigold-normals, DSINE, Omnidata). Once a normal map exists, labelling each
      surface as facing up, toward the camera or sideways is a few lines of numpy.
    - **Photo layers.** The background behind a removed object needs filling. OpenCV inpainting (Telea or
      Navier-Stokes) handles small holes; large ones need a model (LaMa, Samsung, Apache-2.0).
  - *Open questions:*
    - How a tool returns images, given every tool returns JSON now: a written file path or base64. Follow the
      Output_And_Ingestion_Plan's conventions.
    - A `MODEL_MEMORY_GB` entry for any depth model.
    - A gate: SAM masks can be scored against COCO's own masks; depth and normals need labelled sets. Candidates
      (check each licence): iBims-1, MPI Sintel, ScanNet, KITTI, NYU Depth v2.
  - *Source:* the user's question of 2026-12-15, then Google's "Visual perception with Nano Banana 3" page
    (aistudio.google.com/learn/visual-perception-with-nano-banana-3). Its prompt-steered geometry (see through an
    occluder, mirror surface vs reflection, glass vs what is behind it) needs a generative model and is filed as a
    GeminiVisionMCP idea instead. Skipped from that page: relighting (rendering, the caller's job), masks shaded by
    world knowledge (interpretation is the caller's job), metalness and roughness maps (a niche model), and dense
    crowd segmentation (overlaps closed counting ideas: SAM 3 as a counter, tiling).
  - *Suggested order:* masks and cutouts, then flat layers and SVG, then depth and normals.

## Parked

- **Blank-image re-ask as a `query_image` confidence signal** (Ergo P3) and **Kosmos-2.5 as a table reader** (Ergo P4):
  too large for the release. P3 needs a calibrator refit and a fresh VQA round; P4 needs a new 1.3B model and restated
  bars. Source: [archive/Ergo_CV_Quality_improvment.md](archive/Ergo_CV_Quality_improvment.md) R.2.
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
- **DINOv2-base for the defect probe** (2026-12-07, VQA-5): round 10 had already scored it with the shipped recipe,
  unseen-94 AUC 0.737 vs large's 0.810 and specificity 69.7 vs 84.1%; a fresh set will not close a 0.07 gap.
- **Gemma 4 E4B `UD-IQ2_M` (`llama.cpp` CPU).** Tested and retired 2026-11-24: passed Stage 0 memory/speed (`2.68/3.1 GB`, `11.05 s`), but failed Plan A1 caption (`-13.2` matched recall, `15/120` loops), Plan C0 controls (`3/8` & `5/8` negatives, `0.17` IoU), and Plan B1 (`7/20` parse errors); see [archive/gemma_4_e4b_iq2_xxs_iq2_xs_cpu_vision_guide.md](archive/gemma_4_e4b_iq2_xxs_iq2_xs_cpu_vision_guide.md).
