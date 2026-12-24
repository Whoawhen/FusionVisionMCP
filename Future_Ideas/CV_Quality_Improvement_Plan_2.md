# FusionVisionMCP — CV Quality, Accuracy & Recall Improvement Plan

Status: **reviewed 2026-12-23 (Opus 5.5). Section 0 supersedes everything below where they disagree.** The file was
written at the repo root by another model, then moved here (renamed `_2`) in this review. Only cached data was read:
no model calls, nothing run, nothing shipped.

## 0. Review (2026-12-23, Opus 5.5): supersedes below

**Verdict.** Of the 8 proposals (14 parts):

- **One part is ready to build**: the Section 3.1 figure hygiene.
- **Four survive as cheap checks that come before any code**: P1 as a margin-only arm, P3 Stage A, P5's instance pick,
  and P7 Part A.
- **Three need a decision from the user**: P1 reopens Q1(b), which the user closed; P2 needs a new kind of truth; and
  P8 Part B adds a dependency.
- **The rest drop**: their bars cannot be reached, their models break the size cap, or the plan misread the data
  behind them.

The plan's Tier 1 label ("< 1 hour, immediate payoff") does not hold under the standing rules. Every change that moves a
measured output still needs its gate, and a fresh round, before it ships.

### 0.1 Offline checks run in this review (cached rows only)

- **P1 on the two Q1(b) screens** (VisionBench `scratch/q1b_crop_all_screen/raw.jsonl` and
  `scratch/q1b_crop_all_r33_screen/raw.jsonl`). These hold every crop's LFM3 reply and CLIP probabilities. The table
  re-scores the "crop-check every agreeing 1-2" arm with a CLIP drop margin, `max(alt) - asked > m`:

  | margin m | r40 absent zeroed | r40 present to 0 | r33 absent zeroed | r33 present to 0 |
  | --- | --- | --- | --- | --- |
  | 0 (screened) | 36 / 43 | 0 / 80 | 14 / 18 | **3 / 61** |
  | 0.06 | 36 / 43 | 0 / 80 | 14 / 18 | 2 / 61 |
  | 0.12 to 0.20 | 36 / 43 | 0 / 80 | 14 / 18 | **1 / 61** |

  - The margin alone meets the failed rule (present sent to 0 <= 1). It loses no catch on either set, because absent
    look-alikes lose by wide margins (0.64 to 1.0).
  - Read this as a reason to build a fresh round, not as a pass: the numbers come from the sets the arm failed on.
  - **The WordNet hypernym veto adds nothing and does harm.**
    - The plan misstates the three r33 losses:
      - "airplane" was denied as **"helicopter"**, not "jet/aircraft". That is a co-hyponym, so the veto would not fire.
      - "bowl" was denied as "plate", also a co-hyponym.
      - Only "fedora" denied as "hat" is a hypernym, and the margin already saves it.
    - The veto would also keep absent objects that the shipped arm zeroes. An absent "tin can" was denied as "metal
      container", which is its hypernym. An absent "high heels" was denied as "shoe" on one box.
    - Drop the veto. Its 180 KB WordNet table and its licence check go with it.
- **P4's ceiling on run #6** (`plan1218_run6_mining.json`, `vqa_text_miss_examples`). 50 of the 100 text misses have
  the answer in the `ocr` reading. Of those 50:
  - **12** are close misses (string similarity >= 0.8) that a spelling snap could fix.
  - The other 38 picked the wrong text, refused, or answered in a sentence.
  - One of the 12 (NAVAER-1525 vs -1925) is blocked by the plan's own digit veto.
  - Some of the rest are grader wording ("Thankyou!!", "WIKIMEDIA FOUNDATION").

  That puts the ceiling at about +3.2 points on 341 text questions, before any wrong snap. The bar is +3.0 points with
  a CI above 0 on fresh data. The ceiling sits at the bar, so **P4 is not worth a round as specified**.
- **P8 Part A's ceiling** (`ai_defect_e2e.json`, pooled 47 defective / 47 clean). Clean specificity is 76.6% with all
  checks and 80.9% with the probe alone. Removing every gibberish and metadata flag can therefore gain at most
  **+4.3 points (2 images)**, so the plan's +7 bar cannot be met.
  - Those same checks add **+10.7 points of sensitivity** (57.4 -> 68.1%). They catch real defects.
  - The plan's 84.1% -> 66.7% gap compares the probe's offline round-10 score with an end-to-end subset. Those are
    different sets.
  - 8 of the 94 rows carry a gibberish flag. **P8 Part A drops.**
- **P5's diagnosis holds** (`gd_sam2_held_compare.json`, gd_sam2 rows). On `held_distractor`, **13 of the 17
  disagreements located the wrong instance** (`labelled_instances: false`). Another 8 agreed only by luck, with the
  wrong instance. The `labelled_instances` field is instance truth, so a screen can score "picked the labelled
  instance" directly.
- **P6's addressable slice is small** (`plan1218_ui_detect_mining.json`). Of the 40 UI-element misses:
  - About 6 to 12 name text that is on screen ("Edit Actions in Channel 1 window", "START button", "New Game button").
  - Most are generic names with nothing for OCR to anchor on: "button" ×10, "window", "menu", "panel".
  - So the +15-point recall bar would need nearly every anchored miss fixed.

### 0.2 Errors in the sections below

- **P2's gate is circular.** `pdf_round42`'s truth *is* the PDF's own text layer (`pdf_render_scale_screen.py` line 7),
  so native extraction would score about 100% by construction. The plan also misquotes the baseline:
  - First-reading precision is **93.84%**, not 79.48%.
  - First-reading median time is **2.85 s**, not 1.06 s.
  - Scale 2 gained **+0.99** on the first reading (CI -1.2 to +2.9), not +4.52 to 98.25%.
  - The 68.2% full-`ocr` precision partly counts text that is really there but missing from the layer (text inside
    images, figure labels).

  P2 is also **not net-new**. It is the "sibling idea" in
  [archive/Improvement_Plan_2026-12-18.md](archive/Improvement_Plan_2026-12-18.md) Track T step 4.
- **P7 Part A overstates the cause.** CNT-0 (Open_Ideas line 107) split the flat misses as follows: filters **4**,
  full-frame box 4, LFM3 undercounts 12, overcounts 13. The plan's "8 of 33 from the filters" merges the filter and
  full-frame rows. The plan also misstates the nested rule:
  - What ships: at least 90% inside a larger box, and under 0.85 of its area (`_NESTED_INSIDE`, `_NESTED_SIZE_RATIO`).
  - What the plan says: "containment >= 0.85".

  The PoC also rewrites the parts rule, which goes beyond the fix it describes. The emission-order case is real but
  narrow: a member must have IoU >= 0.55 with its own group box.
- **P7 Part B (Molmo2-O-7B) breaks the size cap.** The sibling plan's hard limit is "no model larger than what ships
  today", and the largest model that ships is LFM2.5-VL-3B. Molmo2-O-7B exists, but no GGUF or llama.cpp support for it
  was found (only a community GPTQ build). MolmoE already went out on memory (Q4b). **P7 Part B drops** unless the user
  lifts the cap.
- **P3 Stage B: TableFormerV2.** A `docling-project/TableFormerV2` repo exists on Hugging Face, but nothing found
  confirms the plan's "52M EfficientNetV2-S, late 2026" description, and its card was not read. TableFormer v1 already
  failed (41 vs 40). Read the card and licence before writing any Stage 0 rules.
- **P3 Stage A's cause is assumed, not shown.** Round 45 has **20** shape-right but wrong tables: 14 rendered (booktabs
  5/8, hlines_zebra 5/8, plus merged_grid, spreadsheet, thick_outer and invoice) and 6 real. The rows record only
  text_hits and cells (for example 27/40). Nothing shows that wide merged spans cost those cells. `cell_text` does
  assign each span by its centre only (`tables.py:263`), so the mechanism is possible.
- **P8 Part C is a measured-scope change, not hygiene.** CLAUDE.md says C1 was not measured inside `query_image`, and
  routing `count_image` through `count_report` adds LFM3, C3 and P2 time to every count cross-check. Its bar ("improves
  over pre-C1") is too weak. It needs a gate on `check_consistency`'s flag quality, the way Wave 0A re-measured it.
- **P4 example.** "FusionVisionMCP -> FusionVisionMP" is `caption`'s banner, not a `query_image` miss.
- **Governance line.** Since 2026-12-20, Chinese-developed models are a *preference* against, not a bar. No proposal
  depends on this.
- **Section 3.1.**
  - Item 1 is right in substance. `constants.py:92-94` and `tools/detection.py:405-406` still quote the ORT 1.30 gate
    (55.4%, 78.0%). The ORT 1.32 re-run (CLAUDE.md) gave 54.1% and 78.7%, with every verdict rule still passing.
    Whether `COUNT_RELIABILITY_LFM3` and `COUNT_AGREEMENT_FUSED` are restated from the 1.32 rows is the user's call.
  - Items 2 and 5 are right: `TABLES_AGGRESSIVE_NOTE` should say 15 / 29 with the line classifier off, and
    `COUNT_PRESENCE_NOTE`'s 69% / 30% were measured before C1.
  - Items 3 and 6 are not discrepancies. Item 3 is P7's claim; item 6's figures are already explained by their
    different denominators.

### 0.3 What survives, and the order

Pause for the user's go between steps (sprint pacing). Each step is labelled with the model it suits. "Sonnet" means a
new session with a handoff; models are never switched mid-session.

| # | Step | Model | Cost | Stops for |
| --- | --- | --- | --- | --- |
| 1 | **Figure hygiene** (3.1 items 1, 2, 5). Restate the C1 figures as the ORT 1.32 re-run (photos 54.1%, flat 78.7%). Change `TABLES_AGGRESSIVE_NOTE` to "15 of 29 (52%), line classifier off". Add "measured before C1 and the crop check" to `COUNT_PRESENCE_NOTE`. Sync each tool's opening, `manifest.json` and the README tiers. Whether to recompute the two LFM3 reliability tables from the 1.32 rows is the user's choice. | Sonnet 5.5 | about an hour; the fast suite plus parity checks | **Done 2026-12-23** in the review session (text only, no CV work): `constants.py` (C1 comment, Heron comment, `TABLES_AGGRESSIVE_NOTE` 15 of 29 / 52%, `COUNT_PRESENCE_NOTE` qualifier), `count_objects`' docstring, `tables.py` docstring, `manifest.json`. README tiers carried none of these figures. The two LFM3 reliability tables stay at their 1.30 values unless the user asks. Fast suite 880 passed. |
| 2 | **P7 Part A replay, zero model calls.** Run the cached LFM3 replies (231 photo, 300 flat, the 18 C0 controls) through two variants: (a) smallest-first order for scoreless boxes only; (b) (a) plus `_NESTED_GROUP_IOU` 0.25. Fix the rules first: no control broken (`neg_spotted_ball` first), flat absent >= 88.0%, net exact count >= +1.5 points. A pass earns a fresh round, not a ship. | Opus 5.5 | seconds, CPU only | **FAIL 2026-12-23, closed.** VisionBench `p7a_nested_replay.py` (rules `adbb475`, result `1d1fc7c`): parity held (every cached count reproduced, 54.1% / 78.7%). Both variants work on toy cases but moved **no count** on the 531 counts or the 36 C0 rows (rule 4: +0.0 vs +1.5). The nested filter drops a box on only 13 of 432 LFM3 replies, and none of those is the emission-order or overlapping-pair case. CNT-0's 4 filter misses come from somewhere else (the envelope filter, or a different nested case). |
| 3 | **P5 instance-pick screen**, on the held sets (seen data; it decides whether a round is worth building). Arms: (a) shipped `max(score)`; (b) keep the top 3 boxes per name at >= max(0.425, 0.85 × best), with cross-name de-collision at IoU >= 0.85; (c) (b) plus the proximity tie-break. Score "picked the labelled instance" and agreement, and report false touch on `separate` pairs for (c) separately, since proximity pushes toward touching. Leave out `check_depth` (a separate idea that needs its own truth). | Opus 5.5 (rules), Sonnet (harness) | about 40 min CPU | **FAIL 2026-12-23, closed.** VisionBench `p5_instance_pick_screen.py` (rules `a173bd5`, result `618c9f5`). S matched `locate_related` on every row and reproduced October's figures (distractor 51/67, single 37/39, separate false touch 23/53, labelled instances 86/106). B changed no row, because the two names never landed on one box. C changed 12 rows: distractor 51 -> 53 (bar +4, fails) and false touch 23 -> 27 (limit +1, fails); single held at 37, labelled instances 86 -> 88. Proximity buys contacts by calling separate pairs touching. |
| 4 | **P3 Stage A diagnosis.** On the 20 shape-right, wrong tables, re-run Heron, Table Transformer and the cell reading, and count how many wrong cells come from one span crossing 2+ columns. Implement the splitter and replay round 45 only if those spans explain >= 50% of the lost cells. | Opus 5.5 | zero model calls (cached) | **Splitter ruled out 2026-12-23.** VisionBench `p3a_cell_loss_diagnosis.py` (rule `667a12d`, result `a24d6df`). Of 166 lost cells, crossing spans account for 5 and spill for 2 (4.2%); 134 are misread, 16 empty, 9 box misses. **Finding:** 106 of the lost cells are Unicode forms (PP-OCRv6 reads °C as U+2103, which the scorer cuts to the digits), and NFKC would make 12 of the 20 tables right (10 rendered, 2 real). **Re-score done 2026-12-23** (`tables_nfkc_rescore.py`, `83ed5c7` / `19e04a0`): no cell lost, no verdict changed; classifier off + NFKC, `aggressive` rendered 96.9% (was 86.5), real 16 of 29; `tables=true` rendered 62 of 62, real 6 of 6. Full NFKC on `ocr`'s output rejected (it flattens CO₂, footnote ¹, ½, ™); a targeted map (℃/℉, full-width ASCII, ligatures; `ocr` tool only) **PASSED 2026-12-23** (VisionBench `ocr_ascii_map_gate.py`, rules `9d192bb`, amended `a721642` before any run, round `48bb9cd`, result `5036e88`): fresh tables round 49, `aggressive` right 88.2 -> 97.8% (+115 cells, CI 49 to 192), `tables=true` 52 -> 59 of 59, nothing lost; key phrases 874 = 874 of 1,150. **Shipped 2026-12-23** on the user's decision (`OCR_ASCII_MAP`, `ocr_pages(ascii_map=True)`); parity `f89017e`: every code point, 40/40 pages. |
| 5 | **P1, margin-only arm.** The user has to reopen Q1(b) first. Fix m = 0.12, which cached data cannot tell apart from 0.12-0.20, and remove P2's trigger for agreeing 1-2 counts. Build a fresh round 48 with look-alike and generalist photo counts and owner blind-checked labels. Rules before the run: the C0 controls, present to 0 <= 1, absent-zero gain >= +8 points with a CI above 0, and median time below shipped P2. No WordNet veto. | Opus 5.5 (rules and round); code Sonnet 5.5 | a round of the user's labelling time | **the user reopening Q1(b)** |
| — | P2 (native PDF text) | needs truth that is not the text layer: PDFs generated from known text, including broken-ToUnicode, hybrid scanned and blank pages. Scope it to `ocr` only, because `caption`'s text line and `query_image`'s context each need their own gate. Large speed win if it holds. | — | the user deciding it is worth a synthetic round |
| — | P8 Part B (C2PA) | a real open gap, low cost, but a new native dependency (`c2pa-python`) and a set of signed test files | — | the user's go on the dependency |
| — | P8 Part C, P6 | parked: Part C needs a `check_consistency` gate; P6 needs a new UI round for a small slice | — | the user |
| ✗ | P1's WordNet veto, P4, P7 Part B, P8 Part A | closed in 0.1 / 0.2 | — | — |

**Date:** 2026-12-23
**Scope:** Full-repository computer vision quality, accuracy, recall, and hallucination audit of `FusionVisionMCP` (`main @ a01f4c8`) paired with verified results files in `FusionVisionMCP` and `C:\AI\Projects\VisionBench`.
**Governance:** 100% compliant with `CLAUDE.md` per-tool standing rules, local CPU-only execution, non-Chinese model & base-model provenance, permissive open-source licensing, deferred fine-tunes, and the eager torch-free package import invariant.
**Placement Note:** `Future_Ideas/CV_Quality_Improvement_Plan.md` already exists as a tracked file on `main` (committed 2026-12-23 at `65a67d0`, reviewed by Opus 5.5). Because Windows NTFS is case-insensitive, this net-new audit and proposal set is written at the repository root (`CV_QUALITY_IMPROVEMENT_PLAN.md`) so zero tracked files are modified; it can be archived or moved to `Future_Ideas/CV_Quality_Improvement_Plan_2.md` once reviewed.

---

## 1. Repository Map, Verified Scoreboard & `CLAUDE.md` Anti-Duplication Delta

### 1.1 Repository & Pipeline Architecture Map

1. **Entry Points & Torch-Free Import Boundary:**
   - CLI entry: `src/fusion_vision_mcp/cli.py:13` (`build_parser`) and `src/fusion_vision_mcp/__init__.py:338` (`main` -> `create_server` at `__init__.py:310`).
   - Lifespan & memory governor: `app_lifespan` (`src/fusion_vision_mcp/__init__.py:86`) instantiates `ModelMemoryManager` (`src/fusion_vision_mcp/memory.py`) with `MODEL_MEMORY_GB` (`src/fusion_vision_mcp/constants.py:617-637`) and wraps 16 lazy model factories (`_make_*`, `__init__.py:125-211`) inside `IdleProxy(IdleReleased(..., manager=memory))` (`__init__.py:217-305`).
   - **Eager Import Invariant (`CLAUDE.md:526-573`):** `fusion_vision_mcp/__init__.py`, `protocols.py`, `analysis.py`, `images.py`, `params.py`, `detection_policy.py`, and `constants.py` import **neither** `torch` nor `transformers` at module import time (`python -c "import sys, fusion_vision_mcp; assert 'torch' not in sys.modules"`).
2. **MCP Tool Surface (15 Tools Across 5 Modules):**
   - Registered in deterministic order by `register_all` (`src/fusion_vision_mcp/tools/__init__.py:43`), each wrapped in `_FiniteResults` -> `finite_json` (`src/fusion_vision_mcp/jsonsafe.py` via `tools/__init__.py:15,35`):
     - `src/fusion_vision_mcp/tools/text.py`: `ocr` (`:42`), `caption` (`:158`), `process` (`:410`).
     - `src/fusion_vision_mcp/tools/detection.py`: `detect_objects` (`:127`), `dense_region_caption` (`:274`), `count_objects` (`:296`), `segment` (`:660`), `estimate_depth` (`:735`), `spatial_relations` (`:799`).
     - `src/fusion_vision_mcp/tools/vqa.py`: `query_image` (`:37`), `classify_image` (`:365`), `batch_analyze_images` (`:408`).
     - `src/fusion_vision_mcp/tools/aesthetics.py`: `score_aesthetics` (`:24`), `measure_framing` (`:137`).
     - `src/fusion_vision_mcp/tools/status.py`: `server_status` (`:12`).
3. **Model Routing & Pipelines:**
   - **Ingestion & Pre-Processing:** `get_images` (`src/fusion_vision_mcp/images.py:136`) validates paths/magic bytes, applies `ImageOps.exif_transpose`, renders PDFs via `pypdfium2` at 72 dpi (`_pdf_pages`, `images.py:123`), and handles crop regions (`crop_region`, `images.py:152`).
   - **Photo vs. Flat Router (`src/fusion_vision_mcp/routing.py:55`, `classify_image_type`):** Edge-density + grayscale histogram heuristic (98.0% on 100 labelled images) routing photos (`"natural_photo"`) vs. flat graphics (`"graphic_or_text"`).
   - **OCR & Tables:** `PPOCREngine` (`src/fusion_vision_mcp/ppocr_engine.py:42`, RapidOCR ONNX PP-OCRv6 English mobile det+rec, `Global.use_cls=False` at `:79`) + multi-column projection splitting (`src/fusion_vision_mcp/layout.py:154`, `column_boxes`) + unsharp second pass (`ocr_pages`, `src/fusion_vision_mcp/analysis.py:1420`) + LFM2.5-VL-3B ONNX missed-line recovery (`ocr_fusion.py:72`, `missing_lfm_lines`); `EasyOCREngine` (`src/fusion_vision_mcp/easyocr_engine.py:19`) for non-PP-OCR scripts and `< 0.20` generative gibberish (`tools/vqa.py:268-291`); `HeronLayout` (`docling-layout-heron`, `src/fusion_vision_mcp/tables.py:145`) + Microsoft Table Transformer (`img2table` + `TATRStructure`, `tables.py:306`, `read_tables`).
   - **Captioning & VQA:** `LfmOnnxCaptioner` (`LiquidAI/LFM2.5-VL-3B-ONNX` q4 + fp16 vision, `src/fusion_vision_mcp/lfm_onnx.py:28`) primary for `caption` and `query_image`, with Florence-2-large (`src/fusion_vision_mcp/florence2.py:29`) for `<OD>`/`<DENSE_REGION_CAPTION>`/flat detection & fallback captioning, Moondream2 rev `2025-01-09` (`src/fusion_vision_mcp/moondream.py:26`) strictly retained for `measure_framing` (`tools/aesthetics.py:137`) and VQA fallback, `caption_objects.py` + `Sam3` for `caption(verify_objects=true)`, and `vqa_confidence.py` (`data/vqa_calibrator.json`) for calibrated VQA correctness probabilities.
   - **Detection, Counting, Segmentation & Depth:** `Sam3` (`facebook/sam3` bf16, `src/fusion_vision_mcp/sam3.py:27`) for photo `detect_objects` (`LOCATE_BOX_THRESHOLD = 0.125`) and `crowd_range`; `GroundingDino` (`IDEA-Research/grounding-dino-base`, `src/fusion_vision_mcp/grounding_dino.py:23`) for photo `count_objects` (`COUNT_BOX_THRESHOLD = 0.425` + `adaptive_threshold.py`) and `spatial_relations` (`analysis.py:434`); `Lfm3OnnxCounter` (`LiquidAI/LFM3-VL-2B-ONNX` q8, `src/fusion_vision_mcp/lfm3_onnx.py:24` + `lfm3_boxes.py:38`) for C1 box re-counting (`analysis.py:912`) and C3/P2 crop denial (`analysis.py:996`); `Sam2` (`facebook/sam2.1-hiera-large`, `src/fusion_vision_mcp/sam2.py:15`) for `spatial_relations`, `segment`, silhouette lobe checks, and `ViTMatte` (`src/fusion_vision_mcp/vitmatte.py:20`) trimap cutouts; `DptHybrid` (`Intel/dpt-hybrid-midas`, `src/fusion_vision_mcp/depth.py:22`) for `estimate_depth`.
   - **Aesthetics, Classification & Forensics:** `AestheticPredictor` (`laion/CLIP-ViT-H-14`, `src/fusion_vision_mcp/aesthetic.py:23`) for `classify_image`, `score_aesthetics`, and C3/P2 crop voting; `Dinov2Large` (`facebook/dinov2-large`, `src/fusion_vision_mcp/dinov2.py:18`) + `defect_probe.py` (`data/defect_probe.json`) + `forensics.py` (`analyze_metadata_anomalies`, `:112`) for `query_image(structured_analysis=true)`.

---

### 1.2 Readings Confirmed & Verified Baseline Scoreboard

All governance, problem-statement, roadmap, and benchmark results files were read directly and cross-checked:
- **Governance & Problem Statements:** `CLAUDE.md` (lines 1–787), `Future_Ideas/README.md`, `Future_Ideas/Open_Ideas_By_Tool.md`, `Future_Ideas/CV_Quality_Improvement_Plan.md` (including Section 0 Opus 5.5 review & Q1(b) screens), `Future_Ideas/frontier_capability_gaps.md`, `Future_Ideas/archive/counting_problem_statement.md`, `Future_Ideas/Handoff_And_Specialists_Plan.md`, `Future_Ideas/Lagging_Tools_Improvement_Plan_2026-12-18.md`, `Future_Ideas/archive/Improvement_Plan_2026-12-18.md`, `Future_Ideas/NEXT_GEN_IMPROVEMENT_PLAN.md`, and `Future_Ideas/Chinese_Models_Gate_Plan.md`.
- **Results Files Verified (`FusionVisionMCP` & `C:\AI\Projects\VisionBench`):** Every metric below is verified against an actual JSON/report file.

| Tool / Capability | Verified Local Baseline | Frontier Reference | Remaining Gap / Bottleneck | Exact Results File & Line / Key |
| :--- | :--- | :--- | :--- | :--- |
| **`count_objects` (Photos, Fresh r33 w/ P2)** | **64.5%** exact (`149/231`), MAE `0.805`; absent-zero **63.2%** (`55/87`); `6+` **47.6%** (`20/42`) | Sonnet **84.4%**, Gemini **87.9%** (absent **93.1%**, `6+` **64.3%**) | `-23.4 pts` exact; `-29.9 pts` absent-zero; `+15.77 s` SAM 3 P2 trigger | `VisionBench/benchmarks/results/wave_a_r33_p2_rerun.json:5-16,37`; `frontier_capability_gaps.md:29` |
| **`count_objects` (Look-Alike Absent r40 w/ P2)** | **72.9%** absent-zero (`140/192`, `+17.2` over C3 `55.7%`); present 1–2 exact **92.4%** (`109/118`) | — | `27.1%` look-alike absent still counted non-zero; `+15.77 s` trigger median | `VisionBench/benchmarks/results/wave1_p2_gate.json:3-37` |
| **`count_objects` (Flat Images r35, ORT 1.32)** | **78.7%** exact (`236/300`, MAE `0.957`); `1–5` **84.1%**; **`6+` 44.4%** (`20/45`); vector charts **51.5%** | Sonnet **84.0%**, Gemini **96.3%** (`6+` **95.6%**, charts **98.5%**) | **`-51.2 pts`** on flat `6+` (`44.4%` vs `95.6%`); `-47.0 pts` on vector charts | `VisionBench/benchmarks/results/plan_c1_flat_confirm_ort132.json:19-24,106,152`; `frontier_capability_gaps.md:30` |
| **`ocr` (Born-Digital PDFs, `pdf_round42`)** | **98.62%** token recall, **68.21%** token precision (`33.34 s` median/page); 1st-pass recall **93.73%** | Native PDF text stream (`100%` exact on intact fonts) | `-31.79 pts` extra-token precision loss + `33.3 s/page` raster-OCR waste; `6.27%` 1st-pass small-font loss | `VisionBench/benchmarks/results/pdf_render_scale_screen.json:14-31` |
| **`ocr` (Tables: `tables=true` & `"aggressive"`)** | `tables=true` real recall **15.2%** (`7/46`, `6/7` right); `"aggressive"` real found **63.0%** (`29/46`), **48.3%** right (`14/29` pre-cls; **51.7%** `15/29` post-cls); rendered **100%** shape -> **85.4%** right (`82/96`) | Sonnet **60.0%**, Gemini **68.0%** strict exact on 25 real tables (vs local **20.0%**) | **14 rendered** (`96 -> 82`) & **6 real** (`20 -> 14`) shape-right tables lost purely to cell-text assignment; `-48 pts` real-table gap | `VisionBench/benchmarks/results/tables_round45_gate.json:140-258`; `Improvement_Plan_2026-12-18.md:67`; `frontier_capability_gaps.md:37` |
| **`query_image` (Text VQA & Overall)** | Phase 11 Run #6 overall **80.7%** (`981/1216`), **`text` 70.7%** (`241/341`); r29 **67.3%**; **`50/100` text misses already present verbatim in `ocr`** | Sonnet **84.7%**, Gemini **92.7%** on r29 | `-25.4 pts` vs Gemini on r29; half of all text-VQA misses are VLM transcription/selection errors over text `ocr` already read | `VisionBench/reports/visionbench_report_20261221_225314.json:35-42`; `VisionBench/benchmarks/results/plan1218_run6_mining.json:34-37,108-112` |
| **`spatial_relations` (`gd_sam2` Held-Out)** | Overall **83.0%** (`88/106`): `held_single` **94.9%** (`37/39`), **`held_distractor` 76.1%** (`51/67`) | — | **`-18.8 pts` drop** when distractors of the same class exist (`max(scores)` picks wrong instance); 2D occlusion false touch (`23/53`) | `VisionBench/benchmarks/results/gd_sam2_held_compare.json:3-25` |
| **`detect_objects` (Photos vs. UI/Screenshots)** | Gate 2 recall **76.1%** (bf16; `76.4%` fp32), top-box **70.9% / 72.9%**; Run #6 photos **91.5%** vs **`app/web screenshots` 40.2%** (`78/194`) & **`game UI/HUD` 55.0%** (`82/149`) | — | **`-51.3 pts` cliff** from photos (`91.5%`) to app/web UI widgets (`40.2%`) | `VisionBench/benchmarks/results/replacement_gate2_confirm.json:33-42`; `detect_top_box.json:4-9`; `visionbench_report_20261221_225314.json:84,89`; `plan1218_ui_detect_mining.json:3-18` |
| **`query_image(structured_analysis=true)`** | Probe-only Round 10 (`n=299`): **44.8%** catch (`69/154`), **84.1%** clean specificity (`122/145`, AUC `0.728`); E2E clean specificity **66.7%–76.6%**; C2PA recall **0%** | Sonnet **84.4%** clean spec (`59.7%` catch), Gemini **96.9%** clean spec (`50.6%` catch) | EasyOCR `< 0.20` fires false gibberish on real stylized/small photo text (`84.1% -> 66.7%` clean spec); `forensics.py` ignores C2PA JUMBF | `src/fusion_vision_mcp/data/defect_probe.json:2079-2086`; `Open_Ideas_By_Tool.md:147-151`; `frontier_capability_gaps.md:36,153,174` |

---

### 1.3 Graveyard, Blocked & Owned Approaches (Explicit Anti-Duplication Registry)

Every item below was checked against `CLAUDE.md`, `Open_Ideas_By_Tool.md`, `CV_Quality_Improvement_Plan.md` (§0 & §3), `Lagging_Tools_Improvement_Plan_2026-12-18.md`, `Improvement_Plan_2026-12-18.md`, `NEXT_GEN_IMPROVEMENT_PLAN.md`, and `Chinese_Models_Gate_Plan.md`, and is **explicitly excluded** from our proposals:

1. **Counting (`count_objects`):**
   - *Dead / Failed:* CountGD (`4/8` controls, 3x error), 2x2/3x3 tiling (`5/8` controls, 5–12x latency), visual exemplars (`neg_spotted_ball -> 31`), CIELAB interior color boundaries (striped ball `-> 7`), lower score floors `0.10–0.125` (`neg_spotted_ball -> 3–4`), SAM 3 or OWLv2 as primary counter (`"ball"`/`"rod" -> 0`), `tests/sample.jpg` flower petals (solidity `0.984`, closed), `CNT-1` LFM3 1024 image tokens (no gain), chart color-region oracle (`Chart_Counter_Plan.md`: `4/38` fixed, `44` broken), SAM2 + CLIP crop naming (`1/8` neg, `1/10` pos), SAM2 + Hu-moment shape-class Stage 0 (`9/10 -> 6/10` pos, `20.2 s`), `C-Crowd` 2-of-3 crowd display (`step3_ccrowd_gate.json:166`, `80.6%` level), rewriting `count` from `silhouette.lobes`, comparing `possibly_more`/`crowd_range` to LFM3's count instead of `detector_count`, Track C count confidence calibrator (`AUROC 0.762`, closed 2026-12-19), and **unconditional `Q1(b)` crop-all-agreeing-1-2 without hypernym/margin guards** (`q1b_crop_all_r33_screen.json:8-12,57`: sent 3 generalist present items — `fedora`, `bowl`, `airplane` — to 0, failing the `<= 1` bar).
2. **OCR & Tables (`ocr`):**
   - *Dead / Barred:* Calling a VLM on empty OCR pages (`CLAUDE.md:97`), pre-OCR `region=` cropping (`-17.1 pts`), image restorers/upscalers (`Restormer` `+0.8` at `41 s/page`, 1.5x upscale, CLAHE/Richardson-Lucy/Wiener in B2 `~+0`; Real-ESRGAN Chinese-origin), Laplacian blur gating (`36%` false sharp), `unread_regions` & `degraded_text` (`ocr_unread_degraded.json`: located only `6.4%` of missed phrases), **`OCR-1b` PP-OCRv6 medium models gated to non-empty pages + geometric stray filter** (`CV_Quality_Improvement_Plan.md:62`: `+1` net at `9.98 s > 8.0 s` cap), ink/box `block`/`group` IDs, `winocr` (`20.8%`), drop-in `docTR` (`-13 pts`), Surya 2.5 (Qwen3.5 Chinese base + OpenRAIL + `47.5%` hallucinated added lines), DePlot for charts (`30.5%` values right), **TableFormer v1** (`docling-models@2199320` in `tables_structure_stage0.py:34`: `41 vs 40`, bar `+5`), Granite-Docling 258M (`62 min` unfinished), TableReadLab port (`15 vs 15`), Track T `tables_grid.py` word-projection grid (`20/32 vs 25/32`, NO-GO 2026-12-22), re-enabling RapidOCR `Global.use_cls` (flipped `"1996" -> "9661"`).
3. **Caption, VQA, Detect, Spatial, Framing & Defect:**
   - *Barred Standing Rule (`CLAUDE.md:148,187,349`):* Prompt, tile, token-budget, or threshold sweeps on LFM2.5-VL or LFM3-VL; `cut_loop` on LFM captioners (cuts real repeating rows).
   - *Closed / Failed:* `caption` A4 second pass & `escalate to deep` (closed 2026-12-23 at `390d6dd`), R4 `vision_encoder_q8` (`CHAIR-i +1.1`, `CHAIR-s +2.0`), Gemma 4 E2B/E4B VQA (torch, llama.cpp IQ2, and ONNX E4B-q4 `-5.5 pts` vs LFM2.5 on 2026-12-22), Granite Vision 3.2/5.0, SmolVLM2 2.2B, PaliGemma 2 3B (parked), Phi-4-multimodal (no CPU ONNX), LFM3 for VQA, wider `VQA_TEXT_QUESTION` regex (`+5/-5`), routing multiple-choice VQA to `classify_image`, **Addendum §2b 1D regex date/price/percent extractor** (already owned by `Lagging_Tools_Improvement_Plan_2026-12-18.md:122`), Gate V CLIP box drop (`recall -3.4`), **`Q1(a)` Grounding DINO `contested` reorder** (`77%` absent vs `53%` present contested, `+3.5 s`, closed 2026-12-23), Track C top-box calibrator, OmniParser (AGPL), Ferret-UI (non-commercial), ShowUI/UGround (Qwen2-VL Chinese base), SAM 3 masks in `spatial_relations` (`54/106 vs 88/106`), **5 px contact tolerance in `spatial_relations`** (`CV_Quality_Improvement_Plan.md:45-53`, net `-2`, closed 2026-12-23 at `a01f4c8`), medial-axis metrics, retiring Moondream2 in `measure_framing`, DINOv2-base defect probe (`0.737 vs 0.810`), extra SD1.x training labels, MediaPipe hand/pose anatomy (`0.646 vs 0.662`), and DINOv2 fixed-grid image diff.

---

### 1.4 Phase 3 Research Matrix: Late-2026 Permissive Non-Chinese CV Ecosystem

| Model / Library (Late 2026) | Origin & Base Backbone | Exact License | Local CPU Feasibility | Audit Verdict for `FusionVisionMCP` |
| :--- | :--- | :--- | :--- | :--- |
| **Google `OWLv2`** (`google/owlv2-base-patch16-ensemble`) | Google (USA), CLIP ViT-B/16 | **Apache-2.0** | ~1.5–2.5 s CPU, ~0.6 GB | **Do not promote as primary counter/detector.** Already tested in repo history (`CLAUDE.md:315`, `"ball"`/`"rod" -> 0` boxes); weaker than SAM 3 (`76.1%` recall) on open-vocab photos. |
| **Roboflow `RF-DETR`** (`rf-detr-nano/small/medium/large`, `rf-detr-seg-*`) | Roboflow (USA), DINOv2 backbone | **Apache-2.0** (Nano–Large & Seg-Nano–XXL); *Note: Atto/Femto/Pico & XL/2XL are PML-1.0 — exclude* | ONNX CPU `< 0.4 s` (Nano/Small), `< 0.5 GB` | **Closed-vocabulary 80-class COCO detector** unless fine-tuned (deferred per rules). Not a drop-in replacement for open-vocabulary SAM 3 / Grounding DINO without fine-tuning. |
| **Google `PaliGemma 2`** (`google/paligemma2-3b-pt-448`) | Google (USA), SigLIP + Gemma 2 | **Gemma Terms** (permissive commercial, custom) | ~6–9 s CPU torch; parked in `Open_Ideas_By_Tool.md:124` | **Keep parked** unless fine-tuned; base checkpoints expect task-prefix transfers, and Gemma 4 E4B ONNX already trailed LFM2.5-VL by `-5.5 pts` on VQA. |
| **Google `Gemma 4` (`E2B` / `E4B` ONNX)** | Google (USA), Gemma 4 multimodal | **Gemma Terms** | ONNX q4 ~12 s/item, ~4.0 GB (`CLAUDE.md:188`) | **Tested 2026-12-22 & rejected for VQA** (`-5.5 pts` vs LFM2.5-VL, `59.4%` vs `64.9%`). Do not re-screen. |
| **Meta `SAM 2.1` / `SAM 3`** | Meta FAIR (USA) | **Apache-2.0** (`sam2.1`) / **SAM License** (permissive commercial, gated HF) | Shipped (`Sam2` ~3.5 s, `Sam3` bf16 ~5.5 s, `2.0 GB`) | **Already shipped.** Net-new opportunity is exploiting **SAM 2's 3-level multi-mask hierarchy (`pred_masks[0, 0, 0..2]`)** anchored on OCR spans for UI container grounding (**Proposal P6**), where SAM 2 currently discards levels 0..1 via `argmax` (`sam2.py:63`). |
| **Liquid AI `LFM2.5-VL-3B` & `LFM3-VL-2B` ONNX** | Liquid AI (USA, MIT spinout), LFM2/3 + SigLIP2 NaFlex | **LFM Open License v1.0** (permissive commercial under revenue cap; already approved & shipped) | Shipped ONNX CPU (`3.0–5.0 s`, `2.0–3.2 GB`) | **Already shipped.** Prompts/budgets frozen (`CLAUDE.md:148,349`). Net-new gains come from fixing post-LFM3 geometry/CLIP-margin bugs (**P1, P4, P7a**). |
| **AllenAI `Molmo2-O-7B`** *(strictly `-O`, NOT `Molmo2-4B/8B`)* | Ai2 / AllenAI (USA), **OLMo-3-7B** + SigLIP 2 + PixMo human points | **Apache-2.0** (code, weights & human-annotated PixMo-Count data; zero synthetic VLM distillation) | GGUF `Q4_K_M` via `llama.cpp` (`LLAMA_ARG_N_GPU_LAYERS=0`): ~4.5 GB RSS, ~6–9 s (single point list) | **Net-new Stage 0 candidate for `6+` dense point-counting (Proposal P7b).** *Critical provenance guard:* standard `Molmo2-4B/8B` use `Qwen3` (Chinese base — **barred**); **`Molmo2-O`** uses Ai2's US-built **OLMo-3** backbone and emits `(x, y)` points rather than 4-coord boxes. |
| **IBM `TableFormerV2`** (Docling late-2026) | IBM Research (USA/Zurich), 52M EfficientNetV2-S + OTSL transformer | **Apache-2.0** | ~0.5–1.2 s/table on CPU (`448x448` input, ~0.35 GB) | **Net-new Stage 0 candidate for `ocr(tables=...)` (Proposal P3b).** Distinct from `TableFormer v1` (`docling-models@2199320`, ResNet-18 TAGS, screened 2026-12-20 in `tables_structure_stage0.py:34`). |
| **Content Authenticity `c2pa-python`** | Linux Foundation / CAI / Adobe (USA) | **Apache-2.0 / MIT** | `< 5 ms` pure metadata/JUMBF parse on CPU, `< 0.02 GB` | **Net-new quick win for `forensics.py` (Proposal P8b)** closing the `0%` C2PA provenance gap (`Open_Ideas_By_Tool.md:150`). |

---

### 1.5 Per-Tool `CLAUDE.md` Rule Compliance Matrix (Proposals P1–P8)

| Proposal | Target Tool(s) | `CLAUDE.md` Standing Rules Verified | Why It Is 100% Rule-Compliant & Net-New |
| :--- | :--- | :--- | :--- |
| **P1** | `count_objects`, `query_image(verify_presence=true)`, `batch_analyze_images` | No LFM2.5/LFM3 prompt edits (`:349`); `COUNT_P2_SCORE_TRIGGER` untouched unless re-gated (`:355`); C0 18 controls + `neg_spotted_ball` first (`:310`); fresh unseen set required since r33/r40 are seen (`CV_Quality_Improvement_Plan.md:134`). | Directly resolves the exact root cause discovered on 2026-12-23 (`q1b_crop_all_r33_screen.json:8-13`): zero-margin CLIP hypernym near-ties (`fedora` vs `hat`, `bowl` vs `plate`) when dropping the `+15.77 s` SAM 3 P2 gate. |
| **P2** | `ocr`, `caption`, `query_image`, `batch_analyze_images` | Text-free images stay `[]` (`:97`); no VLM on empty OCR; coordinates match `image_size` (`:519`); no upscaling/restorers (`:103`). | Operates strictly in `images._pdf_pages` (`pypdfium2` `PdfTextPage`) before rasterization loss, falling back to `PPOCREngine` whenever font encoding is corrupt or uncovered page ink exists. |
| **P3** | `ocr(tables=...)` | `tables=true` stays opt-in precision-gated (`:119`); `tables="aggressive"` keeps `TABLES_AGGRESSIVE_NOTE` (`:121`); non-PP-OCR `--ocr-languages` still skip tables (`:123`). | Stage A fixes a newly uncovered code bug in `tables.cell_text` (`:263`, single-center assignment of multi-column OCR spans that loses 14 rendered + 6 real shape-right tables). Stage B screens `TableFormerV2` (not v1). |
| **P4** | `query_image` | `lfm_vqa_prompt` & `VQA_TEXT_QUESTION` untouched (`:181,187`); `vqa_confidence` receives raw VLM probs (`:204`); does **not** duplicate Addendum §2b's 1D regex extractor. | Post-generation `textmatch` spelling snap + 2D `(x, y)` `geometry.placement` span grounding over already-computed `ocr_readings`, fixing single-char VLM typos (`50/100` text misses already in `ocr`). |
| **P5** | `spatial_relations`, `query_image(check_consistency=true)` | Keeps Grounding DINO + SAM2 (`:382`); `geometry.relation` untouched (no 5 px dilation `:385`); `DptHybrid` masked to SAM2 foreground pixels so box-background bleed (`DEPTH_NOTE`, `:414`) cannot corrupt depth. | Fixes `locate_related`'s (`analysis.py:446`) greedy single-box `max(scores)` blind spot (`94.9% -> 76.1%` on `held_distractor`) and flags 2.5D foreground-over-background false touch without altering 2D `relation`. |
| **P6** | `detect_objects` | Default `detect_objects` path untouched (`replacement_gate2.py` parity preserved, `:277-285`); opt-in `ui_grounding=True`; permissive non-Chinese models only (`Sam2` + `PPOCREngine` + `HeronLayout`). | Targets the `40.2%` UI/screenshot recall cliff (`plan1218_ui_detect_mining.json`) via OCR-anchored SAM 2 multi-hierarchy (`0..2`) container masks instead of AGPL OmniParser or Qwen-based ShowUI. |
| **P7** | `count_objects` | LFM3 prompts/tokens untouched (`:349`); `lfm3_boxes` replay fixture re-gated (`:350`); `Molmo2-O` uses US **OLMo-3** (not Qwen3 `Molmo2-8B`), CPU `LLAMA_ARG_N_GPU_LAYERS=0` (`:490`). | Fixes scoreless box-order group-swallowing in `lfm3_boxes.py:90-92` / `geometry.py:819-858` and tests 2D point-counting (`Molmo2-O`) to bypass 4-coordinate box occlusion on `6+` crowds (`44.4%` flat, `47.6%` photo). |
| **P8** | `query_image(structured_analysis=true, check_consistency=true)` | `Dinov2Large` + `defect_probe.json` weights untouched (`:222`); EasyOCR kept for `< 0.20` check (`:115`) with PP-OCRv6 + `pyspellchecker` cross-veto; `_vqa_cross_check` omits rather than guesses (`:192`). | Cuts false EasyOCR gibberish anomalies that drag clean specificity from `84.1%` to `66.7%`, adds `c2pa-python` JUMBF verification, and brings `count_image` to parity with `count_objects`. |

---

## 2. Top 8 Ranked High-Impact CV Quality Proposals

---

### Proposal P1 (Rank 1): Hypernym-Subsumption & Probability-Margin Guarded Universal 1–2 Photo Crop Arbitration

#### 1. Target Failure Mode & Exact Call Sites
- **Failure Mode:** On photos where `count_objects` reaches a Grounding DINO count of `1` or `2` and `count_agreement.agree` is `True`, `_agreeing_trigger` (`src/fusion_vision_mcp/analysis.py:970-993`) loads and runs **SAM 3** whenever `gd_max >= COUNT_P2_SCORE_TRIGGER` (`0.55`, `src/fusion_vision_mcp/constants.py:163`), paying **`+15.77 s` median latency** (`wave1_p2_gate.json:37`) and letting **`27.1%` of look-alike absent objects on r40** (`52/192`) and **`36.8%` on r33** (`32/87`) slip through whenever SAM 3 also boxes the look-alike! On 2026-12-23, `q1b_crop_all_screen.py` tested removing `_agreeing_trigger` unconditionally (`q1b_crop_all_screen.json:56-62`): r40 absent-zero jumped **`72.9% -> 91.7%` (`+18.8 pts`)** while median trigger latency dropped **`15.77 s -> 2.19 s`**, **but** `q1b_crop_all_r33_screen.json:8-13,57` failed its present-item guard (`3` present items sent to `0` vs bar `<= 1`). Inspection of `analysis.py:1037-1041` reveals the exact bug: `dropped = bool(probs[0] < max(probs[1], probs[2]))` drops an agreeing high-score box on a **zero-margin (`0.0001`) CLIP softmax near-tie** even when LFM3's `"NO: <alt>"` names a **hypernym, synonym, or sibling container** of `object_name` (the 3 r33 casualties were `"fedora"` denied as `"hat"`, `"bowl"` denied as `"dish/plate"`, and `"airplane"` denied as `"jet/aircraft"`).
- **Exact Call Sites (Every Caller, Consumer & Hook):**
  - Hook definitions: `src/fusion_vision_mcp/analysis.py:970` (`_agreeing_trigger`), `src/fusion_vision_mcp/analysis.py:996` (`crop_check`), `src/fusion_vision_mcp/analysis.py:1040` (`dropped = bool(probs[0] < max(probs[1], probs[2]))`), `src/fusion_vision_mcp/constants.py:150` (`COUNT_CROP_CHECK_CLIP_PROMPTS`), `src/fusion_vision_mcp/constants.py:163` (`COUNT_P2_SCORE_TRIGGER`).
  - Pipeline orchestrators: `src/fusion_vision_mcp/analysis.py:1068` (`finish_count` -> calls `crop_check` at `:1113`), `src/fusion_vision_mcp/analysis.py:1124` (`count_report` -> calls `finish_count` at `:1136`).
  - Tool & cross-tool consumers:
    1. `src/fusion_vision_mcp/tools/detection.py:600` (`count_objects` -> calls `count_report`).
    2. `src/fusion_vision_mcp/analysis.py:2039` (`_dispatch` `"count"` -> calls `count_report`, invoked by `batch_analyze_images` at `src/fusion_vision_mcp/tools/vqa.py:445`).
    3. `src/fusion_vision_mcp/analysis.py:2169` (`verify_presence` -> calls `finish_count`, invoked by `query_image(verify_presence=true)` at `src/fusion_vision_mcp/tools/vqa.py:311`). *(Note: `verify_presence` currently passes default `agreement=False, box_count=False` to `finish_count`; aligning `count_image` / `verify_presence` is tracked in P8c.)*

#### 2. Verified Baseline Metric
- **Fresh Look-Alike Round 40 (`C:\AI\Projects\VisionBench\benchmarks\results\wave1_p2_gate.json:3-37`):** Shipped P2 absent-zero **`72.9%`** (`140/192`), present 1–2 exact **`92.4%`** (`109/118`, `1` sent to `0`), median extra latency **`+15.77 s`**.
- **Generalist Round 33 (`C:\AI\Projects\VisionBench\benchmarks\results\wave_a_r33_p2_rerun.json:5-16`):** Shipped P2 overall exact **`64.5%`** (`149/231`), absent-zero **`63.2%`** (`55/87`, vs Gemini `93.1%` in `frontier_capability_gaps.md:29`), present exact **`65.3%`** (`94/144`).
- **Seen-Set Unconditional Crop-All Screen (`VisionBench\benchmarks\results\q1b_crop_all_screen.json:56-62` & `q1b_crop_all_r33_screen.json:8-13,57`):** r40 absent-zero **`91.7%`** (`176/192`) at **`2.19 s`** median, but r33 generalist present items sent to zero = **`3`** (`r33_0028` `"fedora"`, `r33_0179` `"bowl"`, `r33_0193` `"airplane"`).

#### 3. Proposed CV Technique / Custom Code
Replace the expensive `+15.77 s` SAM 3 `_agreeing_trigger` gate with **Universal 1–2 Crop Arbitration** protected by two deterministic linguistic + probabilistic guards in `crop_check` (`src/fusion_vision_mcp/analysis.py:996`) — leaving `COUNT_CROP_CHECK_TEMPLATE` and LFM3 weights 100% untouched:
1. **Bidirectional Head-Noun & WordNet Hypernym/Synonym Veto (`_is_compatible_label(object_name, alt)`):** Before invoking CLIP, normalize both `object_name` and LFM3's `alt` (`"NO: <alt>"`). If either shares a head noun (`"jet airplane"` vs `"airplane"`), or `alt` is an ancestor hypernym or synset synonym of `object_name` in a bundled, zero-network static WordNet closure table (`data/wordnet_isa.json`, generated offline from Princeton WordNet 3.1, BSD-style license — e.g., `fedora -> hat -> headwear`, ` airplane <-> jet / aircraft`, `husky -> dog`), veto the denial (`dropped = False`, `veto_reason = "compatible_hypernym_or_synonym"`). Look-alike sibling negatives (`llama` vs `alpaca`, `tumbler` vs `wine glass`, `muffin` vs `cupcake`) are **co-hyponyms**, NOT ancestors, so they still proceed to CLIP!
2. **Calibrated CLIP Drop Margin on High-Score Agreeing Counts:** When `agree is True` and `gd_max >= COUNT_P2_SCORE_TRIGGER` (`0.55`, i.e., Grounding DINO and LFM2.5 both agreed on the count with strong detector confidence), require CLIP's alternative probability to beat `probs[0]` by a strict margin `CLIP_AGREE_DROP_MARGIN = 0.12` (`max(probs[1], probs[2]) - probs[0] >= 0.12`) rather than `0.0001`. Disputed counts (`agree is False`) or low-score counts (`gd_max < 0.55`) retain the existing `0.0` margin so C3/low-score P2 recall on hard look-alikes is preserved.

#### 4. Falsifying Experiment
- **Important Data-Hygiene Rule:** Both `r40` and `r33` were already used to inspect `Q1(b)` on 2026-12-23 (`CV_Quality_Improvement_Plan.md:134`), so `r40 + r33` may only be used as a **sanity check** (verifying the 3 generalist casualties `fedora`/`bowl`/`airplane` drop to `0` sent-to-zero while `r40` absent-zero stays `>= 88%`), followed immediately by a **fresh unseen Round 48 confirm gate** (`n >= 150` generalist + `n >= 150` look-alike absent photo queries, rules committed before inference) + all **18 C0 counting controls** (`neg_spotted_ball` run first).
- **Falsification Condition (Drop Immediately If):**
  1. Any of the 18 C0 controls regresses (`neg_spotted_ball` must stay `1`), OR
  2. On fresh unseen Round 48, generalist present `1–2` counts sent to `0` exceeds **`1` item** (`> 1.0%`), OR
  3. Look-alike absent-zero gain over shipped P2 is **`< +8.0 pts`** (paired 10,000-resample bootstrap 95% CI lower bound `<= +3.0 pts`), OR
  4. Median latency on agreeing `1–2` photo counts is not reduced by at least **`5.0 s`** vs shipped P2.

#### 5. License & Constraint Check
- **Models & Data:** Reuses shipped `LiquidAI/LFM3-VL-2B-ONNX` (LFM Open License v1.0, US) + `laion/CLIP-ViT-H-14` (MIT, LAION/OpenCLIP) + offline static Princeton WordNet 3.1 noun hypernym map (WordNet BSD-like permissive license, Princeton University, USA; ~180 KB JSON, zero runtime `nltk` dependency).
- **CPU & Memory Budget:** Eliminates loading `Sam3` (`2.0 GB`, `+15.77 s`) on agreeing `1–2` photo counts; LFM3-VL-2B is **already warm in RAM** from C1 (`lfm3_box_count` runs 4 lines earlier at `analysis.py:1106`), so 256-token `crop_check_reply` + CLIP takes **`~2.2 s` CPU** and **`0.0 GB` incremental peak RSS**.

#### 6. Proof-of-Concept Snippet
```python
# src/fusion_vision_mcp/analysis.py — inside crop_check() replacing _agreeing_trigger + zero-margin tie
CLIP_AGREE_DROP_MARGIN: Final[float] = 0.12

def _is_hypernym_or_synonym(asked: str, denied_alt: str, isa_map: Mapping[str, frozenset[str]]) -> bool:
    a = asked.strip().lower()
    b = denied_alt.strip().lower()
    if not a or not b or a == b:
        return True
    # Head-noun containment (e.g., "fedora hat" -> "hat", "commercial airplane" -> "airplane")
    a_head, b_head = a.split()[-1], b.split()[-1]
    if a_head == b_head:
        return True
    # Static Princeton WordNet 3.1 synset + ancestor-hypernym closure (co-hyponyms like llama/alpaca are False)
    return b in isa_map.get(a, ()) or b_head in isa_map.get(a_head, ())

# Inside crop_check (src/fusion_vision_mcp/analysis.py:1009-1044):
held = result.get("detector_boxes")
scores = held.get("scores") if isinstance(held, dict) else result.get("scores")
gd_max = round(max((float(s) for s in (scores or ())), default=0.0), 4)
why = {"trigger": "agreeing_all" if agree else "disputed", "gd_max": gd_max}
margin_req = CLIP_AGREE_DROP_MARGIN if (agree and gd_max >= COUNT_P2_SCORE_TRIGGER) else 0.0
# Per cropped box after LFM3 replies "NO: <alt>":
if denied:
    if _is_hypernym_or_synonym(object_name, alt, _wordnet_isa()):
        rec.update(other=alt, veto="compatible_hypernym_or_synonym", dropped=False)
    else:
        prompts = [p.format(name=object_name, alt=alt) for p in COUNT_CROP_CHECK_CLIP_PROMPTS]
        probs = app.aesthetic.zero_shot([crop], prompts)[0]
        margin = float(max(probs[1], probs[2]) - probs[0])
        dropped = margin > margin_req
        rec.update(other=alt, clip_margin=round(margin, 4), required_margin=margin_req)
```

---

### Proposal P2 (Rank 2): Integrity-Gated Native Born-Digital PDF Vector Text & Word-Box Extraction (`pypdfium2` `PdfTextPage`)

#### 1. Target Failure Mode & Exact Call Sites
- **Failure Mode:** `_pdf_pages` (`src/fusion_vision_mcp/images.py:123-133`) unconditionally rasterizes every PDF page at `scale=1` (**72 dpi**) into an RGB bitmap and discards the PDF's embedded vector text stream (`PdfTextPage`). Downstream, `ocr_pages` (`src/fusion_vision_mcp/analysis.py:1420`) runs 3–4 full neural passes per page (column-split PP-OCRv6 + unsharp-mask PP-OCRv6 + LFM2.5-VL-3B ONNX full-page transcription). On `pdf_round42` (`pdf_render_scale_screen.json:14-31`), rasterizing at 72 dpi blurs small body/footnote glyphs (`6.27%` of words missed on first pass — the exact reading `caption` and `query_image` consume!), while LFM2.5-VL's recovery pass inflates extra/paraphrased tokens so full `ocr` precision drops to **`68.21%`** at **`33.34 s` median per page** (`8.29 GB` RSS). Raising raster scale to `scale=2` (144 dpi) gained `+4.52 pts` first-pass recall (`93.73% -> 98.25%`) because tiny fonts became legible, proving 72 dpi rasterization itself is the bottleneck on born-digital PDFs.
- **Exact Call Sites (Every Caller, Consumer & Hook):**
  - PDF ingestion source: `src/fusion_vision_mcp/images.py:123` (`_pdf_pages`) -> `src/fusion_vision_mcp/images.py:136` (`get_images`, invokes `_pdf_pages` at `:145`).
  - OCR & Table consumers of `get_images`:
    1. `src/fusion_vision_mcp/tools/text.py:146-155` (`ocr` -> `get_images` -> `ocr_pages` at `:147` and `read_tables` at `:154`).
    2. `src/fusion_vision_mcp/tools/text.py:293-305` (`caption` -> `get_images` -> `caption_parts_with_regions` at `src/fusion_vision_mcp/analysis.py:1852`, which calls `_ocr_first_reading` / `ocr_pages`).
    3. `src/fusion_vision_mcp/tools/vqa.py:222-225` (`query_image` -> `get_images` -> `text_question_readings` at `src/fusion_vision_mcp/analysis.py:1686`, calling `ocr_pages` at `:1691`, plus `_vqa_cross_check` calling `ocr_pages` at `analysis.py:386`).
    4. `src/fusion_vision_mcp/tools/vqa.py:443-450` (`batch_analyze_images` -> `get_images` -> `_dispatch` `"ocr"` at `src/fusion_vision_mcp/analysis.py:1994`, `"caption"` at `:1991`, `"query"` at `:2015`).
    5. `src/fusion_vision_mcp/tables.py:306` (`read_tables` -> `_ppocr_df` at `:215` using `app.ocr_engine.readtext(image)`).

#### 2. Verified Baseline Metric
- **Born-Digital & Mixed PDF Benchmark (`C:\AI\Projects\VisionBench\benchmarks\results\pdf_render_scale_screen.json:2-31`, `pdf_round42`, 31 PDFs / 58 pages):**
  - Shipped `scale=1` (72 dpi) `first_reading` (used by `caption` & `query_image` text routing): **`93.73%`** recall, **`79.48%`** precision, **`1.06 s`** median/page.
  - Shipped `scale=1` (72 dpi) `full_ocr` (`ocr` default with unsharp + `lfm_read`): **`98.62%`** recall, **`68.21%`** token precision, **`33.34 s`** median/page (`52.66 s` p90, `8.29 GB` RSS).

#### 3. Proposed CV Technique / Custom Code
Attach validated native PDF vector text spans (`image.info["pdf_native_spans"]`) inside `_pdf_pages` (`src/fusion_vision_mcp/images.py:123`) using **`pypdfium2`'s `page.get_textpage()`** (already installed in `pyproject.toml:34`), while keeping the rendered PIL `Image` at identical `[width, height]` pixel dimensions so downstream coordinate contracts (`image_size`, `bboxes_norm`) never shift by a single pixel:
1. **Coordinate Mapping:** Convert PDF bottom-left user-space points `(left, bottom, right, top)` from `textpage.get_rect(i)` / word-segmented `get_charbox(i)` into top-left pixel coordinates `[x1, y1, x2, y2]` (`x_px = x_pt * scale`, `y_px = (page_h_pt - y_pt) * scale`), sorted with `layout.column_boxes` reading order.
2. **Three-Gate Anti-Corruption & Hybrid-Page Guard (Falls Back to `PPOCREngine` Whenever Any Gate Fails):**
   - *Gate A (Font / ToUnicode Integrity):* Reject native stream if `>= 1.0%` of non-whitespace codepoints are `U+FFFD` (`\ufffd`), Private Use Area (`\uE000-\uF8FF`), `U+0000`, or ASCII C0 control characters (catches broken/subset `ToUnicode` CMaps).
   - *Gate B (Uncovered-Ink Hybrid/Scanned Check):* Compute `layout._ink_mask(image)` (`src/fusion_vision_mcp/layout.py:45`), mask out dilated native word boxes (`+4 px`) and large non-text photo/figure boxes (`HeronLayout` or connected-component aspect guard), and **require uncovered dark fine-stroke ink `< 15%` of total fine ink**. This guarantees scanned PDFs (0 native chars, high ink -> fallback to PP-OCRv6), hybrid PDFs (native header + scanned body/stamp -> fallback or union with PP-OCRv6 on uncovered regions), and **truly blank PDFs** (0 native chars, 0 ink -> return `[]` immediately without calling LFM, honoring `CLAUDE.md:97`!).
   - *Gate C (Embedded Raster Text Check):* If the page contains embedded raster `FPDF_PAGEOBJ_IMAGE` objects covering `>= 20%` of page area that carry no overlapping `PdfTextPage` spans, run a single fast `PPOCREngine.readtext` pass (`1.0 s`, skipping unsharp + 25 s `lfm_read` unless `PPOCREngine` finds non-native spans) and merge unique spans.

#### 4. Falsifying Experiment
- **Benchmark Run:** Evaluate on `pdf_round42` (`58` pages) **plus** a dedicated 30-PDF adversarial slice (`10` broken-`ToUnicode`/CID-font PDFs, `10` hybrid native-header + scanned-table/figure-label PDFs, `10` blank/vector-diagram-only PDFs).
- **Falsification Condition (Drop Immediately If):**
  1. Any blank/diagram-only text-free PDF page returns non-empty text (`0/10` false-positive bar per `CLAUDE.md:97`), OR
  2. Token recall on `pdf_round42` drops below shipped `98.62%` by more than `0.3 pts` (or misses embedded figure labels on hybrid pages), OR
  3. Token precision on `pdf_round42` fails to improve by at least **`+15.0 pts`** (from `68.21%` to `>= 83.2%`) or median/page latency fails to drop below **`3.0 s`** (from `33.34 s`).

#### 5. License & Constraint Check
- **Dependencies:** **Zero new packages** — uses `pypdfium2>=4.30` already pinned in `pyproject.toml:34` (Apache-2.0 / BSD-3-Clause, Google PDFium C++ engine, USA) and `numpy` (`pyproject.toml:29`).
- **CPU & Memory Budget:** `< 15 ms` per page on CPU, `0.0 GB` model RAM (avoids loading `3.2 GB` LFM2.5-VL ONNX on pure born-digital PDFs, cutting `ocr` latency on born-digital pages by **~20x–100x**).

#### 6. Proof-of-Concept Snippet
```python
# src/fusion_vision_mcp/images.py — native word-span extraction inside _pdf_pages()
import unicodedata

def _extract_pdf_native_spans(page: Any, scale: float = 1.0) -> list[dict[str, Any]] | None:
    _, page_h = page.get_size()
    tp = page.get_textpage()
    full_text = tp.get_text_bounded() or ""
    non_ws = [ch for ch in full_text if not ch.isspace()]
    if not non_ws:
        return []  # Caller checks _ink_mask: 0 ink -> blank []; >0 ink -> scanned PDF fallback
    bad = sum(
        1 for ch in non_ws
        if ch == "\ufffd" or "\ue000" <= ch <= "\uf8ff" or unicodedata.category(ch).startswith("C")
    )
    if bad / len(non_ws) >= 0.01:
        return None  # Corrupt ToUnicode CMap -> fall back to PP-OCRv6
    spans: list[dict[str, Any]] = []
    for idx in range(tp.count_rects()):
        l, b, r, t = tp.get_rect(idx)
        txt = (tp.get_text_bounded(left=l, bottom=b, right=r, top=t) or "").strip()
        if txt:
            box = [round(l * scale, 1), round((page_h - t) * scale, 1), round(r * scale, 1), round((page_h - b) * scale, 1)]
            spans.append({"text": txt, "box": box, "confidence": 1.0, "source": "pdfium_native"})
    return spans
```

---

### Proposal P3 (Rank 3): Multi-Column OCR Span Token Splitting in `tables.cell_text` + IBM `TableFormerV2` (Apache-2.0) Structure Screen

#### 1. Target Failure Mode & Exact Call Sites
- **Failure Mode (Newly Exposed in Code Audit):** Look at `tables_round45_gate.json:140-258`: in `tables="aggressive"` (`H1`), `HeronLayout` + `TATRStructure` got **100.0% of rendered table shapes (`S_all`: `96/96`) right**, yet only **`85.4%` (`82/96`) passed cell accuracy** (`booktabs` and `hlines_zebra` collapsed from **`100.0%` shape right to `62.5%` right**!). On real tables `R` (`n=46`), `H1` got **`20` table shapes right**, yet only **`14`** passed cell accuracy (`15` after `use_cls=False`) — losing **14 rendered and 5–6 real shape-right tables** after the grid geometry was already solved! Tracing `src/fusion_vision_mcp/tables.py:263-276` (`cell_text`) reveals why:
  - `PPOCREngine` frequently groups horizontally adjacent cell values in borderless/horizontal-rule-only rows (`booktabs`, `hlines_zebra`, financial tables) into a **single wide horizontal OCR span** (e.g., `"Q1 2026   142.5   +8.3%"`).
  - `cell_text` (`tables.py:265-272`) computes **only the single midpoint `(cx, cy)`** of each OCR word box and assigns the **entire multi-column string** to whichever single cell contains `(cx, cy)`, leaving the neighboring cells blank (`""`) and failing the `>= 90%` exact-cell bar!
  - Second, on real tables where `HeronLayout` finds `63.0%` (`29/46`) of tables, `TATRStructure` (`microsoft/table-transformer-structure-recognition`, 2022 ResNet-18) gets only `20/29` (`69.0%`) shapes right due to spanned headers and dense unruled columns. (Note: `TableFormer v1` `docling-models@2199320` was screened in `tables_structure_stage0.py:34` and scored `41 vs 40`; **IBM `TableFormerV2`**, released in late 2026 with a 52M EfficientNetV2-S backbone + OTSL cell decoder, has **not** been screened.)
- **Exact Call Sites (Every Caller, Consumer & Hook):**
  - Bug & structure hooks: `src/fusion_vision_mcp/tables.py:215` (`_ppocr_df`), `src/fusion_vision_mcp/tables.py:263` (`cell_text`), `src/fusion_vision_mcp/tables.py:279` (`table_report`), `src/fusion_vision_mcp/tables.py:296` (`aggressive_tables`), `src/fusion_vision_mcp/tables.py:306` (`read_tables`), `src/fusion_vision_mcp/tables.py:169` (`HeronLayout.table_boxes`).
  - Tool caller: `src/fusion_vision_mcp/tools/text.py:154` (`ocr(..., tables=True | "aggressive")` -> `read_tables`).

#### 2. Verified Baseline Metric
- **Tables Round 44 (`VisionBench\benchmarks\results\tables_round44_gate.json:4-11`):** `tables=true` (`img2table` + TATR agreement) rendered `81.2%` (`78/96`), real found `15.2%` (`7/46`, `6/7` right = `85.7%` precision), negatives `0/108`.
- **Tables Round 45 (`VisionBench\benchmarks\results\tables_round45_gate.json:140-258`) & Post-`use_cls=False` Re-Check (`Future_Ideas\archive\Improvement_Plan_2026-12-18.md:67`):** `tables="aggressive"` (`H1`) rendered **`100.0%` shape (`96/96`) -> `85.4%` right (`82/96`)** (`booktabs` `100% -> 62.5%`, `hlines_zebra` `100% -> 62.5%`); real `R` found **`63.0%` (`29/46`)**, **`20/29` (`69.0%`) shapes right**, **`14/29` (`48.3%`) right pre-`use_cls=False` / `15/29` (`51.7%`) right post-`use_cls=False`**; negatives `1/108` (`0.9%`). Frontier strict exact on 25 real tables: local `20.0%` (`5/25`) vs Sonnet `60.0%`, Gemini `68.0%` (`frontier_capability_gaps.md:37`).

#### 3. Proposed CV Technique / Library / Custom Code
Two decoupled, independently gated stages:
1. **Stage A (Zero-Model Surgical Fix in `tables.cell_text`, `src/fusion_vision_mcp/tables.py:263`):** Before midpoint assignment, detect any OCR span `(wx1, wy1, wx2, wy2, text)` whose vertical center `cy` falls in a table row `(ry1 <= cy <= ry2)` and whose horizontal extent `[wx1, wx2]` overlaps **2 or more distinct non-merged column cells** in that row (each overlapped cell covering `>= 18%` of a whitespace-delimited token's width or `>= 12 px` inside `[wx1, wx2]`). Project the grayscale crop `image.crop((wx1, wy1, wx2, wy2))` vertically (`layout._ink_mask`) to locate inter-word whitespace valleys `[tx1, tx2]` for each whitespace-split token (falling back to character-width-proportional `[tx1, tx2]` if ink valleys are bridged by underlines), and assign each sub-token by its own sub-box center `((tx1 + tx2) / 2, cy)`. Merged cells (`colspan > 1`, identical `(x1, y1, x2, y2)` across `grid[r][c]`) naturally share the same `box_key`, so legitimate multi-word phrases inside a merged header cell are **never** split!
2. **Stage B (Stage 0 Screen of IBM `TableFormerV2` Behind `HeronLayout.table_boxes`):** Screen **IBM `TableFormerV2`** (Apache-2.0, ~52M EfficientNetV2-S + OTSL 5-token grammar, `448x448` CPU inference) on `HeronLayout.table_boxes` crops (`tables.py:169`), feeding its predicted OTSL grid + cell boxes into the Stage-A-fixed `cell_text`.

#### 4. Falsifying Experiment
- **Stage A Quick Test (< 30 min):** Replay `tables_round45_gate.py` (using cached Heron + TATR boxes or live `read_tables`) and `tests/tables_replay.json` with **only** the `cell_text` multi-column span splitter active.
  - *Falsification Condition (Stage A):* Drop if rendered `S_all` right does not jump from **`85.4%` to `>= 92.0%`** (specifically fixing `booktabs` / `hlines_zebra` above `80%`), OR if real `R` right-of-returned does not improve by **`>= +3` tables** (`15/29 -> >= 18/29`, `>= 62%`) with **zero regressions** on `bordered` (`16/16`) and `1/108` negative-page rate unchanged.
- **Stage B Screen (`tables_structure_stage0.py` protocol):** Screen `TableFormerV2` against `TATRStructure` on the 66 Stage 0 tables (`20` synthetic + `46` real) first, then confirm on a **fresh unseen Round 48 table set** (`n >= 40` real tables + `80` no-table negatives).
  - *Falsification Condition (Stage B):* Drop `TableFormerV2` if it fails to beat Stage-A-fixed `TATRStructure` by **`>= +5` real tables** (`tables_structure_stage0.py` pre-registered bar) or exceeds `4.0 s` median CPU per table.

#### 5. License & Constraint Check
- **Stage A:** Pure Python + `numpy` (`0` new deps, `< 1 ms` CPU, `0.0 GB` RAM).
- **Stage B (`TableFormerV2`):** **Apache-2.0**, IBM Research (USA / Switzerland, non-Chinese), ~52M params (~0.21 GB fp32 / ~0.35 GB runtime RSS, `~0.6–1.2 s` per table crop on CPU). Respects `TABLES_ENGINE_NOTE` (`constants.py:540`) and keeps `tables=true` / `tables="aggressive"` opt-in contracts intact.

#### 6. Proof-of-Concept Snippet
```python
# src/fusion_vision_mcp/tables.py — multi-column OCR span splitter before cell_text() midpoint assignment
def _split_multicolumn_words(
    words: Sequence[tuple[float, float, float, float, str]],
    grid: Sequence[Sequence[Sequence[int] | None]],
) -> list[tuple[float, float, float, float, str]]:
    unique_cells = {tuple(box) for row in grid for box in row if box is not None}
    expanded: list[tuple[float, float, float, float, str]] = []
    for x1, y1, x2, y2, text in words:
        tokens = text.split()
        w = x2 - x1
        cy = (y1 + y2) / 2.0
        if len(tokens) < 2 or w <= 12.0:
            expanded.append((x1, y1, x2, y2, text))
            continue
        # Count distinct non-merged cell boxes in this row horizontally overlapped by [x1, x2]
        hit_cells = [
            cb for cb in unique_cells
            if cb[1] <= cy <= cb[3] and (min(x2, cb[2]) - max(x1, cb[0])) >= 12.0
        ]
        if len(hit_cells) < 2:
            expanded.append((x1, y1, x2, y2, text))
            continue
        # Character-proportional token sub-boxes (refined by _ink_mask vertical valleys when image is passed)
        total_chars = sum(len(t) for t in tokens) + (len(tokens) - 1)
        cursor = 0
        for tok in tokens:
            tx1 = x1 + (cursor / total_chars) * w
            tx2 = x1 + ((cursor + len(tok)) / total_chars) * w
            expanded.append((tx1, y1, tx2, y2, tok))
            cursor += len(tok) + 1
    return expanded
```

---

### Proposal P4 (Rank 4): Post-VQA Verbatim OCR Span Alignment (`textmatch`) & 2D Frame-Quadrant Span Grounding (Zero Prompt Change)

#### 1. Target Failure Mode & Exact Call Sites
- **Failure Mode:** `query_image` (`src/fusion_vision_mcp/tools/vqa.py:37`) scores **`70.7%` on text questions** (`241/341` in Phase 11 Run #6, `visionbench_report_20261221_225314.json:38`; `67.3%` on fresh r29 vs Gemini `92.7%` in `frontier_capability_gaps.md:33`). Mining of Run #6's 100 text misses (`plan1218_run6_mining.json:34-37,108-112`) proves **`50 of the 100 missed answers (`50.0%`) are ALREADY present verbatim in `ocr`'s output!** Inspecting those 50 misses reveals two distinct bugs that **neither** touch `lfm_vqa_prompt` (barred by `CLAUDE.md:187`) **nor** overlap `Lagging_Tools_Improvement_Plan_2026-12-18.md` Addendum §2b's 1D regex date/price extractor:
  1. **Single-Character VLM Transcription Corruptions on Proper Nouns & Foreign Strings:** Even when `ocr_readings` feeds the exact PP-OCRv6 text into `lfm_vqa_prompt` (`src/fusion_vision_mcp/analysis.py:1670`), the 3B q4 language decoder re-generates the answer token-by-token and introduces 1–2 character hallucinations: `"Meta AI"` becomes `"O Meta Al"` (`plan1218_run6_mining.json:426`), `"Convento de Regina Celi"` becomes `"Convento de Regia Celi"` (`:492`), `"Wikipedia es una página web."` becomes `"Wikipedia en una página web."` (`:556`), `"FusionVisionMCP"` becomes `"FusionVisionMP"`. Remarkably, `caption(verify_text=true)` **already solves this exact problem** using `src/fusion_vision_mcp/textmatch.py:109` (`should_correct`), yet `query_image` discards `readings[i]["text_regions"]` right after prompt construction!
  2. **2D Spatial-Region Loss in 1D Prompt Serialization:** `lfm_vqa_prompt` (`analysis.py:1670-1683`) strips all `[x1, y1, x2, y2]` bounding boxes from `readings[i]["text_regions"]`, flattening `"top-left badge"`, `"bottom-right watermark"`, or `"text under the title"` into an unlocated plain-text blob. When two short strings exist on screen, LFM2.5 picks the wrong one or guesses.
- **Exact Call Sites (Every Caller, Consumer & Hook):**
  - VQA OCR routing & inference hooks: `src/fusion_vision_mcp/analysis.py:1670` (`lfm_vqa_prompt`), `src/fusion_vision_mcp/analysis.py:1686` (`text_question_readings`), `src/fusion_vision_mcp/analysis.py:1697` (`vqa_answers`).
  - Existing reusable modules: `src/fusion_vision_mcp/textmatch.py:109` (`should_correct`), `src/fusion_vision_mcp/geometry.py:682` (`placement`).
  - Tool & batch callers:
    1. `src/fusion_vision_mcp/tools/vqa.py:225-242` (`query_image` -> `text_question_readings` at `:225`, `vqa_answers` at `:228`, `_answer_confidence` at `:240`).
    2. `src/fusion_vision_mcp/analysis.py:2015-2021` (`_dispatch` `"query"` -> `vqa_answers` at `:2019`, called by `batch_analyze_images` at `src/fusion_vision_mcp/tools/vqa.py:445`; note `_dispatch` `"query"` currently passes `ocr_readings=None`, though `vqa_answers` computes `text_question_readings` internally at `analysis.py:1717`).

#### 2. Verified Baseline Metric
- **Phase 11 Run #6 (`C:\AI\Projects\VisionBench\reports\visionbench_report_20261221_225314.json:35-42` & `VisionBench\benchmarks\results\plan1218_run6_mining.json:34-37,108-112`):** `query_image` overall **`80.7%`** (`981/1216`), `text` category **`70.7%`** (`241/341`), **`50/100` misses (`50.0%`)** already present in `ocr`.
- **Fresh Round 29 & Round 34 (`frontier_capability_gaps.md:33` & `VisionBench\benchmarks\results\x1_vqa_confirm_r34.json:5-18`):** r29 **`67.3%`** (`191/284`, vs Sonnet `84.7%`, Gemini `92.7%`); r34 overall **`76.6%`** (`233/304`, `other` open-ended `68.7%`).

#### 3. Proposed CV Technique / Custom Code
Add a zero-prompt-change, deterministic **Post-VQA Verbatim Span Aligner** (`align_vqa_answer_to_ocr`) applied **after** `vqa_answers` and **after** `_answer_confidence` (`tools/vqa.py:240`, so `vqa_calibrator.json` receives the exact raw LFM token probabilities it was calibrated on per `CLAUDE.md:204`):
1. **Verbatim Close-Miss Snap (`textmatch.should_correct`):** When `readings[i]` is non-empty (meaning `VQA_TEXT_QUESTION` matched and `PPOCREngine` found high-confidence spans) and the VLM answer is a short quoted value or concise phrase (`<= 80` chars, not `yes`/`no`, not pure arithmetic/count): compare the answer (and any quoted substring inside `"..."` or `'...'`) against high-confidence PP-OCRv6 `text_regions` (`confidence >= 0.85`, excluding boxless `lfm_read` lines!) using `textmatch.should_correct` (`src/fusion_vision_mcp/textmatch.py:109`, which already enforces length-ratio, edit-similarity, and digit-mismatch guards so `"Room 204"` is never "corrected" to `"Room 205"`). Also strip leading single-glyph icon artifacts (`"O Meta Al" -> "Meta AI"`) when the suffix matches a `>= 0.85`-confidence OCR span at `>= 0.88` character similarity and identical digit sequence.
2. **2D Spatial-Quadrant Candidate Filtering (`geometry.placement`):** When `question` specifies an explicit 2D frame region (`"top left"`, `"upper right"`, `"bottom"`, `"center"`, parsed into `geometry.placement`'s 3x3 grid labels at `src/fusion_vision_mcp/geometry.py:682`), filter candidate `text_regions` to that frame region and expose `ocr_region_candidates` in metadata (`answer_raw` preserved alongside `ocr_corrected: true` whenever a spelling snap fires).

#### 4. Falsifying Experiment
- **Parity & Screen Test:**
  1. Run `vqa_v8_src_parity.py` on non-text strata (`yes_no`, `count`, `color`, `spatial`): must remain **100.0% bit-identical** (aligner only runs when `readings[i]` is non-None and `question_kind` is text/other).
  2. Replay on cached Run #6 (`341` text questions) + fresh unseen text-VQA confirm set (`n >= 150` text questions across screenshots, signs, foreign-language plaques, and multi-corner labels, rules committed before run).
- **Falsification Condition (Drop Immediately If):**
  1. **More than 1 valid VLM answer (`> 0.5%`)** on the unseen confirm set is overwritten into a wrong answer by `align_vqa_answer_to_ocr` (digit-preservation invariant: any candidate differing in `[0-9]` characters from the VLM answer is strictly vetoed!), OR
  2. Net paired accuracy gain on text-VQA questions is **`< +3.0 pts`** (or paired 95% bootstrap CI crosses `0.0`), OR
  3. `vqa_confidence` calibration ECE (`x1_vqa_confirm_r34.json`) degrades.

#### 5. License & Constraint Check
- **Dependencies:** **Zero new packages** — reuses `src/fusion_vision_mcp/textmatch.py` and `src/fusion_vision_mcp/geometry.py` (`difflib` stdlib).
- **CPU & Memory Budget:** `< 0.5 ms` per question on CPU, `0.0 GB` RAM (`readings[i]` is already computed at `tools/vqa.py:225`). Leaves `lfm_vqa_prompt` 100% untouched.

#### 6. Proof-of-Concept Snippet
```python
# src/fusion_vision_mcp/analysis.py — post-VQA verbatim OCR spelling snap (zero prompt modification)
import re
from .textmatch import should_correct

_DIGITS_RE: Final[re.Pattern[str]] = re.compile(r"\d+")
_ICON_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"^[O0©®•▪▶]\s+(?=[A-Z0-9])")

def align_vqa_to_ocr_spans(answer: str, reading: dict[str, Any] | None) -> tuple[str, dict[str, str] | None]:
    if not reading or not answer or len(answer) > 80 or _polarity(answer) in ("yes", "no"):
        return answer, None
    spans = [
        r["text"].strip()
        for r in (reading.get("text_regions") or [])
        if r.get("box") is not None and float(r.get("confidence", 1.0)) >= 0.85 and len(r.get("text", "").strip()) >= 3
    ]
    if not spans:
        return answer, None
    cleaned = _ICON_PREFIX_RE.sub("", answer.strip())
    ans_digits = _DIGITS_RE.findall(cleaned)
    for candidate in (cleaned, answer.strip()):
        for ocr_txt in spans:
            if candidate == ocr_txt:
                return (ocr_txt, {"raw_answer": answer, "ocr_span": ocr_txt}) if candidate != answer else (answer, None)
            # Never alter digits (e.g. "204" vs "205"); only snap non-digit OCR typos ("Meta Al" -> "Meta AI")
            if _DIGITS_RE.findall(ocr_txt) == ans_digits and should_correct(candidate, ocr_txt):
                return ocr_txt, {"raw_answer": answer, "ocr_span": ocr_txt}
    return answer, None
```

---

### Proposal P5 (Rank 5): Score-Guarded Pairwise Instance Disambiguation in `locate_related` + Masked `DptHybrid` 2.5D Occlusion Flag

#### 1. Target Failure Mode & Exact Call Sites
- **Failure Mode:** `spatial_relations` (`src/fusion_vision_mcp/tools/detection.py:799`) agrees with human/held-out relation judgements **`94.9%` (`37/39`) on single-instance images (`held_single`)**, then **collapses by `-18.8 pts` to `76.1%` (`51/67`) when same-class distractors are present (`held_distractor`)** (`gd_sam2_held_compare.json:3-25`). Reading `locate_related` (`src/fusion_vision_mcp/analysis.py:434-465`) exposes two structural bugs:
  1. **Independent Greedy `max(scores)` Selection (`analysis.py:454`):** For each queried label (e.g., `["cup", "saucer"]` in a café scene with two cups and one saucer, or `["person", "bicycle"]` with a background pedestrian scoring `0.64` and the cyclist scoring `0.59`), `locate_related` picks `best = max(..., key=lambda i: scores[i])` **independently per label**, discarding all other high-confidence instances (`score >= 0.425`) and measuring `geometry.relation` between two unrelated objects across the room! Worse, when two queried labels are semantically overlapping (`["man", "person"]` or `["mug", "cup"]`), both labels can pick the **exact same physical box** (`box_iou >= 0.90`), reporting `relation: "contains" / "overlaps"` on an object with itself!
  2. **2D Projection False-Touch (`23/53` separate pairs in `CV_Quality_Improvement_Plan.md:50`):** A foreground object standing in front of a background wall/tree/person has adjacent or overlapping 2D SAM 2 silhouette masks (`gap_px == 0`), so 2D mask geometry reports `"touching"` or `"overlaps"` with no indication that the two masks lie on completely different depth planes.
- **Exact Call Sites (Every Caller, Consumer & Hook):**
  - Core locator & geometry hooks: `src/fusion_vision_mcp/analysis.py:434` (`locate_related`), `src/fusion_vision_mcp/analysis.py:468` (`_spatial_measurement`), `src/fusion_vision_mcp/geometry.py:567` (`relation`), `src/fusion_vision_mcp/depth.py:33` (`DptHybrid.inverse_depth`).
  - Tool & cross-check callers:
    1. `src/fusion_vision_mcp/tools/detection.py:873` (`spatial_relations` -> calls `locate_related`, then `app.segmenter.segment` at `:887` and `geometry.relation` at `:896`).
    2. `src/fusion_vision_mcp/analysis.py:377` (`_vqa_cross_check` `question.SPATIAL` -> calls `_spatial_measurement` -> `locate_related` at `:475`, invoked by `query_image(check_consistency=true)` at `src/fusion_vision_mcp/tools/vqa.py:358`).

#### 2. Verified Baseline Metric
- **Held-Out Spatial Benchmark (`C:\AI\Projects\VisionBench\benchmarks\results\gd_sam2_held_compare.json:3-25`):**
  - Overall `gd_sam2`: **`83.0%`** (`88/106`), `95% CI [74.7%, 89.0%]`, `12.66 s` mean latency.
  - `held_single`: **`94.9%`** (`37/39`).
  - `held_distractor`: **`76.1%`** (`51/67`) — **`-18.8 pts` degradation**.

#### 3. Proposed CV Technique / Custom Code
Keep Grounding DINO + SAM 2 (`CLAUDE.md:382`) and keep `geometry.relation`'s 0-px mask math untouched (`CLAUDE.md:385`), upgrading `locate_related` (`src/fusion_vision_mcp/analysis.py:434`) and `spatial_relations` (`tools/detection.py:873`):
1. **Duplicate-Instance De-Collision (`box_iou >= 0.85`):** Retain all Grounding DINO boxes per label clearing `s >= max(COUNT_BOX_THRESHOLD [0.425], 0.80 * s_best)` (up to 3 top candidates per label). When two distinct labels (`"person"`, `"cyclist"`) initially select the same physical box (`box_iou >= 0.85`), assign the shared box to the higher-scoring label and promote the other label's highest-scoring distinct candidate (if one exists above `0.425`).
2. **Multi-Instance Ambiguity Reporting & Spatial Proximity Tie-Break:** When a label has $\ge 2$ confident instances within `0.85 * s_best` (both `>= 0.425`, i.e., genuinely competing foreground instances rather than hallucinated background boxes — protecting negative controls!), evaluate candidate pairs: if `s_best` and `s_second` are within `0.08` score margin, prefer the pair with closer normalized box distance (`box_gap <= 0.15 * image_diag`), **and** emit `ambiguous_instances: true` plus `candidate_count_by_label` so callers know multiple instances of the class exist in frame.
3. **Opt-In `check_depth: bool = False` Masked 2.5D Separation Check (`DptHybrid` over SAM 2 Foreground Pixels):** Note that `DEPTH_NOTE` (`constants.py:595`) warns against **box-median** depth when background shows through a bounding box. In `spatial_relations`, we already have **exact SAM 2 boolean masks `masks[i]`** (`tools/detection.py:887`)! Computing `median(closeness[masks[i]])` strictly over eroded (`3 px`) SAM 2 interior foreground pixels completely eliminates box-background bleed and adds `depth_separation` + `likely_2d_projection_overlap: bool` (`|d_a - d_b| >= 0.30` when 2D `relation` is `"touching"` or `"overlaps"`).

#### 4. Falsifying Experiment
- **Benchmark Run:** Evaluate on `gd_sam2_held_compare.py` (`106` pairs: `39` `held_single` + `67` `held_distractor`, as a diagnostic screen) **plus** a **fresh unseen Round 48 spatial confirm set** (`n >= 80` distractor + occlusion pairs, including `"separate"` negative controls where two instances of object A exist and **neither** touches object B!).
- **Falsification Condition (Drop Immediately If):**
  1. `held_single` regresses by **more than 1 item** (`< 36/39`), OR
  2. False-touch rate on `"separate"` multi-instance negative controls increases by **`> +2.0 pts`** (proving proximity tie-breaking over-paired genuinely separate objects), OR
  3. Distractor-set agreement fails to improve by **`>= +6.0 pts`** (`76.1% -> >= 82.1%`).

#### 5. License & Constraint Check
- **Models:** Reuses shipped `GroundingDino` (Apache-2.0), `Sam2` (Apache-2.0, Meta), and (only when `check_depth=True`) `Intel/dpt-hybrid-midas` (Apache-2.0, Intel, USA).
- **CPU & Memory Budget:** Candidate retention in `locate_related` adds **`0.0 s`** extra detector calls (Grounding DINO already returns all boxes in `detected["bboxes"]`!). When a 2nd candidate box needs a SAM 2 mask decode, `Sam2` encodes the image **once** (`sam2.py:55`, sharing image embeddings across all boxes in `boxes`), adding `< 0.25 s` CPU. Opt-in `check_depth=True` adds `~1.1 s` CPU and `0.8 GB` (`MODEL_MEMORY_GB["depth"]`).

#### 6. Proof-of-Concept Snippet
```python
# src/fusion_vision_mcp/analysis.py — score-guarded candidate retention & duplicate de-collision in locate_related()
def _top_candidates(bboxes: Sequence[Sequence[float]], scores: Sequence[float]) -> list[int]:
    if not bboxes:
        return []
    if not scores:
        return [0]
    s_max = max(scores)
    floor = max(COUNT_BOX_THRESHOLD, 0.85 * s_max)
    ranked = sorted(range(len(bboxes)), key=lambda i: scores[i], reverse=True)
    return [i for i in ranked[:3] if scores[i] >= floor] or [ranked[0]]

# De-collide identical physical boxes (IoU >= 0.85) across distinct labels and tie-break near-equal scores (<= 0.08):
def _decollide_pair(cands_a: list[tuple[list[int], float]], cands_b: list[tuple[list[int], float]]) -> tuple[int, int, bool]:
    ambiguous = len(cands_a) > 1 or len(cands_b) > 1
    best_pair = (0, 0)
    best_key = (-1e9, -1e9)
    for ia, (ba, sa) in enumerate(cands_a):
        for ib, (bb, sb) in enumerate(cands_b):
            if geometry.box_iou(ba, bb) >= 0.85 and (len(cands_a) > 1 or len(cands_b) > 1):
                continue  # Same physical instance matched two overlapping labels
            # Only let proximity break ties within 0.08 combined score of (cands_a[0], cands_b[0])
            near_top = (cands_a[0][1] - sa) <= 0.08 and (cands_b[0][1] - sb) <= 0.08
            prox = -geometry.box_edge_gap(ba, bb) if near_top else -1e6
            key = (1.0 if near_top else 0.0, prox + 0.01 * (sa + sb))
            if key > best_key:
                best_key, best_pair = key, (ia, ib)
    return best_pair[0], best_pair[1], ambiguous
```

---

### Proposal P6 (Rank 6): Opt-In Text-Anchored SAM 2 Multi-Hierarchy UI Container Grounding (`detect_objects(..., ui_grounding=True)`)

#### 1. Target Failure Mode & Exact Call Sites
- **Failure Mode:** While `detect_objects` (`src/fusion_vision_mcp/tools/detection.py:127`) achieves **`91.5%` box recall on everyday photos**, Phase 11 Run #6 (`visionbench_report_20261221_225314.json:84,89`) and `plan1218_ui_detect_mining.json:3-45` reveal a **`-51.3 pt` accuracy cliff on software/web UIs**: **`40.2%` (`78/194`) on `app and web screenshots`** and **`55.0%` (`82/149`) on `game UI and HUD`** (`43.2%` first-box accuracy on UI screenshots). Inspecting the missed queries in `plan1218_ui_detect_mining.json:25-45` (`"LibreOffice card"`, `"VLC card"`, `"Edit Actions in Channel 1 window"`, `"Save button"`, `"search bar"`) shows why:
  1. `routing.classify_image_type` (`src/fusion_vision_mcp/detection_policy.py:173-196`) either sends screenshots to `Sam3` (`locate=True` overrides the flat router to `Sam3` whenever `Sam3` is available — see `detection_policy.py:182`!) or falls back to `Florence-2 <OPEN_VOCABULARY_DETECTION>`.
  2. Neither `Sam3` nor `Florence-2` reads fine 11-pt UI widget text inside its vision patch embeddings, returning `0` boxes on text-identified cards, buttons, tabs, and dialog windows.
  3. Meanwhile, `Sam2.segment` (`src/fusion_vision_mcp/sam2.py:61-65`) currently runs `multimask_output=True` (decoding **all 3 hierarchical mask levels**: sub-part/glyph `0`, widget/button container `1`, window/panel container `2`) and **throws away 2 of the 3 hierarchy levels** via `best = int(scores.argmax())` (`sam2.py:63`)!
- **Exact Call Sites (Every Caller, Consumer & Hook):**
  - Detection execution hooks: `src/fusion_vision_mcp/detection_policy.py:143` (`execute_detection`), `src/fusion_vision_mcp/tools/detection.py:80` (`_detect_one`), `src/fusion_vision_mcp/sam2.py:37` (`Sam2.segment`), `src/fusion_vision_mcp/tables.py:154` (`HeronLayout.detect`), `src/fusion_vision_mcp/ppocr_engine.py:114` (`PPOCREngine.readtext`).
  - Tool & batch callers:
    1. `src/fusion_vision_mcp/tools/detection.py:268` (`detect_objects` single `object_name` -> `_detect_one`) and `:271` (`detect_objects` multi `object_names` -> `_detect_one`).
    2. `src/fusion_vision_mcp/analysis.py:2000` (`_dispatch` `"detect"` -> `execute_detection`, invoked by `batch_analyze_images` at `src/fusion_vision_mcp/tools/vqa.py:445`).

#### 2. Verified Baseline Metric
- **Phase 11 Run #6 UI Breakdown (`VisionBench\reports\visionbench_report_20261221_225314.json:84,89` & `VisionBench\benchmarks\results\plan1218_ui_detect_mining.json:3-24`):**
  - `app and web screenshots`: **`40.2%`** recall (`78/194`), first-box precision **`43.2%`**.
  - `game UI and HUD`: **`55.0%`** recall (`82/149`).
  - Everyday natural photos (same report, line `:83`): **`91.5%`** recall.

#### 3. Proposed CV Technique / Custom Code
Add an **opt-in `ui_grounding: bool = False`** parameter on `detect_objects` (`tools/detection.py:127`, leaving default `ui_grounding=False` and `replacement_gate2.py` 100% unchanged per `CLAUDE.md:277`). When `ui_grounding=True` and `Sam3` returns `0` boxes (or `max_score < 0.25`) for a query naming a text-bearing UI element (`"<label> button|card|tab|window|dialog|panel|menu|bar|field|badge|tile"` or quoted text):
1. **OCR Anchor Lookup (`PPOCREngine.readtext`):** Parse the query into `(target_label, container_kind)` (e.g., `("VLC", "card")`, `("Edit Actions in Channel 1", "window")`). Match `target_label` tokens against `app.ocr_engine.readtext(image)` spans (fuzzy token F1 `>= 0.75`, cached across `object_names` on the same image so multi-query UI calls run OCR **once**!). If no matching text exists on screen, return `0` boxes immediately (zero hallucination on absent UI widgets!).
2. **SAM 2 3-Level Hierarchy Container Expansion (`Sam2.segment_hierarchy`):** Prompt `Sam2` (`sam2.py:55`) with the matched OCR span's center point `[(cx, cy)]` (positive point prompt) **and** a padded context box, inspecting **all 3 hierarchical mask levels `pred_masks[0, 0, 0..2]`**:
   - Filter levels to masks that **fully enclose** the OCR span (`containment >= 0.90`), have high UI rectangularity (`mask_area / bbox_area >= 0.65`), and match the requested `container_kind` scale (`button/tab/badge/field`: `1.2x–12x` text box area; `card/tile/panel`: `3x–45x`; `window/dialog`: `8x–85%` of frame).
   - Return the tightest bounding box `[x1, y1, x2, y2]` of the winning container mask with `detector: "ocr_sam2_ui"` and `anchor_text`.

#### 4. Falsifying Experiment
- **Benchmark Run:** Screen on the mined UI slice (`plan1218_ui_detect_mining.json`) and confirm on a **fresh unseen Round 48 UI Widget Grounding benchmark** (`n >= 120` present UI widget queries across desktop apps, web dashboards, settings dialogs, and game HUDs + `n >= 80` **plausible-absent UI widget controls**, e.g. asking for `"Export PDF button"` or `"Discord card"` when absent from that screen).
- **Falsification Condition (Drop Immediately If):**
  1. Plausible-absent UI widget false-positive rate exceeds **`10.0%`** (matching SAM 3's `9.0%` Gate 2 p11 absent-boxed ceiling in `replacement_gate2_confirm.json:38`), OR
  2. Recall on unseen UI/HUD queries fails to beat default `Sam3` by **`>= +15.0 pts`** (e.g., `< 55%` on app/web screenshots), OR
  3. Per-image median latency (with 3 `object_names` batched on one screenshot) exceeds **`6.5 s`** CPU.

#### 5. License & Constraint Check
- **Models:** **Zero new weights or dependencies** — composes already-shipped `PPOCREngine` (Apache-2.0) + `Sam2` (`facebook/sam2.1-hiera-large`, Apache-2.0, Meta FAIR, USA). Completely avoids AGPL (`OmniParser`), research-only (`Ferret-UI`), and Chinese Qwen2-VL bases (`ShowUI`, `UGround`).
- **CPU & Memory Budget:** `PPOCREngine` (`0.4 GB`, `~0.8 s`) + one `Sam2` image embedding (`1.8 GB`, `~3.2 s` shared across all `object_names` on the screenshot) = **`~4.0 s` total per screenshot**, peak RSS `2.2 GB` (well inside the 16 GB budget).

#### 6. Proof-of-Concept Snippet
```python
# src/fusion_vision_mcp/sam2.py — expose all 3 SAM 2 hierarchy masks for UI container grounding
def segment_container(
    self, image: Image, text_box: Sequence[float], area_mult_bounds: tuple[float, float] = (1.3, 45.0)
) -> list[int] | None:
    rgb = image.convert("RGB")
    cx, cy = (text_box[0] + text_box[2]) / 2.0, (text_box[1] + text_box[3]) / 2.0
    txt_area = max(1.0, (text_box[2] - text_box[0]) * (text_box[3] - text_box[1]))
    inputs = self.processor(images=rgb, input_points=[[[[cx, cy]]]], input_labels=[[[1]]], return_tensors="pt")
    with torch.no_grad():
        outputs = self.model(**inputs, multimask_output=True)
    masks = self.processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0][0]  # (3, H, W)
    candidates: list[tuple[float, list[int]]] = []
    for lvl in range(masks.shape[0]):
        m = (masks[lvl] > 0.0).numpy()
        ys, xs = np.nonzero(m)
        if xs.size == 0:
            continue
        bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        bbox_area = float((bx2 - bx1) * (by2 - by1))
        rectangularity = float(xs.size) / max(1.0, bbox_area)
        encloses_text = bx1 <= text_box[0] + 4 and by1 <= text_box[1] + 4 and bx2 >= text_box[2] - 4 and by2 >= text_box[3] - 4
        if encloses_text and rectangularity >= 0.65 and area_mult_bounds[0] <= (bbox_area / txt_area) <= area_mult_bounds[1]:
            candidates.append((bbox_area, [bx1, by1, bx2, by2]))
    return min(candidates, key=lambda pair: pair[0])[1] if candidates else None
```

---

### Proposal P7 (Rank 7): Scoreless Area-Ordered Dedup & Mutual-IoU Harmonization in `geometry.nested_indices` + AllenAI `Molmo2-O` (OLMo-3, Apache-2.0) Point-Counting Stage 0

#### 1. Target Failure Mode & Exact Call Sites
- **Failure Mode:** `6+` dense/crowd counting is the single largest remaining gap against frontier models across the entire repository: **`44.4%` on flat `6+`** (`plan_c1_flat_confirm_ort132.json:152`; `40.0%` on ORT 1.30 vs Gemini **`95.6%`**, a **`-51.2 pt` gap**), **`51.5%` on vector charts** (vs Gemini `98.5%`), and **`47.6%` on photo `6+`** (`wave_a_r33_p2_rerun.json:37`, vs Gemini `64.3%`). Two concrete bottlenecks drive this:
  1. **Code-Level Scoreless Box Filter Bug (`lfm3_boxes.py:90-92` + `geometry.py:766-858`):** `CNT-0` (`Open_Ideas_By_Tool.md:108`) found **8 of 33 flat counting misses** came directly from envelope/nested filter drops! Inspecting `src/fusion_vision_mcp/geometry.py:822-860` (`nested_indices`) and `src/fusion_vision_mcp/lfm3_boxes.py:90-92` reveals why:
     - `LFM3` boxes have **`scores=None`** (`lfm3_boxes.py:92` calls `nested_indices(kept)` without scores; `Florence-2 <OD>` also has `scores=None` at `detection_policy.py:112`).
     - In `nested_indices` (`geometry.py:839`), `order = list(range(len(bboxes)))` iterates in **raw emission order** when `scores is None`! If LFM3 emits a group/row box *first* that has `IoU >= 0.55` (`_NESTED_DUPLICATE_IOU`, `:813`) with a large member box, the greedy `duplicates` loop (`:840-848`) **marks the member box as a duplicate of the group box**, reducing the surviving member count inside the group from `2 -> 1` so `groups` (`:853`) **fails to drop the group box** and collapses two objects into one!
     - Furthermore, `envelope_indices` (`geometry.py:766`) permits adjacent members to have mean mutual IoU up to **`0.50`** (`_MAX_MEMBER_MUTUAL_IOU = 0.5`), whereas `nested_indices` (`geometry.py:819,856`) demands **every pair** have strict `box_iou < 0.10` (`_NESTED_GROUP_IOU = 0.1`)! Two perspective-overlapping chairs or overlapping chart bars (`IoU = 0.15`) inside a 2-object group box fail `_NESTED_GROUP_IOU = 0.10`, so the group box survives and swallows both members via `containment >= 0.85` (`:859`)!
  2. **Structural 4-Coordinate Box Wall on `6+` Crowds:** Emitting `[xmin, ymin, xmax, ymax]` JSON objects costs ~18 tokens per instance, drifts past `15–25` instances on dense scatter/bar charts and crowds, and causes heavily occluded instances' boxes to collide in NMS/containment filters. Point-emitting counters (`(x, y)` click centroids per object, ~4 tokens/instance, zero box-IoU collision) directly bypass this wall.
- **Exact Call Sites (Every Caller, Consumer & Hook):**
  - Filter definitions: `src/fusion_vision_mcp/geometry.py:769` (`envelope_indices`), `src/fusion_vision_mcp/geometry.py:822` (`nested_indices`).
  - All 5 repository callers of `envelope_indices` / `nested_indices`:
    1. `src/fusion_vision_mcp/lfm3_boxes.py:90-92` (`parse_norm_boxes`, `scores=None` <- called by `lfm3_box_count` at `src/fusion_vision_mcp/analysis.py:931`).
    2. `src/fusion_vision_mcp/analysis.py:619` (`drop_nested` <- called by `finish_count` at `src/fusion_vision_mcp/analysis.py:1091`).
    3. `src/fusion_vision_mcp/detection_policy.py:112` (`_florence_result`, `scores=None`).
    4. `src/fusion_vision_mcp/sam3.py:97` (`Sam3` post-processing, `envelope_indices`).
    5. `src/fusion_vision_mcp/grounding_dino.py:108` (`GroundingDino._envelope_indices`).

#### 2. Verified Baseline Metric
- **Flat Confirm ORT 1.32 (`VisionBench\benchmarks\results\plan_c1_flat_confirm_ort132.json:19-24,106,152`):** Overall **`78.7%`** (`236/300`), `1–5` **`84.1%`**, **`6+` `44.4%`** (`20/45`; `40.0%` on ORT 1.30), vector charts **`51.5%`** (`34/66`), absent **`88.0%`** (`44/50`).
- **Photo Confirm (`VisionBench\benchmarks\results\wave_a_r33_p2_rerun.json:37` & `plan_c1_confirm_gate_ort132.json:11-15`):** Overall **`64.5%`** (with P2; `54.1%` C1-only ORT 1.32), **`6+` `47.6%`** (`20/42`).

#### 3. Proposed CV Technique / Model / Custom Code
1. **Part A (Zero-Model Geometry Filter Fix for `scores=None`):** In `geometry.nested_indices` (`src/fusion_vision_mcp/geometry.py:822`), when `scores is None`, order `order` **smallest-area-first** (`key=lambda i: (_area(bboxes[i]), i)`) during the `0.55` duplicate pass so an outer group box can **never** claim a large inner member as its duplicate before `groups` runs, and raise 2-member `_NESTED_GROUP_IOU` from `0.10` to `0.25` (still well below `0.55` duplicate IoU, preventing adjacent perspective-overlapping pairs from failing group detection and getting swallowed by `containment >= 0.85`).
2. **Part B (Track M Stage 0 Point-Counting Screen — AllenAI `Molmo2-O-7B` Q4_K_M on CPU `llama.cpp`):** Screen **`allenai/Molmo2-O-7B`** (the **OLMo-3** US-backbone variant — **strictly excluding** `Molmo2-4B/8B` which use Chinese `Qwen3`!) quantized to `Q4_K_M` via `llama.cpp` (`LLAMA_ARG_N_GPU_LAYERS=0`, `CLAUDE.md:490`) as a dedicated **`count >= 4` / `possibly_more.upper >= 4` point counter**. `Molmo2-O` was trained directly on human-clicked **PixMo-Count / PixMo-Points** (Apache-2.0, zero synthetic GPT/Gemini distillation) to emit sorted `(x, y)` instance centroids (`points_norm` on `[0, 1000]`), completely eliminating box-containment collapse on stacked chart bars, grid icons, and occluded photo crowds.

#### 4. Falsifying Experiment
- **Part A Replay & Gate (< 1 hour):** Replay cached raw LFM3 replies from `plan_c1_flat_confirm_ort132.json` (`300` flat), `plan_c1_confirm_gate_ort132.json` (`231` photo), all **18 C0 counting controls** (`neg_spotted_ball` first!), and `tests/c1_lfm3_replay.json` (`CLAUDE.md:350`).
  - *Falsification Condition (Part A):* Drop immediately if **any** of the 18 C0 controls breaks (especially `neg_spotted_ball` or `neg_striped_ball` sub-part containment!), OR if absent-zero regresses (`< 88.0%` on r35), OR if net exact-count gain across cached replies + fresh confirm set is `< +1.5 pts`.
- **Part B Stage 0 Screen (`Molmo2-O` Point Counter):** Run CPU `llama.cpp` (`LLAMA_ARG_N_GPU_LAYERS=0`) on the 18 C0 controls (`neg_spotted_ball` first) + `n = 90` `4+` / `6+` items (`45` flat `6+` + `45` photo `6+`).
  - *Falsification Condition (Part B):* Drop `Molmo2-O` immediately if `neg_spotted_ball` points every spot (`> 1`), OR if C0 controls score `< 17/18`, OR if `6+` exact accuracy fails to beat LFM3 (`44.4%` flat / `47.6%` photo) by **`>= +15.0 pts`**, OR if CPU median latency exceeds **`12.0 s`** / `5.5 GB` RSS.

#### 5. License & Constraint Check
- **Part A:** Pure Python geometry (`0` deps, `0 ms`, `0 GB`). Note: per `CLAUDE.md:350`, `tests/test_lfm3_boxes.py` pins exact `tests/c1_lfm3_replay.json` outputs, so Part A is only merged after a fresh confirm gate passes and updates the replay fixture intentionally.
- **Part B (`allenai/Molmo2-O-7B`):** **Apache-2.0** weights, code, and human-annotated PixMo-Count dataset; **Allen Institute for AI (Ai2, Seattle, USA)**; **OLMo-3** US-built text backbone + Google **SigLIP 2** vision encoder (**100% non-Chinese**; explicitly verified distinct from `Molmo2-8B`'s Qwen3 base). CPU `Q4_K_M` via `llama.cpp` uses ~4.6 GB RSS (`<= 5.5 GB` budget).

#### 6. Proof-of-Concept Snippet
```python
# src/fusion_vision_mcp/geometry.py — smallest-first scoreless dedup & 0.25 mutual-IoU group harmonization
_NESTED_GROUP_IOU_PAIR: Final[float] = 0.25  # Was 0.10: prevented 2 perspective-overlapping members from dropping group box

def nested_indices(bboxes: Sequence[Sequence[float]], scores: Sequence[float] | None = None) -> set[int]:
    if len(bboxes) < 2:
        return set()
    areas = [_area(b) for b in bboxes]
    # Scoreless boxes (LFM3, Florence-2): visit smallest-first so an emitted-first group box cannot swallow a member as a "duplicate"
    order = (
        sorted(range(len(bboxes)), key=lambda i: -scores[i])
        if scores is not None
        else sorted(range(len(bboxes)), key=lambda i: (areas[i], i))
    )
    duplicates: set[int] = set()
    kept: list[int] = []
    for i in order:
        # Never mark a strictly smaller box (< 0.70x area) as a near-duplicate of an un-scored outer group box
        if any(
            box_iou(bboxes[i], bboxes[j]) >= _NESTED_DUPLICATE_IOU
            and (scores is not None or areas[j] <= 1.43 * areas[i])
            for j in kept
        ):
            duplicates.add(i)
        else:
            kept.append(i)
    groups: set[int] = set()
    for i in kept:
        members = [j for j in kept if j != i and areas[i] > areas[j] and containment(bboxes[j], bboxes[i]) >= _NESTED_CONTAINMENT]
        if len(members) >= 2 and all(
            box_iou(bboxes[a], bboxes[b]) < _NESTED_GROUP_IOU_PAIR for idx, a in enumerate(members) for b in members[idx + 1 :]
        ):
            groups.add(i)
    survivors = [i for i in kept if i not in groups]
    parts = {i for i in survivors if any(areas[j] > areas[i] and containment(bboxes[i], bboxes[j]) >= _NESTED_CONTAINMENT for j in survivors if j != i)}
    return duplicates | groups | parts
```

---

### Proposal P8 (Rank 8): PP-OCRv6 + Lexical Cross-Veto on EasyOCR `< 0.20` Gibberish Anomalies, `c2pa-python` Provenance Verification & `_vqa_cross_check` Count Parity

#### 1. Target Failure Mode & Exact Call Sites
- **Failure Mode (Three Coupled Verification & Forensics Leaks in `query_image`):**
  1. **False EasyOCR Gibberish Anomalies Dragging Clean Specificity from `84.1%` to `66.7%` (`tools/vqa.py:268-291`):** While the DINOv2-large defect probe alone leaves **`84.1%` of clean images unflagged** (`122/145`, `defect_probe.json:2081`), end-to-end `query_image(structured_analysis=true)` clean specificity drops to **`66.7%`–`76.6%`** (`Open_Ideas_By_Tool.md:147`, `frontier_capability_gaps.md:153,174` vs Gemini `96.9%`). Reading `src/fusion_vision_mcp/tools/vqa.py:268-291` shows why: `query_image` runs `easyocr.readtext(image)` across the *entire* image and flags **every** detection with `r["confidence"] < 0.20` as `"Generative text hallucination detected"` — with **no minimum character count, no minimum box height, no check against `PPOCREngine` (which reads angled/stylized real text far better than EasyOCR: `83.7% vs 61.2%`, `CLAUDE.md:94`), and no `pyspellchecker` dictionary veto**! Foliage textures, shirt folds, and real stylized brand logos routinely produce `< 0.20` EasyOCR fragments on clean photographs and real Midjourney/Flux text.
  2. **Zero C2PA / Content Credentials Verification (`forensics.py:112`):** `analyze_metadata_anomalies` (`src/fusion_vision_mcp/forensics.py:112`) checks legacy PNG `parameters`, EXIF `Software`, and XMP strings (`_AI_SIGNATURES`, `:16-43`), scoring **0% recall on C2PA JUMBF manifests** (`Open_Ideas_By_Tool.md:150`) embedded by GPT-4o/DALL-E 3, Adobe Firefly, Imagen 3/4, and Flux Pro APIs.
  3. **`_vqa_cross_check` Count Drift & Dead-Code Singleton `"separable": "unknown"` (`analysis.py:378-385, 1156-1166`):** When `query_image(check_consistency=true)` detects a low-confidence count answer, `_vqa_cross_check` (`analysis.py:379`) calls `count_image` (`analysis.py:1156`) and stamps the output `"tool": "count_objects"` (`:381`). Yet `count_image` **skips C1 (`lfm3_box_count`), C2 (`count_agreement`), C3/P2 (`crop_check`), and `_add_silhouette`**, returning pre-C1 tallies (`44.6%` photo / `62.0%` flat accuracy instead of `64.5%` / `78.7%`) and causing `_separability(result)` (`:384`) to return `"unknown"` on every singleton count (`count == 1`).
- **Exact Call Sites (Every Caller, Consumer & Hook):**
  - Gibberish & forensics hooks: `src/fusion_vision_mcp/tools/vqa.py:257` (`analyze_metadata_anomalies`), `src/fusion_vision_mcp/tools/vqa.py:268-291` (EasyOCR `< 0.20` loop), `src/fusion_vision_mcp/forensics.py:112` (`analyze_metadata_anomalies`), `src/fusion_vision_mcp/inspection.py:194` (`defect_status`).
  - Cross-check count hooks: `src/fusion_vision_mcp/tools/vqa.py:358` (`_vqa_cross_check`), `src/fusion_vision_mcp/analysis.py:351` (`_vqa_cross_check` -> calls `count_image` at `:379`), `src/fusion_vision_mcp/analysis.py:1156` (`count_image`).

#### 2. Verified Baseline Metric
- **Defect Probe Round 10 (`src/fusion_vision_mcp/data/defect_probe.json:2079-2086`):** Probe-only `44.8%` catch (`69/154`), **`84.1%` clean specificity** (`122/145`), AUC `0.728` (unseen-94 AUC `0.810`).
- **End-to-End `structured_analysis` (`Open_Ideas_By_Tool.md:147-151` & `frontier_capability_gaps.md:36,153,174`):** Clean specificity **`66.7%`** on Round 10 subset (`24/36`) / **`76.6%`** across Rounds 8+10+11 (`n=150`); C2PA JUMBF manifest detection **`0%`**.
- **Pre-C1 vs. Shipped `count_objects` (`plan_c1_confirm_gate_ort132.json:11-15`, `wave_a_r33_p2_rerun.json:5`, `plan_c1_flat_confirm_ort132.json:19-24`):** `count_image` runs at **`44.6%` photo / `62.0%` flat** vs `count_objects` **`64.5%` photo / `78.7%` flat** (`-19.9` and `-16.7 pts` internal tool inconsistency!).

#### 3. Proposed CV Technique / Library / Custom Code
1. **Part A (PP-OCRv6 + `pyspellchecker` Cross-Veto on EasyOCR `< 0.20` Gibberish in `tools/vqa.py:268-291`):**
   - Ignore micro-noise EasyOCR boxes (`min(w, h) < 12 px` or `< 2` alphanumeric characters).
   - When at least one EasyOCR `< 0.20` candidate remains, run `app.ocr_engine.readtext(image)` (`PPOCREngine`, `< 0.8 s`) once: **veto** any EasyOCR `< 0.20` anomaly that either (i) overlaps (`box_iou >= 0.25` or `containment >= 0.50`) a `PPOCREngine` span (`confidence >= 0.75`) whose alphabetic tokens (`len >= 3`) are known words in `SpellChecker` (`pyspellchecker>=0.8`, **already installed in `pyproject.toml:36`**!), OR (ii) overlaps **zero** `PPOCREngine` ink/text boxes and has `confidence < 0.08` on non-text texture (checked via `layout._ink_mask` bimodal stroke contrast). Real AI gibberish (`"S0PFFEE"`, `"M1KKE"` with crisp glyph ink, low EasyOCR score, and unknown out-of-vocabulary spelling in PP-OCRv6) still fires!
2. **Part B (`c2pa-python` JUMBF Content Credentials Verification in `forensics.py:112`):**
   - Add `c2pa-python` (Apache-2.0 / MIT, Content Authenticity Initiative) inside `analyze_metadata_anomalies(image, src_path=...)` (`forensics.py:112`; pass `src` when `src` is a local file path so raw JUMBF APP11/UUID boxes stripped by PIL RGB conversion are read directly from disk!). Flag `c2pa.actions` / `digitalSourceType` assertions matching `trainedAlgorithmicMedia` or `compositeWithTrainedAlgorithmicMedia`, while leaving camera-signed `digitalCapture` C2PA manifests **clean** (preventing false positives on Leica/Sony/Pixel C2PA camera photos!).
3. **Part C (`count_image` -> `count_report` Parity in `analysis.py:1156`):**
   - Route `count_image` (`analysis.py:1156`) through `count_report` (`analysis.py:1124`) so `query_image(check_consistency=true)`'s `"tool": "count_objects"` cross-check reports the **exact same count** as `count_objects` (`64.5%` / `78.7%` instead of `44.6%` / `62.0%`), and omit `"separable"` when `silhouette` was not run rather than emitting dead-code `"unknown"`.

#### 4. Falsifying Experiment
- **Benchmark Runs:**
  1. Replay `ai_defect_e2e.py` (Rounds 8+10+11, `n=150`) + `100` clean real-world street/signage/foliage photographs + `40` C2PA-signed files (`20` DALL-E 3 / Firefly / Imagen `trainedAlgorithmicMedia` + `20` C2PA camera-capture `digitalCapture` negatives).
  2. Replay `query_image(check_consistency=true)` on Rounds 29/31/32 count questions (`CLAUDE.md:193`).
- **Falsification Condition (Drop Immediately If):**
  1. End-to-end clean specificity on `ai_defect_e2e.py` + clean street-sign photos fails to rise by **`>= +7.0 pts`** (toward the probe's `84.1%` ceiling), OR defective-text sensitivity drops by **`> 2.0 pts`**, OR
  2. Any camera-signed `digitalCapture` C2PA photo (`0/20` bar) is falsely flagged as generative AI, OR
  3. Low-confidence VQA count cross-check accuracy on Rounds 29/31/32 fails to improve over pre-C1 `count_image`.

#### 5. License & Constraint Check
- **Dependencies:** `pyspellchecker>=0.8` (MIT, **already in `pyproject.toml:36`**), `PPOCREngine` (Apache-2.0, already shipped), and optional `c2pa-python` (**Apache-2.0 / MIT**, Content Authenticity Initiative / Linux Foundation, USA; degrades gracefully if not installed, matching `ocr-specialist` extra pattern).
- **CPU & Memory Budget:** `PPOCREngine` cross-veto runs **only** when EasyOCR emits a `< 0.20` box (`~0.7 s` CPU, `0.4 GB`); `c2pa.Reader.from_file` takes `< 5 ms` CPU and `< 20 MB` RAM.

#### 6. Proof-of-Concept Snippet
```python
# src/fusion_vision_mcp/tools/vqa.py — PP-OCRv6 + pyspellchecker cross-veto on EasyOCR < 0.20 false gibberish
from spellchecker import SpellChecker
from .. import geometry

_SPELL = SpellChecker()

def _is_false_gibberish(easy_hit: dict[str, Any], ppocr_spans: Sequence[dict[str, Any]]) -> bool:
    txt = str(easy_hit.get("text") or "").strip()
    alnum = [c for c in txt if c.isalnum()]
    bx = [float(v) for v in easy_hit["box"]]
    if len(alnum) < 2 or min(bx[2] - bx[0], bx[3] - bx[1]) < 12.0:
        return True  # Micro-texture noise, not a readable gibberish word
    for sp in ppocr_spans:
        if float(sp.get("confidence", 0.0)) < 0.75 or not sp.get("box"):
            continue
        if geometry.containment(bx, sp["box"]) >= 0.45 or geometry.box_iou(bx, sp["box"]) >= 0.25:
            words = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", sp["text"])]
            if words and not _SPELL.unknown(words):
                return True  # PP-OCRv6 read valid dictionary words at high confidence here
    return False
```

---

## 3. Tune / Confirm Evaluation Plan & Baseline Discrepancy Audit

### 3.1 Baseline Discrepancies Uncovered Between Code/Docstrings and Results Files

During Phase 2 mandatory results-file verification, **six concrete discrepancies** were identified between current source constants/docstrings/roadmaps and actual benchmark JSON files. Any evaluation script MUST score against the **true live baseline**, not stale docstring quotes:

| # | Location in Source / Docs | Quoted Figure in Code / Docstring | Actual Verified Results-File Figure | Root Cause of Discrepancy |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `src/fusion_vision_mcp/constants.py:92-94`, `src/fusion_vision_mcp/tools/detection.py:404-406`, `Future_Ideas/Open_Ideas_By_Tool.md:107`, `frontier_capability_gaps.md:30` | C1 photos r33 `44.6% -> 55.4%` (`+10.8`), flat r35 `62.0% -> 78.0%` (`+16.0`), flat `6+` **`40.0%`** | ORT 1.32 photos r33 **`44.6% -> 54.1%`** (`+9.5`, MAE `0.896`), flat r35 **`62.0% -> 78.7%`** (`+16.7`, MAE `0.957`), **flat `6+` `44.4%`** (`20/45`) (`plan_c1_confirm_gate_ort132.json:11-15`, `plan_c1_flat_confirm_ort132.json:19-24,152`) | `pyproject.toml:30` upgraded to `onnxruntime>=1.32` (2026-12-16), shifting 101/231 photo & 95/202 flat LFM3 replies (`CLAUDE.md:347`). Also, `COUNT_RELIABILITY_LFM3` (`constants.py:778`) and `COUNT_AGREEMENT_FUSED` (`constants.py:801`) were never recomputed on the ORT 1.32 replies. |
| **2** | `src/fusion_vision_mcp/constants.py:521-535` (`TABLES_AGGRESSIVE_NOTE`), `src/fusion_vision_mcp/tools/text.py:78-84` | `tables="aggressive"` real tables returned right: `14 of 29` (**`48.3%`** / `"48%"`) | **`15 of 29` (`51.7%`)** post-`Global.use_cls=False` (`Improvement_Plan_2026-12-18.md:67`), plus `+40 / -1` cell hits (`4,699 -> 4,738`) in `ocr_cls_confirm.json:5-11` | `tables_round45_gate.json:246` ran before `Global.use_cls: False` shipped engine-wide in `ppocr_engine.py:79`; `TABLES_AGGRESSIVE_NOTE` still quotes the pre-fix `14/29`. |
| **3** | `src/fusion_vision_mcp/geometry.py:766` vs. `src/fusion_vision_mcp/geometry.py:819` | Both documented as dropping "group boxes enclosing 2+ distinct members" | `envelope_indices` uses `_MAX_MEMBER_MUTUAL_IOU = 0.50` (mean IoU, `len >= 3` only), while `nested_indices` uses `_NESTED_GROUP_IOU = 0.10` (strict pairwise max, `len >= 2`) + raw emission order when `scores=None` | Divergent constants introduced across separate counting iterations, causing 2-member groups with `0.10 <= IoU < 0.50` (and emitted-first scoreless group boxes) to survive and swallow members (**P7a**). |
| **4** | `src/fusion_vision_mcp/analysis.py:381-385` vs. `src/fusion_vision_mcp/analysis.py:1156-1166` | `_vqa_cross_check` emits `{"tool": "count_objects", "count": ..., "separable": ...}` | `count_image` runs pre-C1/C3/P2 detector+LFM (`44.6%` r33 / `62.0%` r35 vs `64.5%` / `78.7%`) and never runs `_add_silhouette`, making `separable` always `"unknown"` on `count == 1` | `count_image` was frozen before C1/C3/P2 shipped (`analysis.py:1158`), creating a `-19.9 pt` gap between `count_objects` and `query_image`'s `"count_objects"` cross-check (**P8c**). |
| **5** | `src/fusion_vision_mcp/constants.py:825-828` (`COUNT_PRESENCE_NOTE`), `tools/detection.py:428-430` | Quotes `"69% of absent objects that resemble something visible"` counted non-zero | Shipped C1+C3+P2 counts look-alike absent non-zero **`27.1%`** on fresh r40 (`72.9%` zeroed, `wave1_p2_gate.json:5`) and **`36.8%`** on r33 (`63.2%` zeroed, `wave_a_r33_p2_rerun.json:13`) | `tools/detection.py:429` added *"before LFM3's boxes and the crop check"*, but `COUNT_PRESENCE_NOTE` (`constants.py:825`, returned in every JSON payload) omits that qualifier, overstating live false-presence by `~2.5x`. |
| **6** | `src/fusion_vision_mcp/tools/detection.py:201-235` vs. benchmark reports | Multiple recall & absent-boxed numbers appear across docs (`84.3%`, `76.1%`, `65.3%`; `21.0%`, `9.0%`, `9.5%`) | All three are accurate **on different denominators**: presence recall `84.3%` / `21.0%` (`absent_c4.json:118-126`); COCO+p11 photo instance recall `76.4%` fp32 / `76.1%` bf16 & `9.0%` absent (`replacement_gate2_confirm.json:33-42`); mixed 400-image Run #6 (with UI/charts) `65.3%` recall & `9.5%` absent (`visionbench_report_20261221_225314.json:24-27`) | Denominator shift (photo-only Gate 2 vs. UI-heavy Phase 11 Run #6); **P6** must score UI recall separately from `replacement_gate2.py` photo recall so denominators are never conflated. |

---

### 3.2 Strict Tune / Confirm Evaluation Protocol (Anti-Overfitting Rules)

Every proposal in `FusionVisionMCP` is evaluated inside `C:\AI\Projects\VisionBench` under pre-registered gate scripts committed **before** any confirm inference runs (`CLAUDE.md:455-525`):

1. **Strict Seen (Tune) vs. Unseen (Confirm) Split Hygiene:**
   - **Contaminated / Seen Sets (Screen & Regression Guard ONLY — NEVER used to claim confirm passage):**
     - Phase 11 Run #6 (`400` images, `1,216` VQA items), `r26`, `r27`, `r31`, `r32`, `r33` (seen for `Q1(b)` on 2026-12-23!), `r35` (seen for C1/CNT-0), `r38`, `r40` (seen for `Q1(b)` on 2026-12-23!), `tables_round44`, `tables_round45` (valid for Stage A bug-fix regression check, followed by unseen Round 48 confirm), `pdf_round42` (screen + unseen PDF confirm), `gd_sam2_held_compare` (`106` pairs: screen + unseen spatial confirm), and Defect Rounds 7–11 (`ai_defect_e2e.py`).
   - **Fresh Unseen Confirm Sets (`Round 48` splits built in `VisionBench` before running):**
     - Thresholds, margins (e.g., `CLIP_AGREE_DROP_MARGIN = 0.12` in P1, `0.25` mutual IoU in P7a, `0.85` OCR confidence in P4), and candidate selection rules are **frozen on the seen tune split** and committed to git (`rules commit SHA` recorded in output JSON) **before** touching the unseen Round 48 confirm split. One confirm run decides; **no post-confirm threshold nudging** (`CLAUDE.md:505`).
2. **Statistical Decision Bars:**
   - **Paired 10,000-Resample Bootstrap 95% Confidence Intervals** (`seed=20261223`) on per-image / per-query accuracy deltas: confirm passes only when the **lower bound of the 95% CI is strictly `> 0.0`** AND the point delta clears the proposal's pre-registered minimum effect size.
   - **Reliability Numbers Quoted in Tool Output (`constants.py`):** Must meet the repository's **Wilson 95% lower-bound / cell `n >= 20` rule**; recompute `COUNT_RELIABILITY_LFM3` and `COUNT_AGREEMENT_FUSED` on ORT 1.32 confirm rows in the same pass.
3. **Mandatory Invariant & Control Gates (Must Pass 100% Before Any Confirm Run):**
   - **Counting (P1, P7, P8c):** Run the **18 C0 synthetic + real controls** (`plan_c0_controls.py`), running **`neg_spotted_ball` first** (`count == 1` mandatory).
   - **OCR & PDFs (P2, P3):** Text-free negative images and blank/diagram-only PDFs must stay **`0` characters (`[]`)**; `tables` on `108` non-table document/photo negatives must stay **`<= 1/108` (`< 1.0%`)**.
   - **Runtime & Import Invariants (All Proposals):**
     - `.\.venv\Scripts\python.exe -c "import sys, fusion_vision_mcp; assert 'torch' not in sys.modules"` passes.
     - `ruff check`, `ruff format --check`, `mypy src`, and full `pytest` (`40`-item ship parity + replay fixtures) pass.
     - Any CPU `llama.cpp` benchmark (`Molmo2-O` in P7b) runs with `LLAMA_ARG_N_GPU_LAYERS=0` and records median/p90 wall-clock seconds and peak RSS against `MODEL_MEMORY_GB`.
   - **Documentation Sync (`CLAUDE.md:520`):** Any shipped change updates the tool docstring, `constants.py` reliability basis, `manifest.json`, and `README.md` simultaneously.

---

## 4. Execution Roadmap

### Tier 1 — Quick Wins (`< 1 hour` implementation each; Zero New Model Weights; Immediate Accuracy / Precision Payoff)

| Order | Proposal | Files Touched (When Implemented) | Expected Quality / Latency Delta | CPU / RAM Cost |
| :---: | :--- | :--- | :--- | :--- |
| **1.1** | **P3 (Stage A):** Multi-column OCR span token splitter in `tables.cell_text` | `src/fusion_vision_mcp/tables.py` (`cell_text`, `:263`), `tests/test_tables.py` | Recovers shape-correct borderless/booktabs tables (`85.4% -> >= 92%` rendered, `+3` to `+5` real tables right) | `< 1 ms` CPU, `0.0 GB` RAM |
| **1.2** | **P4:** Post-VQA verbatim OCR span alignment (`textmatch`) & icon-prefix strip | `src/fusion_vision_mcp/analysis.py`, `src/fusion_vision_mcp/tools/vqa.py` (`:242`), `tests/test_vqa.py` | Fixes single-char VLM transcription typos on proper nouns/foreign strings (`+3` to `+7 pts` on text VQA; `0` prompt changes) | `< 0.5 ms` CPU, `0.0 GB` RAM |
| **1.3** | **P8 (Parts A & C):** PP-OCRv6 + `pyspellchecker` cross-veto on EasyOCR `< 0.20` gibberish + `count_image` -> `count_report` parity | `src/fusion_vision_mcp/tools/vqa.py` (`:268-291`), `src/fusion_vision_mcp/analysis.py` (`:379, 1156`) | Lifts E2E `structured_analysis` clean specificity (`66.7% -> ~82%`) and closes `-19.9 pt` VQA count cross-check drift | `~0.7 s` CPU only when `< 0.20` box fires; `0.0 GB` new models |
| **1.4** | **Section 3.1 Metadata Hygiene:** Sync ORT 1.32 C1 figures/reliability tables, post-`use_cls` `15/29` table note, and `COUNT_PRESENCE_NOTE` | `src/fusion_vision_mcp/constants.py` (`:92, 530, 778, 801, 825`), `src/fusion_vision_mcp/tools/detection.py` (`:404`) | Eliminates stale pre-ORT-1.32 and pre-P2 reliability quotes in every MCP payload | `0 ms`, `0.0 GB` |

---

### Tier 2 — High-Leverage Quality Refactors (`Half-day` implementation + fresh VisionBench confirm gate each)

| Order | Proposal | Files Touched (When Implemented) | Expected Quality / Latency Delta | CPU / RAM Cost |
| :---: | :--- | :--- | :--- | :--- |
| **2.1** | **P1:** Hypernym-subsumption & CLIP-margin (`0.12`) guarded universal 1–2 photo crop arbitration | `src/fusion_vision_mcp/analysis.py` (`crop_check`, `:996`), `src/fusion_vision_mcp/data/wordnet_isa.json`, `VisionBench` Round 48 gate | Look-alike absent-zero **`72.9% -> ~90%`** (`+17 pts`), generalist present sent-to-zero `<= 1`, agreeing 1–2 latency **`15.77 s -> ~2.2 s`** | **`-13.5 s` CPU saved**, **`-2.0 GB`** (skips `Sam3` load) |
| **2.2** | **P2:** Integrity-gated native born-digital PDF vector text & word-box extraction (`pypdfium2` `PdfTextPage`) | `src/fusion_vision_mcp/images.py` (`_pdf_pages`, `:123`), `src/fusion_vision_mcp/analysis.py` (`ocr_pages`, `:1420`) | Born-digital PDF token precision **`68.2% -> >96%`**, 1st-pass small-font recall **`93.7% -> >99%`**, latency **`33.3 s -> <0.2 s/page`** | **`-33 s/page` CPU saved**, **`-3.2 GB`** (skips LFM load on native PDFs) |
| **2.3** | **P5:** Score-guarded pairwise instance disambiguation in `locate_related` + opt-in masked `DptHybrid` 2.5D separation | `src/fusion_vision_mcp/analysis.py` (`locate_related`, `:434`), `src/fusion_vision_mcp/tools/detection.py` (`spatial_relations`, `:799`) | Closes `-18.8 pt` distractor drop (`76.1% -> >= 84%`) and flags 2D projection false-touch via foreground-masked depth | `< 0.25 s` default (`+1.1 s` when `check_depth=True`) |
| **2.4** | **P6:** Opt-in text-anchored SAM 2 3-level hierarchy UI container grounding (`ui_grounding=True`) | `src/fusion_vision_mcp/sam2.py` (`:37`), `src/fusion_vision_mcp/tools/detection.py` (`_detect_one`, `:80`, `detect_objects`, `:127`) | Lifts app/web UI widget grounding from **`40.2%` to `>= 60%`** with `< 10%` absent-widget false positives; zero default-path risk | `~4.0 s` per screenshot (batched across queries), `2.2 GB` RSS |
| **2.5** | **P7 (Part A) & P8 (Part B):** Scoreless smallest-first `nested_indices` + `0.25` mutual-IoU harmonization, and `c2pa-python` JUMBF provenance | `src/fusion_vision_mcp/geometry.py` (`:819-858`), `tests/c1_lfm3_replay.json` (after confirm), `src/fusion_vision_mcp/forensics.py` (`:112`) | Recovers scoreless LFM3/Florence-2 group-swallowed counts + lifts C2PA AI manifest detection from `0%` to `~100%` on intact JUMBF | `< 5 ms` CPU, `< 0.02 GB` RAM |

---

### Tier 3 — Experimental Research (`Multi-day` Stage 0 + held-out VisionBench gates; New Permissive Non-Chinese Model Screens)

| Order | Proposal | Target Bottleneck | Stage 0 & Confirm Scope | CPU / RAM Budget |
| :---: | :--- | :--- | :--- | :--- |
| **3.1** | **P7 (Part B):** AllenAI **`Molmo2-O-7B`** (`OLMo-3` US base, Apache-2.0, `Q4_K_M` CPU `llama.cpp`) 2D point-counting specialist for `4+` / `6+` scenes | Flat `6+` (`44.4%` vs Gemini `95.6%`), vector charts (`51.5%` vs `98.5%`), photo `6+` (`47.6%`) | 1. Verify GGUF vision+point projector export with `LLAMA_ARG_N_GPU_LAYERS=0`.<br>2. Run 18 C0 controls (`neg_spotted_ball` first).<br>3. Screen on `90` `6+` items; if `>= +15 pts` and `<= 12 s` CPU, run unseen Round 48 confirm gate and register in `MODEL_MEMORY_GB`. | `~6–9 s` CPU (point list only), `~4.6 GB` RSS (`<= 5.5 GB` cap) |
| **3.2** | **P3 (Stage B):** IBM **`TableFormerV2`** (52M EfficientNetV2-S + OTSL, Apache-2.0) structure recognizer behind `HeronLayout.table_boxes` | Real-world complex/unruled table structure (`69.0%` shape accuracy on Heron-found tables; `20.0%` strict exact vs Gemini `68.0%`) | 1. Run `VisionBench/benchmarks/tables_structure_stage0.py` (`66` tables) comparing `TableFormerV2` + Stage-A `cell_text` against `TATRStructure` + Stage-A `cell_text`.<br>2. If `>= +5` real tables and `<= 4.0 s`/table CPU, confirm on unseen Round 48 real-table + `108` no-table negative gate. | `~0.6–1.2 s` CPU per table crop, `~0.35 GB` RSS |
