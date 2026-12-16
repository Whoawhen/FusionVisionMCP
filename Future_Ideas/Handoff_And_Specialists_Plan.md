# Hand-off and specialists plan (Dec 2026 review)

Status (2026-12-16): **proposed, nothing built or run.** Five decisions wait for the user (section 10). Written after
the Lagging_Tools plan closed with no candidate in hand for any 🔻 row. Merged the same day with a second review of the
full record (formerly `Review_And_Improvement_Plan_2026-12-16.md`), which endorsed this structure. That review's
additions are its two adjustments (X1's separation screen, Wave A before any screen budget), the library review in
section 7, img2table as the first table rung, the OCR-reader details and the "not in this plan" list.

Sources: [frontier_capability_gaps.md](frontier_capability_gaps.md), [Open_Ideas_By_Tool.md](Open_Ideas_By_Tool.md),
the status table in [archive/Lagging_Tools_Improvement_Plan.md](archive/Lagging_Tools_Improvement_Plan.md),
[docs/history.md](../docs/history.md), [archive/Speed_And_Memory_Plan.md](archive/Speed_And_Memory_Plan.md), plus a code
search of `src/`.

## 1. Bottom line

Every 🔻 row has hit the wall described in [Open_Ideas_By_Tool.md](Open_Ideas_By_Tool.md): **code-only work no longer
moves it, and no candidate model is in hand.** Another round of prompt, threshold, tile or preprocessing screens would
repeat the ~20 failures recorded on 2026-12-07. This plan makes three changes:

1. **Change what "closing the gap" means for judgement tasks.** The caller is already a frontier model. Make each weak
   tool say per answer when it is unsure, and hand the caller a small crop to look at. Score each tool on accuracy and
   on how much it escalates, not on raw par alone. Cached frontier answers already exist for the r29, r33/r35 and r22
   sets, so this can be screened **without new images**.
2. **Make model intake a standing process.** Nearly every large gain came from a model swap, so a swap should not have
   to wait for a big plan to start.
3. **Use specialist models for the gaps that are "Missing" or tied to one kind of image.** Charts, tables and image
   diff are where frontier models lead most, and each has a small non-Chinese specialist to try.

**Measure before building.** The gap sizes are partly stale (the photo-count row predates P2; the last full phase 11
run was 2026-10-21), so Wave A's re-measures run before any screen budget is spent: some rows may shrink on their own
and move effort from `count_objects` to `ocr`.

## 2. Where the weak tools stand

| Tool / row | Now | Frontier (measured unless noted) | Gap | What blocks it (from history) |
|---|---|---|---|---|
| `query_image` | 84.6% (grader v2, r29 240) | Sonnet 5.5 91.3% | **−6.7** | The answering model. Count −20, object −16, false premise −15, text −11. VQA-1 to VQA-5 and ROUND34 failed; no CPU candidate passed Stage 0 |
| `count_objects`, flat | 78.0% (r35) | Sonnet 95.7% | **−17.7** | Flat 6+ 40.0 vs 88.9; vector charts 51.5 vs 94.1. LFM3 at 1024 tokens, colour regions and geometry oracles all failed |
| `count_objects`, photos | ~62.8% (r33 replay, **before P2, stale**) | Sonnet 72.3% | ~−9.5 | Absent look-alikes, narrowed by C3 and P2 |
| `ocr`, photos | 78.6% (r22 confirm) | Sonnet 85.7% | **−7.1** | Small text (brands, keys, signs). Zoom, region and medium-model arms failed |
| `ocr`, heavy blur | 62.2% | Sonnet 84.4%, Opus 96.2% (**different subsets**) | **−22 to −34** | Restormer and 12 classical arms all ≈ +0 |
| `caption` | 73.2% | label ceiling 77.1% (**L**) | ≈ −4 | Near par; A4 never run |
| Defect probe | 44.8% / 84.1% (r10) | mixed | par, mixed | Specificity; more labels made it worse |
| **Missing:** tables, charts→data, UI elements, image diff, depth, handwriting | none | frontier does all of these | very large | Candidates barred (RapidOCR table, Depth Anything), AGPL (OmniParser), or a failed screen (pixel diff) |

At or ahead of frontier: `spatial_relations` (contact +7-17, and no frontier model returns masks or distances),
`dense_region_caption` (box recall +4-14), `detect_objects` (recall, absent and top box all par after SAM 3),
`classify_image` (98.5% vs `query_image`'s 77.5%), `measure_framing`, `score_aesthetics` (par).

## 3. What has worked and what has not

| Worked (shipped, confirmed on fresh data) | Did not work (failed or dropped) |
|---|---|
| **A better model in the slot:** LFM2.5 caption +6.2, LFM2.5 VQA +12, SAM 3 detect (absent boxed 70% → 9%), LFM3 count boxes +10.8 / +16.0, DINOv2 probe AUC +0.07 | **Getting more out of the same weak model:** prompts (CAP-2, Q3, GS −2.4), more tiles (VQA-2, `O_deep`), more tokens (CNT-1), longer output (gains came from length only), "think first" (ROUND34 truncation) |
| **Checking with a second, independent model:** `verify_objects` (unboxed noun invented 93% vs 7%), C3 / P2 crop checks (+19.5 / +17.2), `verify_presence` (false yes 17.6 → 6.9%), presence check on Wh questions | **Pixel heuristics where a model is needed:** layout zoning from ink and then from OCR boxes (both failed the owner's look), chart marks by colour (oracle: 4 fixed / 44 broken), pixel diff (compression reads as edits), Laplacian blur flag (36% false "sharp"), background-blur ratio |
| **Routing to a specialist:** `classify_image` (98.5% vs 77.5%), `region=` caption (+12.5), consistency routed to a measurement | **Restoring before reading:** Restormer (+0.8 at ~41 s a page), CLAHE, RL, Wiener, sharpened `Visible text` line (+1.2 but over the time limit) |
| **Adding verbatim tool output:** `Visible text` line (+7.7, then +11.9), `lfm_read` in `ocr` (+11, +10 on blur), OT0 (+5.2) | **Putting one tool's output into another model's prompt:** OCR text into VQA (Q1, `lfm_read` in VQA −1.1), a count hint (−0.4), numbered boxes (−42.6) |
| **Saying how reliable each output is:** `kind_reliability`, `count_agreement`, `trust`, all from the Tool_Assertions plan | **Small or quantised general VLMs:** Gemma 3/4, Granite 3.2/5.0, SmolVLM2, PaliGemma mix, MolmoE, Ministral, LFM3 in several slots |
| **Speed (2026-12-16):** SAM 3 bf16 (peak 6.4 → 3.3 GB), LFM3 without memory patterns and at 12 threads, the LFM2.5 encode cache (repeat asks x0.59) | **Speed:** cost-aware eviction (M1, no policy cut reloads 20%), caption stages in threads (S5, x0.96) |

**What this implies:** the server gains when it **adds an independent signal** or **routes to something better**. It
loses when it asks the same 3B model to try harder. Each idea below follows the winning pattern.

## 4. Cross-cutting tracks

### X1. Per-answer confidence (code only; neither signal has been tried)
- **Token confidence from LFM2.5 and LFM3.** The ONNX generate loop already computes logits. Record the probability of
  the answer's first token (Yes/No, the digit) and the mean log-probability over the answer. A code search on
  2026-12-16 found no logprob use anywhere in `src/` or the plans.
- **Separation screen first.** Quantised q8 decoders can have badly calibrated logits. On r29 and r32, check whether
  the token confidence separates right from wrong answers. If it does not, stop after the screen and build no
  calibrator.
- If it does, combine it with the signals the tools already compute (`kind_reliability`, `count_agreement`, crop check,
  OCR span confidence, `check_consistency`, `Image type`) in one small logistic calibrator per tool. Fit it on seen sets.
- **Equivalence gate:** answer text is byte-identical to the shipped code; only a field is added. Speed bar: ≤ 2% extra
  time.

### X2. Hand-off to the caller: `escalate` and `look_here` (code only)
- When the calibrated confidence falls below a threshold, return `escalate: true` with
  `look_here: [{bbox, crop_path, reason}]`. The crop is the region the evidence points to: an unread text band, a
  disputed count box, the object a question names. That way the caller spends its own vision tokens on a crop, not on
  the whole image, which is the reason the project exists.
- **New scoreboard measure:** routed accuracy (tool answer when kept, frontier answer when escalated) against the
  escalation rate. Frontier answers are already cached for VQA r29 (240), counts r33/r35 (531) and OCR r22 (154), so
  the **screen needs no new images and no model runs** for the frontier side.
- **Screen bar (fix it before the run):** on each set, escalating ≤ 20% of items brings routed accuracy within the
  ~5-point par band. Confirm on a fresh round, which is the user's call.
- Possible target in place of the caller: GeminiVisionMCP, which costs less per token (decision D2).

### X3. Standing model intake
- **Stage 0 harness:** one VisionBench script that runs any candidate through CPU speed, peak memory, answer format and
  the C0 literal controls in under an hour. It reuses the gates from Q4b, VQA-4 and the Gemma guide. Bars per slot:
  VQA ≤ 8 s and ≤ 8.5 GB, plus the format rules.
- **Monthly watchlist,** non-Chinese only, licence and origin checked first: new LFM releases (Liquid AI), Gemma
  successors (Google), Phi multimodal with a CPU ONNX build (Microsoft), Moondream with a CPU runtime, Molmo 2 variants
  on an OLMo base (Ai2, not the Qwen base), SmolVLM (HF).
- Rule: a candidate reaches an accuracy screen only after it passes Stage 0. Nothing is tuned until it beats the shipped
  slot on a screen.
- **The same bar for libraries:** a new pip dependency needs its licence, origin and a CPU Stage 0 written down before
  its first accuracy screen.

### X4. Measurement fixes (cheap, they make the gaps real)
- **A second frontier model** (Opus 5.5 or Gemini) on the same cached items for each **M** row. Every **M** row today
  rests on Sonnet 5.5 alone, and the blur row compares **different subsets**. Re-run blur on one subset.
- **Re-run the r33 photo count replay with P2.** It needs SAM 3 on the existing r33 images, so no new images. The −9.5
  figure predates P2, which raised look-alike absent counted-0 from 55.7% to 72.9% on round 40.
- **A fifth full phase 11 run** (overnight, CPU). The last was 2026-10-21. Since then the LFM caption, `lfm_read`, OT0,
  C1, C3, P2, `verify_*` and the S3/Q3/Q4 speed changes have shipped, and the caption row still waits on its "official
  figure after the next phase 11 run".

## 5. Per-tool plan

### `query_image` (−6.7)
1. Apply X1 and X2 first. Count, object and false-premise questions hold most of the gap, and they are the kinds where
   first-token confidence should separate right from wrong answers best. X1's separation screen on r29 and r32 checks
   that before anything is built.
2. When an escalated question is a count, give `look_here` the boxes `count_objects` found, so the caller checks the
   boxes rather than counting from scratch.
3. Change the model only through X3 intake. **Do not repeat:** a prompt or context change on LFM2.5, tile changes, or
   LFM3.

### `count_objects`, flat 6+ and vector charts (−48.9 / −42.6, the largest measured gap)
1. **Read charts with a chart model, not geometry.** Run DePlot (Google, Pix2Struct, Apache-2.0, ~0.3B) when the image
   type says "chart". A chart's mark count is then the number of rows or series points in the table it returns. Stage
   0: CPU time and memory, and a check that its Pix2Struct class still loads under the transformers 5 pin (SAM 3's move
   renamed internals once already). Ceiling check on r35's charts with cached labels (same pattern as the
   Chart_Counter oracle). Ship bar +10 on charts, same as CNT-1.
   - The same model would give a new `chart_to_table` capability (Missing row), so one model covers two gaps.
2. **Flat 6+ that are not charts:** SAM2 "segment everything" on flat images, name each segment with CLIP, count the
   segments that match the name. This defines "one mark" by the model's segments rather than by colour, which is the
   change the colour-region post-mortem asked for. Run the ceiling check first, on r35's 6+ misses.
3. Hand low-confidence flat counts to the caller (X2) in the meantime.

### `count_objects`, photo absent look-alikes
- Re-measure first (X4). Only then decide whether more work is worth it. The existing `count_agreement` disagreement is
  a strong escalation trigger already (exact 86-88% when the counts agree, 30-45% when they don't).

### `ocr`, photos (−7.1)
1. **Return `unread_regions`:** text boxes PP-OCR detected but could not read confidently (recognition below the 0.75
   floor). They go out as `look_here` crops. *Check in `ocr_pages` whether those boxes survive to the output today.*
   Sonnet's 15 extra finds were small, real text, the kind these boxes would point to.
2. **Stage 0 for new readers** (both also serve the standing requirement to replace PP-OCRv6 under the no-Chinese rule):
   - **winocr** (PyPI): a wrapper over `Windows.Media.Ocr`. Nothing to download, runs locally inside Windows, never
     tried here. The cheapest Stage 0 in the plan; Windows-only, which fits this server's target.
   - **Surya** (Datalab, US): checked 2026-12-16. The code is Apache-2.0 but the weights carry a separate
     `MODEL_LICENSE` (decision D4). It is now a 689M-parameter VLM whose `surya-ocr` client talks to an external vllm or
     llama-server runtime, so it is a heavier integration than a pip OCR engine: its Stage 0 must count that runtime's
     memory and setup, and it may be practical only on the shared-server host.
3. **Do not repeat:** crop re-readers, `region=`, ungated medium models, global floors.

### `ocr`, heavy blur (−22 to −34)
- Treat it as beyond what can be read locally. Ship X2 for it: when the first and sharpened readings disagree, or
  recognition confidence is low on a band that was detected, report `degraded_text` and hand the band crops to the
  caller. Score the flag on the existing blur pool and its ladders (blur at graded strengths). That replaces the
  Laplacian flag, which failed with 36% false "sharp".
- No more restorers (closed after Restormer).

### `caption` (≈ −4, low priority)
- Run A4, the second pass on `deep` checked by SAM 3. It is the last caption idea never run, and it follows the pattern
  that worked (an independent check). Then leave the caption alone.
- Re-derive "escalate to `deep`" from cached captions, offline, before any run.

### `measure_framing`
- Moondream2 stays (seeded since 2026-12-16, so its answers repeat) until X3 intake produces a candidate.

### Defect probe (par, mixed)
- Leave the probe as it is. The user's anatomy-tool idea (whole-body MediaPipe pose, not hand crops) gets the Stage 0
  its entry in [Open_Ideas_By_Tool.md](Open_Ideas_By_Tool.md) already calls for, on round 10.

## 6. Missing capabilities, in order of value per cost

| # | Capability | Candidate (origin, licence) | Why now |
|---|---|---|---|
| 1 | Chart → data table | DePlot (Google, Apache-2.0) | Shared with the flat-count fix above |
| 2 | Tables | Two rungs: **img2table 2.0** (OpenCV only, no neural model, reuses the OCR engines already installed) for ruled, grid-like tables; **Table Transformer** (Microsoft, MIT, 28.8M params, trained on PubTables1M) for borderless and merged-cell tables, feeding its structure into PP-OCR text (later Surya or winocr) → Markdown or cells | Replaces the barred RapidOCR table package. The two layout failures were hand-written rule sets; img2table is someone else's maintained rule set (cheap to screen, easy to drop) and TATR is the model the post-mortem said a retry needs. Screen img2table on the existing layout fixtures and negative controls first; try TATR only on its misses |
| 3 | Image diff | DINOv2 patch-feature distance (model **already loaded** for the probe) after ORB/ECC alignment, then a caption of the changed regions | The pixel diff failed because compression looked like edits; deep features ignore compression |
| 4 | Masks / RGBA cutouts / SVG | SAM2 / SAM 3 masks already computed + pymatting + vtracer | Code only, the user's 2026-12-15 idea; order as already listed in Open_Ideas_By_Tool |
| 5 | Depth | MiDaS/DPT (Intel, MIT) | Needs a labelled set; after 1-4 |
| 6 | Handwriting | TrOCR-handwritten (Microsoft) | Blocked until handwriting test images exist |

## 7. Libraries and code-level options (web-reviewed 2026-12-16)

Checked against the projects' own pages on 2026-12-16, so the waves rest on what is current rather than assumed.

| Option | What it is (verified) | Fits where | Viable? |
| --- | --- | --- | --- |
| **img2table 2.0** (PyPI) | OpenCV-only table finding and extraction: cell boxes, merged cells, DataFrame output; optional extras reuse OCR backends already installed (RapidOCR, EasyOCR, docTR, Surya); describes itself as a lighter, CPU alternative to neural models | Tables, first rung | Yes: screen first |
| **Table Transformer** (HF, microsoft) | DETR model, 28.8M params, trained on PubTables1M; loads through the pinned `transformers` | Tables, borderless and merged cells | Yes: small for a model; gates decide |
| **DePlot** (HF, google) | Pix2Struct, chart image → linearised table; `Pix2StructForConditionalGeneration` in `transformers` | Charts and flat 6+ counts | Yes, after checking it loads under the transformers 5 pin |
| **winocr** (PyPI) | Python wrapper over `Windows.Media.Ocr`; sync and async APIs, Pillow and OpenCV inputs, no model download | OCR reader Stage 0; PP-OCRv6 replacement watchlist | Yes: the cheapest Stage 0; Windows-only |
| **Surya** (datalab-to) | 689M-param OCR, layout, reading-order and table VLM; code Apache-2.0, **weights under a separate MODEL_LICENSE**; the client talks to an external vllm or llama-server runtime | OCR reader Stage 0 | Yes, but heavier than assumed: Stage 0 includes the runtime's setup, memory and CPU speed, and D4 |
| **ONNX Runtime token scores** | The generate loops already compute logits per step; first-token probability and mean log-prob are plain Python on existing data | X1 confidence | Yes: no new dependency, equivalence-gated |
| **OpenVINO** (Intel, Apache-2.0) | Another CPU inference runtime with its own conversion path; ONNX Runtime can also load it as an execution provider | An optional speed screen for the LFM ONNX models | Maybe: a second runtime is a real dependency; worth it only if it beats the tuned ONNX Runtime on time or memory |
| **pymatting / vtracer** | Closed-form alpha matting (MIT) and raster → vector tracing (MIT) over masks the server already computes | Cutouts and SVG | Yes: code on models already loaded |

Checked and **not** adopted: restorers (closed after Restormer), more pixel heuristics (the ~20 recorded failures),
and any new Chinese-origin package (RapidOCR's own table and layout packages stay barred; img2table + TATR is the
replacement route).

## 8. Order of work

```mermaid
flowchart LR
  A["Wave A: measure (offline, no new images)"] --> B["Wave B: X1 confidence (separation screen first) + X2 hand-off + unread_regions"]
  A --> C["Wave C: specialist models (DePlot, img2table / TATR, DINOv2 diff, masks, OCR readers)"]
  B --> D["Wave D: fresh-round confirms (user's image budget)"]
  C --> D
  X3["X3 model intake (standing, monthly)"] -.-> D
```

| Wave | Contents | Needs | Decides |
|---|---|---|---|
| A | X4: second frontier model on cached items, r33 replay with P2, phase 11 run #5. **Runs before any Wave B or C screen.** | CPU nights, frontier tokens | The real size of each gap |
| B | X1 separation screen, then logprobs (equivalence) and calibrators; X2 screen on r29 / r33 / r35 / r22; `unread_regions` | Code + cached data | Whether hand-off reaches par at ≤ 20% escalation |
| C | DePlot Stage 0 and chart ceiling check, SAM2 segment-and-count ceiling check, img2table then TATR Stage 0, DINOv2 diff screen, masks/cutouts, winocr and Surya Stage 0 | Licence checks, CPU | Which specialist models earn a fresh round |
| D | Confirms on fresh rounds for whatever passed (the only new images in the plan) | New labelled images | What ships |
| standing | X3 harness and watchlist | ~1 h per candidate | Whether a model swap is ready |

**Rules carried over:** rules fixed before each run; seen and consumed sets tracked; no new Chinese models; no heavy
tuning of Grounding DINO or PP-OCRv6; equivalence vs output-changing bars as in the speed plan; the "Do not repeat" list
in [archive/Lagging_Tools_Improvement_Plan.md](archive/Lagging_Tools_Improvement_Plan.md) §1; the stop rule in
[frontier_capability_gaps.md](frontier_capability_gaps.md).

## 9. Explicitly not in this plan

- No prompt, tile, token or length work on LFM2.5 or LFM3; no restorers; no pixel-geometry zoning or chart heuristics;
  no small general VLM swaps without Stage 0.
- No GPU (the I/O MMU bugcheck); no Chinese-developed models; no heavy tuning of Grounding DINO or PP-OCRv6 while they
  wait for replacement.
- Fine-tunes and LoRAs wait until the suite is "good".

## 10. Decisions for the user

- **D1. Scoreboard framing:** keep raw par as the headline, or add "routed accuracy at X% escalation" beside it for the
  🔻 rows? Recommended: add it as a second column, not a replacement.
- **D2. Hand-off target:** the calling model (default; it is already paying) or GeminiVisionMCP (cheaper per token;
  would revive the parked backend idea in a new role)?
- **D3. Fresh-image budget:** screens use existing images only. Wave D confirms need fresh rounds. How many rounds, and
  who writes the labels (Gemini worker or Sonnet blind, with the user's spot-check)?
- **D4. Licences:** OK to vet Surya, whose weights may carry commercial limits? DePlot (Apache-2.0) and TATR (MIT)
  look clean; img2table's and winocr's licences are checked at their Stage 0 (X3's rule).
- **D5. Priority:** this plan puts measurement and the hand-off ahead of new capabilities. Lead with charts and tables
  (Missing rows) instead? Recommended: Wave A first either way; it costs no new images and every later decision
  depends on the real gap sizes.
