# Specialists and confidence plan (Dec 2026 review)

(The file keeps its first name, `Handoff_And_Specialists_Plan.md`, so links hold. The hand-off of images to the caller
was dropped on 2026-12-16; see "User's decisions" below.)

Status (2026-12-16): **approved, nothing run yet.** Revised the same day on the user's review: no image is handed back
to the caller, specialists come before confidence work. The user's decisions are in section 10. Written after the
Lagging_Tools plan closed with no candidate in hand for any 🔻 row. Merged the same day with a second review of the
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

1. **Use specialist models for the gaps that are "Missing" or tied to one kind of image.** Charts, tables and image
   diff are where frontier models lead most, and each has a small non-Chinese specialist to try. (DePlot was meant to
   cover the flat-chart count gap too; it cannot, see the 2026-12-16 finding under `count_objects` below.)
2. **Make model intake a standing process.** Nearly every large gain came from a model swap, so a swap should not have
   to wait for a big plan to start. It is the only concrete lever this plan has on the small gaps (`query_image` −6.7,
   `ocr` photos −7.1), which sit near what a 3B model on CPU can do.
3. **Say per answer how sure the tool is.** A calibrated confidence value on each answer, so the caller can weigh it.
   **No image or crop is handed back** (the user's decision): it would need the caller's own vision, which the user's
   rules allow only with permission per request, and cached whole-image frontier answers cannot score what a crop would
   get. Confidence does not close a gap; it makes the gap visible per answer.

**Accept, and label, what does not close.** Where no model is in hand, the honest state is a stated reliability, not
another round of screens on the same model (the stop rule in [frontier_capability_gaps.md](frontier_capability_gaps.md)).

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
| `caption` | 73.2% | label ceiling 77.1% (**L**) | ≈ −4 | Near par; A4 and escalate-to-`deep` closed 2026-12-23 (section 5) |
| Defect probe | 44.8% / 84.1% (r10) | mixed | par, mixed | Specificity; more labels made it worse |
| **Missing:** tables, charts→data, UI elements, image diff, depth, handwriting | none | frontier does all of these | very large | Candidates barred (RapidOCR table, Depth Anything), AGPL (OmniParser), or a failed screen (pixel diff) |

At or ahead of frontier: `spatial_relations` (contact +7-17, and no frontier model returns masks or distances),
`dense_region_caption` (box recall +4-14), `detect_objects` (recall, absent and top box all par after SAM 3),
`classify_image` (98.5% vs `query_image`'s 77.5%), `measure_framing`, `score_aesthetics` (par).

**Wave A result (2026-12-16):** done; figures in [frontier_capability_gaps.md](frontier_capability_gaps.md) ("Wave A
re-measure"). Against Gemini: `query_image` −13.0, `ocr` photos −8.4, blur about −35, photo counts −22.1 (−7.8 against
Sonnet with P2), flat −19.7 with vector charts −47 and flat 6+ −55.6. No gap shrank to par; the order of Wave B
stands, DePlot first. The table above is the pre-Wave-A state.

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

### X1. Per-answer confidence (code only; neither signal has been tried; Wave C)
- **Token confidence from LFM2.5 and LFM3.** The ONNX generate loop already computes logits. Record the probability of
  the answer's first token (Yes/No, the digit) and the mean log-probability over the answer. A code search on
  2026-12-16 found no logprob use anywhere in `src/` or the plans.
- **Separation screen first.** Quantised q8 decoders can have badly calibrated logits. On r29 and r32, check whether
  the token confidence separates right from wrong answers. If it does not, drop token confidence as an input, but
  the calibrator still goes ahead on the signals below (the user's 95% decision, 2026-12-17, does not depend on it).
- Combine the signals the tools already compute (`kind_reliability`, `count_agreement`, crop check, OCR span confidence,
  `check_consistency`, `verify_presence`, `verify_objects`, `Image type`, and token confidence if it separates) in one
  small logistic calibrator per tool, or a plain rule where one signal is enough (`classify_image` probability >= 0.5
  is already right 197 of 198 times).
- **Tools in scope:** the "Evidence to weigh" row of the README: `query_image`, `count_objects`, `detect_objects`' top
  box, caption prose objects, and presence answers. Where only one cached round exists for a tool (presence: round 39;
  `verify_objects`: coco_chair3), the screen runs on it and a fresh round is the test set.
- **Fit and test on different sets, fixed before the run.** The calibrator is fitted on older seen rounds and tested
  only on sets it never saw during fitting: for `query_image` fit on r29 and test on r32, for counts fit on r26/r27 and
  test on r33/r35, for `ocr` fit on its earlier rounds and test on r22. The pairing is written into the screen's
  docstring and committed before any fit; a calibrator scored on its own fitting data is not a result.
- **Equivalence gate:** answer text is byte-identical to the shipped code; only a field is added. Speed bar: ≤ 2% extra
  time.
- **Separation screen result (2026-12-18): SEPARATES on mean log-prob** (VisionBench `x1_token_confidence_screen.py`,
  `46fff77`). It ran on rounds 31 and 32, not 29, because both were answered with today's prompts and graded. All
  1,834 answers were byte-identical to the recorded ones. Mean log-prob AUROC was 0.657 [0.615, 0.699] and 0.670
  [0.627, 0.712], which passes the 0.65 / 0.55 bar on both rounds. First-token probability reached 0.620 and 0.647,
  which misses. By mean log-prob, the top quarter of answers was right 90-91% of the time and the bottom quarter 65%.
  X2 preview, not deciding: the round-31 cut-off for 95% gave 93.9% right on round 32 at 18% coverage. So token
  confidence is an input to the `query_image` calibrator, but on its own it cannot reach 95% at useful coverage. The
  per-answer probabilities are kept in `x1_token_confidence_rows.jsonl`. LFM3 (counts) was not screened.
- **`query_image` calibrator screen (2026-12-18): PASS, narrowly** (VisionBench `x1_vqa_calibrator.py`, rules
  `d076cfb`, result `7bc5bcd`). It is one logistic model over the answer's token signals (mean log-prob, first-token
  probability, smallest token probability, length), the question kind, whether OCR text or the absent hint was in the
  prompt, a "there is none" answer, and CLIP's image group. It was fitted on round 31, and the cut (0.958) was picked
  on round 31's out-of-fold probabilities. On round 32, 18.8% of answers were marked confident and those were right
  95.3% of the time (Wilson 91.1 to 97.6); the rest were right 75.5%. AUROC was 0.750. Mean log-prob alone and the
  kind alone both fail, so the gain comes from combining the signals. This is a screen on cached answers. Shipping
  still needs the equivalence and speed gates and a fresh round.
- **v2 shipped, then confirmed (2026-12-18).** v2 drops CLIP's image type (11% time, no ranking gain), fitted on rounds
  31+32, cut 0.933 out of fold (`x1_vqa_calibrator_v2.py`, `60ecae3`); parity 40/40 (`x1_vqa_confidence_parity.py`).
  It shipped as a probability without a status (`8354e5a`). Round 34 confirm (`x1_vqa_confirm_r34.py`, rules
  `d0d988f`, result `08a5cc7`, 916 unseen questions re-asked through shipped code): **PASS**, 194 confident (21.2%) right
  95.4%, Wilson 91.4 to 97.5; the rest 79.4%; AUROC 0.744. Colour, text and yes/no hold almost all confident answers;
  count, object and position almost never reach the cut. `status` switched on by the user's decision.
- **`count_objects` calibrator (2026-12-19): FAIL, no confident tier** (VisionBench `x1_count_calibrator.py`, rules
  `f8c1efa`, result `18ad856`). The shipped pipeline was re-run on 1,355 counts. A logistic model was fitted on rounds
  26, 27 and 26b flat (824), over 14 count signals (zero, count_basis, agreement, top score, possibly_more, crowd,
  crop check). It ranks (test AUROC 0.762), but on the fit half no cut reached 96% exact over 100 or more counts, so
  nothing was scored as confident. On the test sets (round 33 photos and round 35 flat, 531 counts, 72.1% exact), the
  0.9-1.0 bin held 105 counts at 92.4% exact. `count_agreement` agreeing alone is 81.6% exact on 358. `count_objects`
  stays "Evidence to weigh", with its existing `count_agreement` and `count_reliability`. Whether to ship the
  probability alone, with no status, is the user's call.

### X2. Reporting confidence (code only; Wave C) — no image hand-off
- Each answer gets `confidence` (the calibrated probability it is right) and a plain `status: "confident"` or
  `"uncertain"`, cut at a threshold fixed before the run. An answer marked `confident` moves to the README's
  "Reliable" row; `uncertain` tells the caller to check another way. **No crop, no `look_here`, no `escalate` to
  another model** (the user's decision, 2026-12-16). Boxes and text the tool already returns stay as they are.
- **Scoreboard measure:** how well confidence separates right from wrong on the test sets: accuracy of the answers
  above the threshold, accuracy below it, and the share below. The model `count_agreement` already follows (exact
  86-88% when the counts agree, 30-45% when they don't).
- **Bar (the user's decision, 2026-12-17): `confident` answers are right at least 95% of the time on the test set,
  and the lower end of that figure's 95% confidence interval is at least 90%** (so a small lucky sample cannot pass).
  One tier only; no 99% tier. Coverage (the share of answers marked `confident`) is reported per tool and per question
  kind but is not a pass/fail condition: a tool confident on 20% of answers passes if those 20% hold. A tool with no
  threshold reaching the bar ships no `confident` status and stays "Evidence to weigh". Replaces the earlier
  "10 points above the set, at most 25% below" bar. Confirm on a fresh round, the user's call.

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
  **Done 2026-12-17** (`reports/visionbench_report_20261216_223939.json`, 400 images, CPU, 10 h 11 m, 0 errors), against
  2026-10-21: ocr key phrases 74.9 -> 81.1%; caption keywords 63.1 -> 72.0% (word forms 73.0%), key text phrases
  75.2 -> 79.8%; detect recall 65.4 -> 65.3%, precision 23.1% (same), absent boxed 9.2 -> 9.5%, first box 68.1 -> 67.6%;
  count exact 58.9 -> 72.6% (MAE 0.68 -> 0.71), truth in [count, upper] 77.5 -> 80.0%, `crowd_range` shown 12.6% and
  holding the truth on 52.1%; VQA contained 78.8 -> 85.2%. These 400 images are a seen set (tuned against since
  2026-10), so read them as the whole server's level, not fresh gains.

## 5. Per-tool plan

### `query_image` (−6.7)
1. Change the model only through X3 intake: no other lever is in hand.
2. X1 and X2 report confidence. Count, object and false-premise questions hold most of the gap, and they are the kinds
   where first-token confidence should separate right from wrong answers best. X1's separation screen checks that
   before anything is built.
3. Otherwise accept the −6.7 and keep stating it (`kind_reliability` already does, per question kind). **Do not repeat:** a prompt or context change on LFM2.5, tile changes, or
   LFM3.

### `count_objects`, flat 6+ and vector charts (−48.9 / −42.6, the largest measured gap)

**Finding (2026-12-16, before any DePlot run):** round 35's chart and 6+ items are mostly **shapes and diagram
elements, not data marks**. Of the 68 vector-chart items only about 12 present ones ask for bars, pie slices or line
series (the rest: triangles, legends, arrows, grid lines, axes, panels, dashed lines, error bars, circles), and of the
45 flat 6+ items only 6 do (the rest: stars, rays, rings, crosses, legs, squares, flags, boxes). A perfect chart reader
would move the chart row by about +10 at most. So segment-and-count (item 2) goes first, and DePlot moves to the new
`chart_to_table` capability (section 6), user's decision 2026-12-16.

1. ~~**Read charts with a chart model, not geometry.**~~ (Superseded by the finding above; kept for the record.) Run DePlot (Google, Pix2Struct, Apache-2.0, ~0.3B) when the image
   type says "chart". A chart's mark count is then the number of rows or series points in the table it returns. Stage
   0: CPU time and memory, and a check that its Pix2Struct class still loads under the transformers 5 pin (SAM 3's move
   renamed internals once already). Ceiling check on r35's charts with cached labels (same pattern as the
   Chart_Counter oracle). Ship bar +10 on charts, same as CNT-1.
   - The same model would give a new `chart_to_table` capability (Missing row), so one model covers two gaps.
2. **Flat 6+ that are not charts:** SAM2 "segment everything" on flat images, name each segment with CLIP, count the
   segments that match the name. This defines "one mark" by the model's segments rather than by colour, which is the
   change the colour-region post-mortem asked for. **The 8 negative controls come first, `neg_spotted_ball` before
   anything:** segmenting a patterned object is exactly how earlier ideas (interior colour, tiling, exemplars) turned
   one ball into many. If any control breaks, stop; only then run the ceiling check on r35's 6+ misses.
   **Result (2026-12-16): failed at the controls, stopped.** VisionBench `wave_b_segcount_controls.py` (rules
   `44e78bd`): SAM2 mask generation + CLIP naming (`a {name}` / `a part of a {name}` / `something else`) + the shipped
   envelope and nested filters. Negatives held 1/8 under the fixture names and 4/8 under the literal names (the
   spotted ball as "ball": 16), positives 1/10 under both (shipped flat path 5/10). CLIP on mask crops rejects most
   true instances (ring petals named 0 of 8) and accepts the ball's spots. No ceiling check, no rescue tuning. The
   flat count gap now has no candidate left in this plan; it waits on X3 intake.
3. Report low confidence on flat counts (X2) in the meantime.

### `count_objects`, photo absent look-alikes
- Re-measure first (X4). Only then decide whether more work is worth it. The existing `count_agreement` already
  separates right from wrong well (exact 86-88% when the counts agree, 30-45% when they don't).

### `ocr`, photos (−7.1)
1. **Report `unread_regions`:** the boxes of text bands PP-OCR detected but could not read confidently (recognition
   below the 0.75 floor), as coordinates only, no crop: a stated "text here was not read", which is confidence
   information about the reading. *Check in `ocr_pages` whether those boxes survive to the output today.* Sonnet's 15
   extra finds were small, real text, the kind these boxes would mark.
   **Result (2026-12-19): FAIL.** VisionBench `ocr_unread_degraded.py` (rules `53ff05a`, result `9f86044`; 1,378
   pages): the boxes are dropped today, and kept they would not help. Of 1,798 key phrases the shipped reading misses,
   an unread region (a span under 0.75, not inside a returned box) located 6.4% (shuffled control 1.8%; bar 25% and
   +15 points); text-free images got one 6.0% of the time (bar 10%, passed). Missed text is mostly never detected,
   not detected and dropped. Not shipped.
2. **Stage 0 for new readers** (both also serve the standing requirement to replace PP-OCRv6 under the no-Chinese rule):
   - **winocr** (PyPI): a wrapper over `Windows.Media.Ocr`. Nothing to download, runs locally inside Windows, never
     tried here. The cheapest Stage 0 in the plan; Windows-only, which fits this server's target.
     **Result (2026-12-16): screened out.** Stage 0 passed (MIT, Microsoft's engine, no model memory, 0.04 s per
     image) but it returns no confidence score. VisionBench `wave_b_winocr_screen.py` (rules `5538159`) on the OT gate's
     625 items: as a replacement it found an answer on 20.8% of r22 photos against PP-OCR's 64.3% (read nothing on 64
     of 154 scene photos; rotated text 0.8%; 2 text-free images gained text); as an addition after the shipped reading
     it gained 0 of 154 answers while adding 1.31 lines per page. It is a document reader, not a scene-text one. Not
     retried with other joins or filters; it leaves the PP-OCRv6 replacement watchlist.
   - **Surya** (Datalab, US): checked 2026-12-16. The code is Apache-2.0 but the weights carry a separate
     `MODEL_LICENSE` (decision D4). It is now a 689M-parameter VLM whose `surya-ocr` client talks to an external vllm or
     llama-server runtime, so it is a heavier integration than a pip OCR engine: its Stage 0 must count that runtime's
     memory and setup, and it may be practical only on the shared-server host.
     **Base (checked 2026-12-19):** it declares the Qwen3.5 architecture, and every text and vision dimension matches
     Qwen3.5-0.8B exactly (vocab 88,526 vs 248,320). Datalab credits "Qwen3.5 / Qwen3-VL from Alibaba" and never says
     whether the weights started from Qwen, so it is most likely built on a Chinese base. It ran as **research only**,
     at the user's request, while they decide whether to relax the rule.
     **Screen (2026-12-19), VisionBench `wave_b_surya_screen.py`** (rules `a777d04`, memory retest `89651e8`, result
     `dd3efdd`; llama.cpp on CPU, full-page mode). Only one use passed:
     - Replacing PP-OCR failed. r22 photos 64.3 -> 47.4%, rotated text 75 -> 43%, and 6 text-free images were given
       text.
     - Adding to `ocr` on the OT set gained +3.2 (CI 0.6 to 6.5) but failed noise: 2.9 lines a page against 1.0.
     - Replacing `ocr` on real blur failed: -13.5.
     - **Adding to `ocr` on real blur passed: 68.6 -> 75.4% (+6.7, CI 4.2 to 9.5).** Mild +9.2, moderate +5.5,
       heavy +0 (12 pages). It added 5.4 lines a page (median 1).
     - Memory: 15.1 GB with llama.cpp's default 8 GB prompt cache; 2.36 GB with one slot and `--cache-ram 0` (passes).
     - Speed: 6-10 s a page. Non-ASCII can come back as U+FFFD.
     By the rules it earns a fresh round only if the rule is relaxed, and only for the blur addition, whose noise needs
     its own bar.
3. **Do not repeat:** crop re-readers, `region=`, ungated medium models, global floors.

### `ocr`, heavy blur (−22 to −34)
- Treat it as beyond what can be read locally. Report it instead: when the first and sharpened readings disagree, or
  recognition confidence is low on a band that was detected, return `degraded_text: true` (no crop).
  Score the flag on the existing blur pool and its ladders (blur at graded strengths). That replaces the
  Laplacian flag, which failed with 36% false "sharp".
  **Result (2026-12-19): FAIL**, same script: no flag passed on the tune half (sharp pages flagged <= 10%, blurred >= 50%):
  low unread share 5.2 / 12.8, low mean confidence 3.9 / 10.2, sharpened pass added a line 57.8 / 60.4, either 59.1 /
  66.3, logistic over 7 signals 7.3 / 46.5. Nothing scored on confirm; not shipped. The sharpened pass adds lines on
  sharp pages as often as on blurred ones, so disagreement between the readings is not a blur signal.
- No more restorers (closed after Restormer).

### `caption` (≈ −4, low priority)
- ~~Run A4, the second pass on `deep` checked by SAM 3.~~ **Closed by the user 2026-12-23 without a run**, on the
  offline ceiling below: a few points at most, and `deep` already fills A4's 35 s time bar. The caption is left alone.
- Re-derive "escalate to `deep`" from cached captions, offline, before any run.
  **Done 2026-12-23: no escalation class found; closed as measured.** Offline, no model calls: shipped default (CLIP
  type line + ONNX prose + text line) vs shipped `deep` (same lines + bf16 4-tile prose), scored with
  `caption_default_lfm.recall_block`'s keyword recall, on round 21 (194; default `caption_round2_rows.jsonl`, deep
  `scratch/wave1_cap4/deep_r21.jsonl`) and confirm 280 (default `lfm_onnx_confirm.jsonl`, deep
  `caption_track4_confirm_lfm3_t4.jsonl`). Both seen sets. `deep` gains +4.3 (CI +1.7 to +6.9) / +2.6 (+0.8 to +4.4)
  raw and loses -4.7 / -2.5 at equal length (145 vs 90 words; 36.5 vs 11.4 s). Three rules picked on round 21 from
  runtime signals (CLIP "photograph" +13.3, n 12; CLIP "street sign" +14.8, n 9; OCR 11-60 words +7.5, n 48) were
  fixed before confirm was scored and none held there (+4.5 n 6 CI -12.5 to +26.1; 0.0 n 3; **-0.3** n 88). `deep`'s
  gain is small, everywhere, and comes from length; there is no class to route to it.
- **A4 ceiling, offline (2026-12-23).** Of the key facts shipped `deep` misses (215 / 749 on round 21, 246 / 1,014 on
  confirm), 12% / 9% name a COCO category (3.5 / 2.2 points of all facts; the COCO matcher over-counts, e.g. "voting
  table"), ~1% are text, and the rest are scene, identity and attribute facts (Firefox, "antique map", "Polish
  localization") a box cannot check, plus some boxable non-COCO objects (a fur muff, wildflowers, a gun; about 10 of 24
  sampled misses on one read, not a measurement). So the ceiling is a few points; what A4 would actually recover
  depends on whether a second ask names what the first missed, which only a run can show. `deep` already takes
  34.7-36.5 s median against A4's 35 s bar, so any second pass fails it; the user closed A4 on that.
  Scripts: scratchpad `escalate_explore.py`, `a4_ceiling.py` (not committed).

### `measure_framing`
- Moondream2 stays (seeded since 2026-12-16, so its answers repeat) until X3 intake produces a candidate.

### Defect probe (par, mixed)
- Leave the probe as it is. The user's anatomy-tool idea (whole-body MediaPipe pose, not hand crops) gets the Stage 0
  its entry in [Open_Ideas_By_Tool.md](Open_Ideas_By_Tool.md) already calls for, on round 10.

## 6. Missing capabilities, in order of value per cost

| # | Capability | Candidate (origin, licence) | Why now |
|---|---|---|---|
| 1 | Chart → data table | DePlot (Google, Apache-2.0) | A capability of its own (it does not fix flat counting; see the 2026-12-16 finding). Stage 0 now; judging it needs charts with true tables, a small fresh Gemini-labelled set |
| 2 | Tables | Two rungs: **img2table 2.0** (OpenCV only, no neural model, reuses the OCR engines already installed) for ruled, grid-like tables; **Table Transformer** (Microsoft, MIT, 28.8M params, trained on PubTables1M) for borderless and merged-cell tables, feeding its structure into PP-OCR text (later Surya or winocr) → Markdown or cells | Replaces the barred RapidOCR table package. The two layout failures were hand-written rule sets; img2table is someone else's maintained rule set (cheap to screen, easy to drop) and TATR is the model the post-mortem said a retry needs. Screen img2table on the existing layout fixtures and negative controls first; try TATR only on its misses |
| 3 | Image diff | DINOv2 patch-feature distance (model **already loaded** for the probe) after ORB/ECC alignment, then a caption of the changed regions | The pixel diff failed because compression looked like edits; deep features ignore compression |
| 4 | Masks / RGBA cutouts / SVG | SAM2 / SAM 3 masks already computed + pymatting + vtracer | Code only, the user's 2026-12-15 idea; order as already listed in Open_Ideas_By_Tool |
| 5 | Depth | MiDaS/DPT (Intel, MIT) | Needs a labelled set; after 1-4 |
| 6 | Handwriting | TrOCR-handwritten (Microsoft) | Blocked until handwriting test images exist |

**DePlot Stage 0 (2026-12-17): ADVANCE.** VisionBench `deplot_stage0.py` (rules `9214e11`, harness fix `339847d` before
any result; result `2e5d725`): google/deplot @6e76d62, fp32 CPU, greedy. 60 matplotlib charts with known data (seed
45). Loads cleanly under transformers 5.19 (no missing keys), 1.5 s; median 5.7 s a chart (p90 10.3), peak 1.73 GB.
Values right (within 5% of the chart's largest value) 91.8%, charts fully right 76.7% (bars: 80 / 60). Bar, horizontal
bar, grouped bar and line 100% / 100%; stacked 92.9% / 60%; **pie 27.7% / 0 of 10**. Part of the pie zero is the fixed
parser: DePlot writes pies without a header row, so one slice is lost; header-free, 3 of 5 labelled pies are fully
right, and all 5 legend-only pies stay wrong (it cannot match colours to a legend). Labelled 94.9% / 83.3%, unlabelled
88.7% / 70.0%. On 20 pages without a chart it wrote a numeric table on 18 and took 50-100 s on table screens, so a
shipped tool must be asked only about charts (a `chart_to_table` tool the caller points at a chart, or CLIP's image
type). Next, the user's call: a fresh round of real charts (Gemini-proposed and labelled) to confirm, per D3.

**Charts round 46 (user's go, 2026-12-18): rules committed, waiting on Gemini's proposal.** VisionBench
`charts_round46_gate.py`: real Wikimedia Commons charts whose true numbers are copied from the file page or printed
value labels, every number checked against the page wikitext, the SVG source or the `ocr` reading (no blind labelling
step); target 48 charts (8 per kind) + 16 non-charts, runs at 40+. DePlot vs the shipped LFM2.5-VL asked for the table.
Bars: DP values right >= 75% (CI floor 65), charts right >= 50%, DP >= LFM, median <= 10 s / max 60 s. CLIP's
"chart or graph" type decides routing (R1: >= 90% of charts, <= 2 of 16 non-charts). Prompt:
`C:\AI\Workbench\handoffs\charts_round46\PROMPTS.md`.

**Charts round 46 result (2026-12-18): FAIL on every bar; no `chart_to_table`.** VisionBench `393060e`. 43 charts
(9 dropped by the source check) and 20 non-charts. DePlot got 30.5% of values right (CI 21.8 to 41.3; bar 75) and
11.6% of charts fully right (bar 50); the shipped LFM2.5-VL got 35.1% / 18.6%, so DePlot does not beat it (CI -17.9 to
+10.0); DePlot's max time was 89 s (bar 60). DePlot was best on plain bars (65.4%) and worst on pies (18.5%, LFM 72.2%)
and grouped bars (15.2%). Routing failed too: CLIP typed 5 of 20 non-charts as charts (bar 2), and DePlot wrote
numbers for 18 of 20 non-charts. Stage 0's ADVANCE did not carry to fresh Commons charts. Chart reading stays
an open gap; neither model reads charts reliably enough to ship.



**img2table result (2026-12-16): screen failed, then passed on a waived re-run.** VisionBench `wave_b_img2table_screen.py` (rules `7125516`): 48
rendered fully ruled tables (known cells) in 4 variants, cells filled from the shipped PP-OCRv6 spans. Clean and JPEG
pages were perfect (table, shape and cell boxes 100%, cell text 99.6 / 98.6%) and downscaled-and-blurred nearly so
(97.9% shape, 92.5% text), but a 0.8 degree tilt broke it (62.5% found, 41.1% of cells read): over all 192 pages
90.1% found, 88.5% right shape, 84.3% cell boxes, 82.9% cell text, failing all four bars (95 / 90 / 90 / 85).
Negatives held (0 tables on 60 prose pages and the fixtures, 2 of 165 text-free images). Row-ruled and borderless
tables: 0 found, as expected without OCR. 0.05 s per page. Its rotation correction (`detect_rotation=True`) was
not tried under the screen's rules.

**Waived re-run (user's waiver, 2026-12-16): passed.** One re-run with `detect_rotation=True`, everything else
unchanged, on 48 freshly rendered tables (seed 20261217) and the same negatives; VisionBench
`wave_b_img2table_waiver.py` (rules `d99fbc6`; the runner records img2table's straightening matrix and maps boxes back
onto the page as given). On the 192 grid pages: 100% found, 99.5% right shape, 99.9% cell boxes, 99.2% cell text;
tilted pages now 100 / 100 / 100 / 99.5%, clean and JPEG unchanged (perfect). Negatives: 0 tables on prose pages
and fixtures, 1 of 165 text-free images. Row-ruled and borderless still 0 (TATR's rung). 0.056 s per page. This is a
synthetic upper bound on ruled grids only: what it earns is a fresh round of real table images (Wave D), the user's
call. Shipping would also need an install check (opencv-contrib-python beside the server's OpenCV override).

**Ship round 43 (user: pursue shipping, 2026-12-16).** VisionBench `build_tables_round43.py` renders tables in a real
browser (12 styles, truth from the DOM; PDFs checked against their own text layer, 2,311/2,311 cells), and
`tables_round43_gate.py` (rules `ad10586`) has bars for three sets. **Set 1 passed** (screens + PDFs at the server's
72 dpi): grid-ruled 64/64 found, shape 100%, cell text 97.2%, returned tables right 93.8%; 0 of 30 grid-like
negative pages (cards, form fields, pricing boxes); row-ruled and unruled styles 0 found, as expected. Waiting on
set 2 (the user's photos of the 20-page print pack). **Set 3 failed R1 (2026-12-17)**: Gemini labelled 49 of 60 real
Commons tables usable (21 grid-ruled, 28 partly ruled); returned tables right **26.5%** (9 of 34) against the 70% bar.
Grid-ruled: found 20/21, shape right 13/21, cell text 94.0% where the shape was right, returned right 9 of 22;
partly ruled: 12 tables returned (fragments), 0 right. So on real images the misses are the table's shape (rows and
columns), not reading the cells, and partly ruled tables come back as wrong fragments rather than nothing. The user reviewed the 8 grid-ruled shape disagreements (VisionBench `tables_round43_review.py`, verdicts in
`C:\AI\Workbench\handoffs\tables_round43\review\verdicts.json`): img2table's shape was right on 3 (r39 and r40 count a
footer row Gemini left out; r48 13×8), Gemini's on 4, neither on r07 (6×4; Gemini 7, img2table 2). Even if all 3
read their cells right, returned right is at most 12 of 34 (35.3%): R1 still fails. By the stop rule nothing is
tuned. Ship recommendation: no, as gated.

**img2table is a path awaiting the user's decision (2026-12-17)**, not dropped: options are opt-in for digital pages,
a self-check, or pairing with TATR.

**TATR Stage 0 passed (2026-12-17**, VisionBench `tatr_stage0.py`, rules `a02b0d0`, two load fixes for transformers 5
committed before any result: a rejected keyword whose default already matched, and the structure config's
`dilation: null` read as False as 4.x did; 0 missing weights). Microsoft detection + structure v1.1, MIT, pinned
revisions, locked packages only. T1 loads; T2 0.21 s median per page (p90 0.29), peak 1.15 GB; T3 set 1 grid found
100%, shape 93.8%. Reported: set 1 all 12 styles found 100%, shape 95.8% (row-ruled and unruled too, where img2table
found none), returned right 82.5% (grid 78.5%, merged cells 37.5%); **false tables on 19 of 30 negative pages** (cards,
pricing boxes, callouts, buttons; img2table 0), at Microsoft's 0.5 threshold, untuned. Set 3 (seen, preview):
returned right 45.7% (img2table 26.5%), grid 66.7%, partly ruled 23.5%. Where both readers returned a table and agreed
on its shape: real 11 pages, right 8 (img2table) / 9 (TATR); disagreed 8, right 1 / 3; clean screens agreed 36 of 40,
img2table right on 33. A fresh round would test TATR with a negative bar and agreement as the confidence signal.

**Round 44 (fresh, user's go-ahead 2026-12-17), building.** VisionBench `build_tables_round44.py` (seed 44): 60
screens + 36 PDFs with tables (text-layer check 1,489/1,489), 60 screen + 12 PDF negatives (round 43's 6 kinds + 6
new). No TATR detection threshold separates round 43's negatives (`tatr_r43_threshold.py`: four score >= 0.998), so
TATR stays at 0.5. Gate `tables_round44_gate.py` (rules `bc6714c`): arms A img2table, B TATR, C agreement (same shape,
IoU >= 0.5), D both with a high/low confidence flag; bars G1-G5 and H1-H3. Waiting on Gemini's real set (100 proposals:
60 tables, 40 table-like no-table; `C:\AI\Workbench\handoffs\tables_round44\PROMPTS.md`) and optionally the user's
photos of round 43's print pack. A word-alignment check on TATR's tables (VisionBench `table_align.py`: keep a table only when
70%+ of its rows hold text in 2+ columns and text pieces average 4 words or fewer) was designed on round 43 (seen;
`table_align_design.py`): negative pages with a false table 19 -> 3 (all button bars), right tables kept 95 of 97.
Added to round 44 before any run as arms E (TATR + check) and F (img2table plus E's other tables), rules `685eca1`.
Known risks: real tables with wordy cells, button bars. No bar on D's low-confidence false tables: the user decides
after seeing round 44's figure.

**Round 44 result (2026-12-17**, `tables_round44_gate.py` rules `685eca1`; S 96 tables + 72 negatives, R 50 real tables
(12 fully ruled) + 40 real no-table images, no photos). Returned right / negatives with a table (of 112):
A img2table 90.6% S, 50.0% R (16 returned; grid 72.7%, partly ruled 0 of 5), 6 negatives (all IRS tax forms);
B TATR 79.2% S, 50.0% R, 62 negatives; **C agreement 89.8% S, 83.3% R (6 returned), 0 negatives: passes G1-G4, but
finds 12% of real tables (none partly ruled)**; E TATR + word check 79.2% S, 46.4% R, 15 negatives (synthetic 41 -> 6,
mostly stat tiles; real 21 -> 9); F img2table + E 88.5% S, 50.0% R, 19 negatives. D: high 89.2% right (S 89.8, R 5 of
6), low 66.2% (gap 23.0, bar 25), no high table on a negative page, low tables on 63 of 112 negatives (S 41, R 22);
fails H1 (R 83.3, 6 tables) and H2. Speed 0.07 s (img2table), 0.21 s (TATR). Real tables' shape is the open problem:
no arm gets more than half of real tables' rows and columns right. Some real "no table" labels are disputable
(tax forms, a 1973 ferry timetable, menus, a store directory): review cards pending the user's call.
**Review (2026-12-17**, VisionBench `tables_round44_review.py` `c000d65`, the 13 real "no table" pages a reader drew a
table on): the user called 2 tables (r23 ferry timetable, r39 cafeteria menu), 8 form boxes (r30 DS-160 and every IRS
form: still negatives), 3 no table (r37, r43, r46). Dropping r23 and r39 from the negatives (no cell labels, so they
can't be scored as tables): A 6/110 = 5.5% (G3 bar 5%, still fails), B 60/110, C 0, E 13/110, F 17/110, D low 61/110,
D high 0. No arm's pass/fail changes; img2table's false tables are all forms.
**Shipped 2026-12-17 (user's decision): arm C as `ocr(tables=true)`, opt-in** (`tables.py`; parity VisionBench
`tables_ship_parity.py`, 258/258 pages, 2,681 cells identical). This settles img2table's open path: it ships only as
half of the agreement. **Kept open as an idea, to circle back to:** real tables' rows and columns (no arm above ~50%),
partly ruled tables (never found), forms read as tables, and a born-digital PDF text-layer reader (option 3); the
round 43 print-pack photos (set P) were never taken.

**Round 45 (fresh, 2026-12-18**, VisionBench `tables_round45_gate.py` rules `a6aef58`; S 96 rendered tables + 72
negatives, R 46 real tables (15 grid, 31 partly ruled) + 36 real negatives, 91 images labelled blind by Gemini; a Sonnet
yardstick on round 44 got 85.7% of real shapes right against Gemini's 93.9% after the user's review of 11 disputes).
Arms: C0 shipped agreement; H1 IBM Heron layout (tables >= 0.65) -> TATR structure; H2 Hybrid-Clean. Bars: B1 R right
>= 80%, B2 R found >= 40%, B3 negatives with a table <= 5%; ship-if-better (user's rule): more R right tables than C0
(CI > 0), R right >= 70%, B3, S right within 5 points of C0. Result: C0 R found 13.0%, right 5 of 6, S 93.5% (of the 62
it returns), 0 negatives; **H1 R found 63.0%, right 14/29 = 48.3%**, S 85.4%, 1 negative; **H2 60.9%, 13/28 = 46.4%**,
S 87.5%, 0 negatives. Both Heron arms fail B1 and the ship-if-better rule (W2, W4) though they read more real tables
right (CI [3, 15], [3, 13]): **C0 stays.** Heron finds every rendered style C0 misses (booktabs, zebra, invoices).
Caveat for a next try: W4 compares S over the tables each arm returns, which favours an arm that returns fewer. Open:
real tables' structure (detection is no longer the weak part); e.g. a better structure model behind Heron's detection.
**Shipped 2026-12-18 (user's decision): H1 as `ocr(tables="aggressive")`**, a separate opt-in for when the text looks
tabular, its round 45 figures in its note (48% right on real tables). img2table alone was ruled out post-hoc
(`tables_round45_single_arms.py`: same 5 right real tables as C0, +10 wrong). Parity `tables_aggressive_ship_parity.py`
250/250 pages, 126 tables. A better structure reader behind Heron would lift this mode directly.

**OCR line classifier off (shipped 2026-12-18, user's decision).** A side finding of the tables work: RapidOCR's
180-degree line classifier turned upright cells over ("1996" -> "9661"). Screen `ocr_cls_screen.py` on seen sets
ADVANCED (cells +73 / -1); fresh confirm `ocr_cls_confirm.py` (rules `112681e`) PASSED: round 45 table cells +40 / -1
(30 digit phrases, CI [23, 59]), key phrases on 249 photos +8 / -7, text-free 14 non-empty both ways, median 4.41 ->
3.33 s. `ppocr_engine.engine_params` sets `Global.use_cls: False`; parity `ocr_cls_ship_parity.py` 60/60 identical.

## 7. Libraries and code-level options (web-reviewed 2026-12-16)

Checked against the projects' own pages on 2026-12-16, so the waves rest on what is current rather than assumed.

| Option | What it is (verified) | Fits where | Viable? |
| --- | --- | --- | --- |
| **img2table 2.0** (PyPI) | OpenCV-only table finding and extraction: cell boxes, merged cells, DataFrame output; optional extras reuse OCR backends already installed (RapidOCR, EasyOCR, docTR, Surya); describes itself as a lighter, CPU alternative to neural models | Tables, first rung | **Ruled grids: passed a synthetic screen 2026-12-16 after a waived re-run with tilt correction** (end of section 6); real tables untested |
| **Table Transformer** (HF, microsoft) | DETR model, 28.8M params, trained on PubTables1M; loads through the pinned `transformers` | Tables, borderless and merged cells | Yes: small for a model; gates decide |
| **DePlot** (HF, google) | Pix2Struct, chart image → linearised table; `Pix2StructForConditionalGeneration` in `transformers` | Charts and flat 6+ counts | Yes, after checking it loads under the transformers 5 pin |
| **winocr** (PyPI) | Python wrapper over `Windows.Media.Ocr`; sync and async APIs, Pillow and OpenCV inputs, no model download | OCR reader Stage 0; PP-OCRv6 replacement watchlist | **Screened out 2026-12-16**: 20.8% vs 64.3% on r22 photos alone, +0 as an addition |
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
  A["Wave A: re-measure (existing images; model runs, no new images)"] --> B["Wave B: specialists (segment-and-count first, DePlot for chart_to_table, img2table / TATR, OCR readers, diff, masks)"]
  A --> C["Wave C: confidence (X1 separation screen first, X2 reporting, unread_regions)"]
  B --> D["Wave D: fresh-round confirms (user's image budget)"]
  C --> D
  X3["X3 model intake (standing, monthly)"] -.-> D
```

| Wave | Contents | Needs | Decides |
|---|---|---|---|
| A | X4: r33 replay with P2, phase 11 run #5, second frontier model on cached items. Model runs on existing images, no new images. **Runs before any Wave B or C screen.** | CPU nights; frontier answers (D2) | The real size of each gap |
| B | SAM2 segment-and-count first (negative controls, then the r35 6+ ceiling check), DePlot Stage 0 (for `chart_to_table`), img2table then TATR Stage 0, winocr and Surya Stage 0, DINOv2 diff screen, masks/cutouts | Licence checks, CPU | Which specialist models earn a fresh round |
| C | X1 separation screen, then logprobs (equivalence) and calibrators on fixed fit/test pairs; X2 confidence reporting; `unread_regions`, `degraded_text` | Code + cached data | Whether confidence separates right from wrong |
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

## 10. Decisions

**User's decisions (2026-12-16):**
- **No image hand-off.** Tools return a confidence value; no crop, `look_here` or escalation to another model. The
  former D1 (routed accuracy on the scoreboard) and D2 (hand-off target) are dropped with it.
- **Specialists before confidence work** (the reorder in section 8), and the plan's other revisions: X1's fixed
  fit/test pairs, negative controls first for segment-and-count, Wave A described as model runs on existing images.

**User's decisions (2026-12-17):**
- **Dependability bar for X1/X2: 95%**, one tier (section 4, X2). Asked whether `query_image` should become yes/no
  only: no. Rephrasing open questions as yes/no already failed (+3.6, Plan 3), and yes/no is where the false "present"
  bias is worst (42% on C4); selective answering at a fixed bar is the route to dependable answers instead.

**Answered (the user, 2026-12-16):**
- **D1. Scoreboard:** yes, a confidence-separation column (accuracy above vs below the threshold) beside raw par for
  the 🔻 rows, once Wave C has a result.
- **D2. Second frontier model:** Gemini, run by the user in Antigravity. Blind workspaces and paste-in prompts are in
  `C:\AI\Workbench\handoffs\wave_a_gemini\PROMPTS.md` (VQA r29 240 questions, OCR r22 154, blur confirm 89, counts
  r33/r35 531); built by VisionBench `wave_a_gemini_prepare.py`, scored by `wave_a_gemini_collect.py` with the Sonnet
  baselines' own scorers. The blur part has one model read all 89 confirm images (the single-subset fix).
- **D3. Fresh rounds:** as few images as will pass, proposed and labelled by Gemini in Antigravity. Template with
  minimum sizes per candidate: `C:\AI\Workbench\handoffs\wave_d_fresh_round\PROMPT_TEMPLATE.md`.
- **D4. Surya:** check it. Checked 2026-12-16 (repo README and `MODEL_LICENSE`): code Apache-2.0; weights under a
  modified OpenRAIL-M ("AI PUBS OPEN RAIL-M LICENSE (MODIFIED)"). Free below $5M revenue and $5M funding, and for
  personal or research use above that; a paid licence otherwise. Two clauses matter for shipping it in a public
  server: use is barred for anyone offering a product that **competes** with Datalab's (no personal or research
  carve-out), and a share-alike clause reaches "the Output and any derivatives". Runtime: the `surya-ocr` client
  starts llama-server on CPU (about 1.4 GB GGUF, 689M parameters; Windows not documented). **Stage 0 for benchmarking
  is fine as personal research use; shipping it in FusionVisionMCP is the user's call after Stage 0**, with the
  competing-product clause in view. winocr has no such question.
- (Former D5, priority: settled by the reorder above.)
