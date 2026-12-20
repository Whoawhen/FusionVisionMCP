# Chinese-model ship gates (opened and closed 2026-12-20)

**Closed 2026-12-20 by the user, with nothing shipped.**
- **Failed:** G1 (`query_image`), G4 (charts) and G5 (tables).
- **Partly failed:** G6. The busy hint failed, so Moondream2 stays.
- **Skipped:** G2 and G3, because there was no evidence they would beat LFM2.5.
- **Passed:** G7. It was not shipped: with LFM2.5 still loaded, it would add a second VLM for a few points, and its 8
  counting controls were never run.
- **Kept models:** the Chinese models already shipped stay (PP-OCRv6 and the rest).
- **The rule:** it remains a preference, not a bar.
- **Open idea, never run:** a routed `query_image`, with Qwen on text, name and count questions and LFM2.5 on object and
  yes/no questions. It would need a fresh round, would load both models (about 6 GB more), and only then would G6's
  S + P and G7 come at no extra model.

The results are in each gate's section below.

**Decision (user, 2026-12-20):** the no-Chinese-models rule becomes a preference. "Since I have Chinese models in play I
can't retire anyway. Go ahead and ship test anything that has potential, and let's see what goes."

Under a preference, a tie or near-tie goes to the non-Chinese option, and a clear measured win can ship. The licence
exclusions in `Potential_Chinese_Models.md` §7 stay: yoloe, Rex-Omni, HunyuanOCR, Depth Anything Large/Giant and Q-Align.

The screens and the reason for each gate are in [Potential_Chinese_Models.md](Potential_Chinese_Models.md).

**Rules for every gate:**
- Every gate runs on a set the candidate has never seen.
- A gate's rules are committed (VisionBench script docstring, plus the gate's section here) before its run.
- Runs are single shot, with no re-runs under changed settings.
- Strict CPU (`llama-b13132`, 0 GPU layers asserted on every launch), using `benchmarks/llama_cpu.py`. That file is the
  screen harness's server wrapper, extracted verbatim.
- A pass makes the change shippable. Shipping, which means a `llama-server` lifecycle under `MemoryManager`, is the
  user's call.

## Gates

| Gate | Slot | Candidate | Set (unseen by it) | Status |
| --- | --- | --- | --- | --- |
| **G1** | `query_image` answers + its presence check | Qwen3-VL-4B Q4_K_M | round 32, 916 questions | **FAILED** 2026-12-20 (P3), see below |
| G2 | default `caption` prose | Qwen3-VL-4B | the 280 caption confirm images + `coco_chair2` | **skipped** 2026-12-20 (user), see G1 result |
| G3 | `ocr`'s model reading (`lfm_read`) | Qwen3-VL-4B | the OT0 gate's 625 pages + the 89 real-blur `pool_confirm` images, minus every screened page | **skipped** 2026-12-20 (user), see G1 result |
| G4 | real charts (new opt-in) | PaddleOCR-VL-1.8 | `charts_round46` charts and non-charts the screen did not use (23 + 15) | **FAILED** 2026-12-20 (B1, B2) |
| G5 | real tables (`tables="aggressive"` reader) | DeepSeek-OCR behind Heron | `tables_round45`: 26 real tables + 26 real negatives the screen did not use, + 72 synthetic negatives | **FAILED** 2026-12-20 (B1, W1, W2) |
| G6 | `measure_framing`'s three Moondream2 jobs: subject naming, busy hint, critique prose | Qwen3-VL-4B | K3's sets (270 / 77 / 50 + 100 photos) | S and P **pass**, B **FAILED** 2026-12-20: Moondream2 not retirable |
| G7 | `count_objects`' LFM2.5 prompts (`lfm_check`, `count_agreement`) | Qwen3-VL-4B | the C1/C2 gates' pairs (round 33 photos minus the 40 screened, round 35 flat, 300) | **PASSED** 2026-12-20 (controls not run) |

Retirement, if the gates pass:
- **LFM2.5-VL ONNX** (8.7 GB peak) needs G1, G2, G3 and G7.
- **Moondream2** needs G6.
- **LFM2.5 bf16 `deep`** needs its own comparison after G2.
- LFM3 stays, for C1 counting and the C3 crop check.

## G1: `query_image` on round 32

Script: VisionBench `benchmarks/cm_gate_vqa_r32.py`. Its docstring is the binding copy.

- **Arm:** `Qwen/Qwen3-VL-4B-Instruct-GGUF` @ `1cd86afb9a95` (Q4_K_M, with the Q8_0 projector), 12 threads,
  greedy, image long edge at most 1024 px, 128 answer tokens.
- **Routing:** shipped's NE routing, unchanged. Round 32's cached OCR reading is quoted on text lookups. On unrouted
  What/Which/Who/Where questions, Qwen itself asks the presence check. These are the round 34 screen's prompts;
  nothing was picked on round 32.
- **Baseline:** shipped's recorded round 32 answers from LFM2.5-VL-3B ONNX.
- **Grading:** `grade_r32_auto` (strict v1, and v2 with Gemini's accept lists). Qwen's v2 flips go to the user's
  review page. Shipped's flips use the user's existing round 32 verdicts.

**Pass, on the reviewed figures (all five must hold):**

| | Rule |
| --- | --- |
| P1 | Overall gain, with a paired bootstrap 95% CI above 0 |
| P2 | Premise questions (no text + no object) no worse |
| P3 | Every type with n ≥ 30 at least −2.0 points |
| P4 | Median per question (with its presence check) ≤ 8.0 s |
| P5 | Errors ≤ 1%, and 0 leaked think |

Round 34 showed colour at −5.1, so P3 may bind there. P3 is plan B's existing floor; it was not loosened for this
gate. A P3-only failure is reported as such, for the user to weigh.

### G1 result (2026-12-20): FAILED on P3

916 questions, 0 errors, 0 leaked think, 2.66 s median, presence asked 317 times. Figures are auto-graded; the 22
flipped answers were not reviewed, because no review can change the verdict.

| Check | Result | Pass |
| --- | --- | --- |
| P1 overall (v1 + verified) | 84.9 vs 79.3, +5.6 (CI 2.9 to 8.5) | yes |
| P2 premise (n 229) | 86.9 vs 82.1, +4.8 | yes |
| P3 types n ≥ 30 at ≥ −2.0 | object −15.3 (n 124), yes/no −5.2 (n 77), no_text −2.6 (n 112) | **no** |
| P4 median ≤ 8 s | 2.66 s | yes |
| P5 errors, leaks | 0, 0 | yes |

**Why the review can't help.** No flip is a yes/no or no_text question. Even if all 17 object flips were accepted,
object would still be about −1.6.

**Where Qwen is ahead:**
- text +15.9 (n 320)
- count +17.6 (n 34)
- no_object +11.9
- colour +4.8
- screenshots +17.2
- charts +13.0
- documents +9.2

**Where it is behind:**
- object −15.3. Many of its object answers are long descriptive sentences ("Based on the visual evidence in the
  image, ...") that the grader does not credit.
- game UI −4.3
- photos −2.2
- AI-generated images −5.6

**Consequence.** `query_image` stays on LFM2.5, so **LFM2.5 ONNX cannot retire** under this plan. G2, G3 and G7 now
measure whether Qwen is worth taking on as a second VLM for those jobs, not whether it can replace LFM2.5.

**G2 and G3 skipped (the user's call, 2026-12-20): "skip them unless we have evidence they will be stronger than the
models they would replace."**
- *G2:* Qwen's captions were never screened.
- *G3:* the blur screen's baseline was PP-OCR alone, not LFM2.5's reading, so Qwen's 65.6% (25 images) is not
  comparable with shipped's 62.2% (89 images). Photo OCR tied, 82.5 vs 82.5.
- *G7 kept:* its veto is the same "Is there X?" question, where Qwen said yes to absent things 2.3% vs 17.6% (round
  39) and 4.4% vs 41.9% (C4).
- *Queue order:* G6, G4, G5 and G7 now run in one sequential queue (`run_rest.ps1`). The earlier per-gate queues
  could not see each other's wrapper shells.

**An idea, not run.** A routed arm could send text, name and count questions to Qwen and keep object and yes/no
questions on LFM2.5. That is a new arm and would need a fresh round.

## G2: default `caption` prose

Script: VisionBench `benchmarks/cm_gate_caption.py`. Its docstring is the binding copy.

**Why the bar is non-inferiority.** The reason to move the caption is consolidation. One Qwen3-VL-4B serving
`query_image`, `caption`, `lfm_read` and the count prompts would let LFM2.5 ONNX retire. A caption gain on its own is not
the aim.

**Setup.**
- **Prompt and decoding:** shipped's prompt ("Describe only what is clearly visible in this image."), greedy, at most
  768 tokens.
- **Baseline:** shipped's recorded LFM2.5 ONNX captions on the same images.
- **Scorer:** the default-slot scorer, unchanged. It measures key-fact recall with the cached OCR line added to both,
  matched-length recall, and CHAIR on COCO.

**Tune (120 tune images).** Two image arms: long edge at most 1024 px, and at most 768 px.
- An arm is viable if its median caption time is ≤ 12 s and its raw recall is ≥ shipped's − 1.0.
- The higher-recall viable arm is picked. If neither is viable, G2 stops.

**Confirm (280 confirm images + `coco_chair2`, 300 fresh COCO photos).** All five must hold:

| | Rule |
| --- | --- |
| C1 | Raw recall ≥ shipped's, with the CI's lower bound ≥ −2.0 |
| C2 | Matched-length recall ≥ shipped's − 1.0 |
| C3 | CHAIR-i and CHAIR-s each ≤ shipped's + 1.0 |
| C4 | Median caption + OCR time ≤ 15 s |
| C5 | 0 errors and 0 leaked think |

Qwen's Stage 0 caption median was 17 s at 1024 px, so C4 is the likely binding rule.

## G3: `ocr`'s model reading (`lfm_read`)

Script: VisionBench `benchmarks/cm_gate_lfm_read.py`. Its docstring is the binding copy. Like G2, it is a
non-inferiority test for consolidation.

**Setup.**
- **Where Qwen reads:** only where the PP-OCR + sharpened reading is non-empty, as shipped. It gets src's
  `OCR_LFM_PROMPT`.
- **Merge:** both arms use src's `lfm_extra_lines` (OT0 plus the repeat drop). The shipped arm merges LFM2.5's cached
  replies from the OT0 gate and the blur confirm.
- **Exclusions:** every page the screen showed Qwen is left out: 40 r22 photos, 10 text-free images and 25 blur
  images. That leaves 114 r22 photos, 155 text-free images, the five control sets, and 64 blur images.
- **No heavy blur:** none of the remaining 64 blur images is heavy, because the screen used all 9. A heavy-blur gain
  cannot be claimed from G3.

**Pass (all six must hold):**

| | Rule |
| --- | --- |
| L1 | r22: gained − lost ≥ 0 on any-answer, ≥ 3-annotator and written-only recall |
| L2 | Controls ≥ shipped − 0.5 points (`rendered_jpeg` − 1.0), and 0 text-free images newly non-empty |
| L3 | Exact-duplicate added lines ≤ 10%, and added lines per page ≤ shipped's + 1.0 |
| L4 | Real blur phrase recall ≥ shipped's − 1.0 |
| L5 | Median Qwen call ≤ LFM2.5's cached median |
| L6 | Errors ≤ 1%, and 0 leaked think |

A dry run with LFM2.5's own replies as the candidate reproduced shipped on every figure.

## G4: real charts

Script: VisionBench `benchmarks/cm_gate_charts.py`. Round 46's bars and scorer are used unchanged; only the arm is
new.

**Setup.**
- **Arm:** PaddleOCR-VL-1.8, prompted with "Chart Recognition:".
- **Set:** 23 unseen charts (5 bar, 4 hbar, 6 grouped, 2 stacked, 6 pie) and 15 non-charts. No line chart is left,
  because the screen used all 3.
- **Baseline:** LFM2.5's cached replies on the same charts.

**Bars (all four must hold):**

| | Rule |
| --- | --- |
| B1 | Values right ≥ 75%, with the CI's lower bound ≥ 65% |
| B2 | Charts fully right ≥ 50% |
| B3 | At least as many values right as LFM2.5 |
| B4 | Median ≤ 10 s per chart, and no chart over 60 s |

Routing (CLIP's type, and whether non-charts get numbers) is reported but decides the design, not the verdict.

### G4 result (2026-12-20): FAILED

23 charts, 0 errors, 9.5 s median (13.1 s max).

| Bar | Result | Pass |
| --- | --- | --- |
| B1: values ≥ 75%, CI low ≥ 65 | 65.5% (CI 48.2 to 80.1) | no |
| B2: charts fully right ≥ 50% | 21.7% | no |
| B3: ≥ LFM2.5 | 65.5% vs LFM2.5's 33.4% (+32.1, CI 9.2 to 51.3) | yes |
| B4: speed | yes | yes |

- **Values right, by kind:**
  - bar 88.2 (n 5)
  - stacked 73.8
  - pie 69.4
  - grouped 61.2
  - hbar 46.7
- **Labelled charts:** 78.4% of values right. **Read off the axis:** 61.3%.
- **Non-charts:** 11 of 15 got numeric rows from it, so a chart mode would need a router in front.

It is far better than LFM2.5 but short of the bar.

## G5: real tables

Script: VisionBench `benchmarks/cm_gate_tables.py`.

**Setup.**
- **Arm:** DeepSeek-OCR reads Heron's best `table` box at ≥ 0.65, padded by 2%. Its reply is parsed into cells, and
  a page counts as returning a table when the parse is at least 2 × 2.
- **Baseline:** shipped `tables="aggressive"` (H1), cached from round 45. It gets 7 of the 26 right.
- **Scorer:** round 43's rule, applied to text cells.
- **Set:** 26 unseen real tables, of which Heron boxes 16. Negatives are 26 real pages plus round 45's 72 synthetic
  negatives.

**Bars, round 45's.** All three must hold:

| | Rule |
| --- | --- |
| B1 | Returned tables right ≥ 80% |
| B2 | Real tables found ≥ 40% |
| B3 | Tables on ≤ 5% of negative pages |

**Ship-if-better, if a bar fails.** All three must hold:

| | Rule |
| --- | --- |
| W1 | More right than H1, with the paired CI above 0 |
| W2 | Returned tables right ≥ 70% |
| W3 | B3 holds |

Round 45's W4 (synthetic boxed tables) cannot be scored for a text-only reader, so it is not applied.

### G5 result (2026-12-20): FAILED

26 real tables, 98 negatives, 0 errors, 14.2 s median.

| | DeepSeek-OCR behind Heron | Shipped H1 |
| --- | --- | --- |
| Tables found | 15 (57.7%) | 16 (61.5%) |
| Tables right | 8 | 7 |
| Returned tables that were right | 53.3% | 43.8% |
| Negatives given a table | 0 | 1 |

- **Bars:** B1 (returned right ≥ 80%) fails; B2 and B3 pass.
- **Ship-if-better:** W1 fails (difference in tables right +1, CI −3 to +5); W2 (returned right ≥ 70%) fails.
- **Partly ruled tables:** right 6 vs 4. **Fully ruled grids:** right 2 vs 3.

## G6: `measure_framing` (Moondream2's last three jobs)

Script: VisionBench `benchmarks/cm_gate_framing.py`. It re-runs Gate K3's three decisions, which LFM2.5 failed on
2026-11-03, with Qwen as the candidate. The question texts are the shipped ones, unchanged. **Moondream2 retires only
if all three pass.**

| | Job | Set | Pass |
| --- | --- | --- | --- |
| S | Subject naming | K3 confirm + box2, 185 photos with a subject | Paired CI on the IoU ≥ 0.5 rate (Qwen − Moondream2), lower bound > −5, with median ≤ Moondream2's + 3 s |
| B | Busy background | K3's 77 photos with your own busy calls | Paired CI on balanced accuracy, lower bound > −5, with median ≤ Moondream2's + 3 s |
| P | Prose critique | Tune 50, then confirm 100 | Tune picks the best arm passing K3's four guards (see below). Confirm passes if raw F1 (pick − Moondream2) has a CI lower bound > −2 and the guards still hold |

**How S is scored.** The tool's box rule is `first`, as shipped. Both namers' names are grounded again by Florence-2 in
the same run.

**The three prose arms:** `CRITIQUE_Q`, K3's `P2_Q`, and K3's `HINT` + `P2_Q`.

**K3's four guards**, each against Moondream2:
- matched-length F1 at least as high;
- image-specific gap no more than 2 points lower;
- placement contradictions no more than 5 points higher;
- median time no more than 3 s slower.

**P's bar changed from K3's.** K3 asked for a better critique, with the CI above 0. G6 asks for non-inferiority, because
the aim is retirement.

### G6 result (2026-12-20): S and P pass, B fails, so Moondream2 is not retirable

0 errors, 0 leaked think.

| Job | Qwen3-VL-4B | Moondream2 | Bar | Pass |
| --- | --- | --- | --- | --- |
| S, subject IoU ≥ 0.5 (185 photos) | 83.2% | 84.3% | −1.1, CI −4.9 to 2.7 (low > −5) | yes |
| B, busy background, balanced accuracy (77) | 65.7% | 75.2% | CI −17.8 to −1.1 (low > −5) | **no** |
| P, prose, raw F1 (confirm 100, arm Q1 = `CRITIQUE_Q`) | 18.2 | 18.0 | +0.2, CI −1.4 to 1.8 (low > −2); all four guards hold | yes |

**Speed:** subject naming 3.5 s vs 9.4 s; busy 3.3 s vs 9.0 s; prose 6.1 s vs 9.9 s.

**Why B fails.** Qwen calls a background busy far less often (23.4% yes). The busy hint is opt-in
(`check_background`).

## G7: `count_objects`' two LFM2.5 prompts

Script: VisionBench `benchmarks/cm_gate_count_checks.py`. These are LFM2.5's last jobs in `count_objects`:
`lfm_check` (the veto, presence and rescue questions) and `count_agreement` (LFM2.5's own count). With G1, G2 and G3,
G7 decides whether LFM2.5 ONNX can retire.

**What runs.** It replays the C1/C2 gates' pairs, with detector rows and LFM3's box counts taken from cache:
- round 33 photos, minus the 40 pairs the screen showed Qwen;
- round 35 flat images, 300 pairs.

For each pair, the shipped decisions are recomputed twice, swapping only the replies: `lfm_check`, then C1's fusion.
Qwen answers src's `COUNT_CHECK_COUNT` and `COUNT_CHECK_PRESENCE` once each, using the G1 settings and 16 new tokens.
Its presence reply serves both the veto and the rescue, because those are the same prompt. The replies are read by
src's `_reply_count` and the gates' yes/no parsers.

**Pass, per set** (round 33 and round 35 each):
- **K1**: the exact rate of the reported count is at least LFM2.5's minus 1.0 point, and the zero rate on truth-0
  pairs is at least LFM2.5's minus 2.0 points.
- **K2**: C2's rule (agree exact at least 15 points above disagree, each bucket n ≥ 20) holds with Qwen's count reply
  against the Qwen-path count, on pairs with truth ≥ 1.
- **K3**: errors are at most 1% of calls, with no leaked think.

**Not re-run here, and required before any ship:** the 8 counting negative controls, run through the full server.

### G7 result (2026-12-20): PASSED (8 counting controls not run)

982 calls, 0 errors, 0 leaked think. The LFM2.5 arm reproduced C2's reported count on every pair.

| Set | Exact, Qwen vs LFM2.5 | Absent counted 0 | `count_agreement`, agree / disagree exact (Qwen) | Same, LFM2.5 |
| --- | --- | --- | --- | --- |
| r33 photos (191; 67 absent) | 54.5 vs 53.9 (CI −1.0 to 2.6) | 32.8 vs 31.3 | 79.3% (n 92) / 28.1% (n 32), gap 51.2 | 84.5 / 27.5, gap 57.0 |
| f35 flat (300; 100 absent) | 79.3 vs 78.0 (CI −0.7 to 3.3) | 93.0 vs 88.0 | 89.7% (n 136) / 35.9% (n 64), gap 53.8 | 87.8 / 44.9, gap 42.9 |

- **Present objects zeroed:** the same counts as LFM2.5 (r33 2 of 124, f35 11 of 200).
- **Changed reported counts:** 5 pairs on r33, 15 on f35.
- **What the gain is.** It is small and real: flat absent objects +5.0, and a cleaner agreement signal on flat. The
  photo count-exact difference is within noise.
- **What shipping it would cost.** G1 failed, so LFM2.5 stays loaded for `query_image` and `caption`. Moving these
  checks to Qwen would add a second VLM (6.1 GB peak) to `count_objects` for this gain. The 8 counting negative
  controls must pass through the full server first.
