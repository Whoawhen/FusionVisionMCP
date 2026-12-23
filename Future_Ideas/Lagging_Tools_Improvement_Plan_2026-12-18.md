# Lagging tools: new directions beside the 2026-12-18 plan

Status (2026-12-18): **approved (decisions in section 5), nothing run.** This is an **addendum** to the
approved [Improvement_Plan_2026-12-18.md](archive/Improvement_Plan_2026-12-18.md) (Tracks C, S, T, N, M, decisions in its
section 12). It does not change that plan's order or any of its six decisions. It holds only the ideas that are new,
each with a verdict and, where it survives, a Stage 0 with its bar fixed here before any run.

## 0. Review, 2026-12-18 (before any build)

The first draft proposed six directions and an 8-week order. It was checked against `src/`, [docs/history.md](../docs/history.md),
the approved plan, [Handoff_And_Specialists_Plan.md](Handoff_And_Specialists_Plan.md) and the project memory. What
changed, so the reasons stay visible:

- **Its execution order is withdrawn.** It put the Track S profile before the round 34 `answer_confidence` confirm,
  which reverses the user's decision 1, and it dropped approved steps 2 (row join and error mining), 6 (Track T) and
  10 (Track M). New steps now slot into the approved order (section 4).
- **The track table was misattributed.** Tracks C, S, T, N and M are in `Improvement_Plan_2026-12-18.md`, not in the
  Handoff plan. Gaps are in points, not percent. The photo count (64.5%) is the r33 replay *with* C1/C3/P2, not before
  P2. The caption's 77.1% is a label ceiling, not a Gemini figure.
- **Direction 1 (flat geometry counter) is kept, reshaped.** It is close to two recorded failures, but it defines "one
  mark" in a way neither tried. Changes: SAM2, not SAM 3 (SAM 3 has no promptless "segment everything" mode, and as a
  counter it returned 0 on simple synthetic shapes); LFM3's own boxes, not CLIP, say which shape class is the object
  (CLIP on mask crops was what failed the segment-and-count controls); controls first; a bar that counts breakage,
  because the chart colour counter broke 44 shipped-exact items. Section 1.
- **Direction 2 (OCR multi-scale + super-resolution) is dropped.** Section 3.
- **Direction 3 (text VQA route) is kept, reshaped.** It starts with a zero-compute split of the misses, which decides
  whether a route can help at all, and it never changes the LFM2.5 prompt. Its model shortlist was replaced: LayoutLMv3
  is CC BY-NC-SA, and Donut is a document image model that the OCR-TextVQA plan already set aside (no scene text).
  "Round 22 text questions" was wrong: round 22 is the OCR photos confirm; the cached VQA text questions are on rounds
  29, 31 and 32. Section 2.
- **Direction 4 (skip rules) is folded into Track S step 2 and corrected.** Two of its four rows were wrong and one is
  closed by decision 4. Section 3.
- **Direction 5 (`confidence.py` now) is dropped.** The approved plan (Track C item 4) builds the shared module only
  once a second calibrator passes, and `Lfm3OnnxBoxCounter.answer_with_probs` is already Track C item 1.
- **Direction 6 (Track N order) is dropped as a duplicate.** Decision 5 already sets it: mask export, then the image
  diff, then the anatomy Stage 0.

## Where the lagging rows stand

Phase-11 run #5 (2026-12-16, a seen set) unless noted, from the approved plan's section 2.

| Row | Now | Frontier / ceiling | Gap (points) | Candidate in hand |
| --- | --- | --- | --- | --- |
| `count_objects`, flat 6+ | 40.0% (r35) | Gemini 95.6% | -55.6 | section 1 CLOSED (Stage 0 fail, 2026-12-18) |
| `count_objects`, vector charts | 51.5% (r35) | Gemini 98.5% | -47.0 | section 1 CLOSED (Stage 0 fail, 2026-12-18) |
| `ocr`, heavy blur | 62.2% key phrases | Gemini ~97% (upper bound) | about -35 | none; `degraded_text` (Track C) says so |
| `query_image`, text questions | 71.0% | Gemini 94.2% (all kinds) | about -23 | section 2 |
| `count_objects`, photos | 64.5% (r33 replay, C1/C3/P2) | Gemini 86.6% | -22.1 | Track C count confidence |
| `query_image` overall | 85.2% contained | Gemini 94.2% strict | -13.0 (graders differ) | Track M |
| `ocr`, photos | 78.6% answers read (r22) | Gemini 87.0% | -8.4 | Track M |
| `caption` | 72.0-73.0% | label ceiling 77.1% | about -4 | Track M |

Latency (median): `count_objects` 15.4 s, `caption` 14.9 s, `ocr` 9.9 s. That is Track S, profile first.

## 1. Flat and chart counts: one shape class, counted by geometry (Stage 0 only)

**Why it is worth one cheap look, given the record.** Three earlier definitions of "one mark" failed: same-colour
regions (2026-12-07: fixed 4 of 38 misses, broke 44 exact items; shapes of one class are not one colour), SAM2
segments named one by one with CLIP (2026-12-16: negatives 1/8 and 4/8, the spotted ball as "ball" 16, positives
1/10; CLIP on crops rejected true petals and accepted the ball's spots), and LFM3's boxes (shipped, 40.0% on 6+). The
untried definition: *the marks are the segments that look like each other*. Round 35's 6+ items are mostly repeated
identical shapes (stars, rays, rings, crosses, legs, squares, flags), which is exactly what self-similarity groups,
and it needs no per-crop naming.

**The arm, fixed here:**

1. **Trigger:** the router's flat path, and the shipped count (after C1) or LFM3's box count is 4 or more. Below that
   the shipped count stands untouched: the colour counter's breakage was mostly on items that were never targets.
2. **Segments:** SAM2's automatic mask generator (Meta, Apache-2.0, already loaded for `spatial_relations`), at the
   settings `wave_b_segcount_controls.py` used, masks cached once per image so the grouping rule can be replayed for
   free. Then the shipped envelope and nested filters.
3. **Grouping:** per mask, scale-free shape descriptors (solidity, circularity, aspect ratio, Hu moments) plus log
   area; two masks join a class when every descriptor is within a tolerance and areas within 1.5x. Tolerances are
   picked on the 10 positive controls only, then frozen before r35 is scored.
4. **Which class is the object: LFM3's boxes, not CLIP.** The class whose members' centres fall inside the most of
   LFM3's boxes for that name. LFM3 already points at the right thing on most 6+ misses; it mostly miscounts it. Ties,
   or no class covering at least half of LFM3's boxes, keep the shipped count.
5. **Count:** members of that class. It replaces the shipped count only when the two differ and the class has 4+
   members; otherwise shipped stands.

**Order and bars (stop at the first miss):**

- **Controls first, `neg_spotted_ball` before anything.** All 8 negatives under both the fixture and the literal
  names, and the 10 positives: no control worse than the shipped flat path. The known risk is stated: the ball's spots
  are many similar circles, and only step 4 (LFM3 pointing at the ball, not at a spot) keeps them out.
- **Ceiling check on round 35's cached rows** (LFM3 boxes are cached; only SAM2 runs). No oracle. Bar, the same size as
  the chart colour counter's: fixes at least 8 of the flat 6+ and chart misses, breaks at most 2 shipped-exact items
  across all of r35, flat absent objects unchanged (88.0%). Time reported (expect several seconds of SAM2 on CPU per
  triggered image); a budget of +10 s median on triggered images.
- **Round 35 is seen** (C1 was gated on it), so a pass earns only a fresh flat round. That round can double as the
  flat count confirm decision 2 left open, so one image budget answers both.

**Expected ceiling, stated honestly:** touching marks (rays joined to a disc, overlapping rings) merge into one mask,
and nested shapes undercount, the same failure the Florence-2 flat path has. Charts gain little: only about 12 of 68
chart items ask for data marks. A Stage 0 fail closes the flat 6+ row until Track M brings a model.

**Stage 0 closeout (2026-12-18): FAILED / CLOSED.**

- **Script and artifacts:** `VisionBench/benchmarks/stage0_flat_geometry.py`,
  `VisionBench/benchmarks/results/stage0_flat_geom_controls_masks.jsonl`,
  `VisionBench/benchmarks/results/stage0_flat_geom_controls.json`.
- **Controls result:** negatives held (`8/8` fixture, `7/8` literal, 0 regressions; `neg_spotted_ball` held at `1`
  fixture and `19` literal via the 50% box-coverage guard), but positives regressed from shipped `9/10` to `6/10` on
  both prompt sets (6 regressions across `dense_grid30`, `row5_overlap30`, and `ring8_overlap40`).
- **Root cause:** `dense_grid30` (`30 -> 27`) was caused by fixable descriptor/mask edge cases (`hu_log[1]` jumping to
  `0.0` for exact circles where `|hu[1]| <= 1e-12`, and stray disconnected SAM2 mask pixels dropping solidity). However,
  `row5_overlap30` (`5 -> 4`) and `ring8_overlap40` (`8 -> 6`) are fundamental: partially occluded instances form a
  different shape class from unoccluded/doubly-occluded instances, so selecting the majority shape class systematically
  undercounts LFM3's exact counts.
- **Ceiling and latency:** SAM2 CPU mask-generation took **20.2 s median** per image (2x the `+10 s` budget). On cached
  `flat_round35` rows, only 21 `flat 6+` / vector-chart misses trigger (`>= 4`): 7 undercounts and 14 overcounts, so
  adding an undercount guard (`class_size > shipped_count`) caps fixes at `<= 7`, below the pre-registered `>= 8` bar.
- **Verdict:** stopped at the Controls Gate per rule. Section 1 is closed until Track M brings a stronger model.

*(Opus 5.5 for the rules commit and reading; the replay script to this spec can go to Sonnet 5.5, new session +
handoff.)*

## 2. Text questions in `query_image`: find out where they are lost first

**Step 2a, zero compute (fold into the approved step 2, error mining).** DuckDB over the cached text-question rows
(run #5, rounds 29, 31 and 32; `context_used` where the run recorded it, else rebuilt with `analysis.vqa_ocr_quote`,
which is pure text). Each wrong answer goes in one of four bins:

| Bin | Meaning | What could help |
| --- | --- | --- |
| not read | the gold answer is not in the full OCR reading | a better reader (Track M), nothing here |
| read, not quoted | in the reading, cut by the 160-word excerpt | the excerpt rule (a fresh round; NE shipped there) |
| quoted, answered wrong | in the context LFM2.5 was given, and it still missed | this section |
| grader | the answer is right and the grader misses it | the grader, not the server |

The 7-point gap between OCR photos (78.6% answers read) and text questions (71.0%) suggests the third bin is real but
small. **Go/no-go:** step 2b runs only if "quoted, answered wrong" is at least a third of the misses and at least 15
items across rounds 31+32. Otherwise this section closes with the split recorded.

**Step 2b, an extractor that answers only when it is sure.** For typed questions (price, date, time, year, phone,
number, a count of something written), a deterministic extractor over the OCR spans the answer was given: candidates
of the asked type, ranked by distance to the question's anchor words on the page. It **replaces LFM2.5's answer only
when exactly one candidate fits**; otherwise the LFM2.5 answer stands. No prompt, suffix or routing regex changes
(section "Not in this plan"). A small extractive reader over the OCR text (non-Chinese, permissive licence, CPU) is a
Stage 0 *after* the rule arm, and only if the rule arm leaves most of the bin unrecovered.

**Bar, fixed here:** develop on round 31, test on round 32 (a split no earlier VQA gate made): net at least +5 on
text questions, at most 1 answer lost elsewhere. `answer_confidence` takes the prompt route as an input, so an
extractor answer gets no probability (the field says why) unless the calibrator is refitted and re-checked. A pass is
then confirmed on a fresh round before "shipped".

*(2a: Opus 5.5, inside approved step 2. 2b: Opus 5.5 rules; code to spec Sonnet 5.5, new session + handoff.)*

## 3. Folded in or dropped

**OCR multi-scale with super-resolution: dropped.**

- Upscaling has been tried: a 1.5x upscale in the detector sweep, and an upscale arm among the 12 in the blur plan's
  B2. Neither gained.
- Point-OCR crop re-readers gave +0 items on TextVQA.
- Super-resolution is a restorer. Restorers are closed (Restormer: +0.8 at ~41 s a page; the "no restorers" rule in
  the approved plan's section 10).
- The named model family is out: ESRGAN and Real-ESRGAN come from Chinese labs (CUHK / SenseTime, Tencent ARC). An SR
  model "trained on synthetic blur" is a training run, which waits for the "good" bar.
- The trigger is out too: a Laplacian blur flag failed with 36% false "sharp".

Heavy blur stays an honesty problem (`degraded_text`, Track C item 3) and a model-intake problem (Track M), not a
pipeline one.

**Skip rules: folded into Track S step 2 as candidates, corrected.** None is chosen before the profile; each is an
output-changing screen under decision 4 (no more than 0.5 points down on the named cached sets).

| Draft row | Verdict |
| --- | --- |
| `count_objects`: skip LFM3 when the detector count is 1 and its score > 0.8 | **Kept as a candidate.** Photos only (the score is Grounding DINO's). Bar on r33; it must also not lower the r40 present 1-2 figure. |
| `count_objects`: skip C3/P2 when agreement is true and scores > 0.7 | **Removed.** C3 runs only on disputed counts, so "agreement true" never reaches it. P2's score half already fires only under 0.55; above it, SAM 3 is asked, and that half made 23 of P2's 33 fixes. Skipping it changes P2's trigger, which is a fresh P2 round, and decision 4 keeps P2's cost. |
| `caption`: skip `lfm_read` when OCR confidence is high | **Moved to `ocr`.** `caption`'s text line already passes `lfm_read=False`; `lfm_read` runs only in `ocr`. The approved plan's Track S step 2 already lists this candidate. |
| `caption`: skip deep tiles under 512 px | **Removed.** `deep` is opt-in and not in the latency figures, and LFM2-VL's processor does not tile an image of 512 px or less, so the skip changes nothing. Check the processor output once before re-raising it. |

**`confidence.py` now: dropped.** Approved Track C item 4 stands: build it when a second calibrator passes.

**Track N order: dropped.** Decision 5 stands.

## 4. Where the new steps go in the approved order

The approved section 9 is unchanged; the new pieces attach to it:

| Approved step | Addition from this plan |
| --- | --- |
| 1. `answer_confidence` confirm on round 34 | none |
| 2. `crowd_range` row join + error mining | **+ section 2a**, the text-question miss split (zero compute) |
| 3. Track S profile | profile also times SAM2's mask generator on ~10 r35 flat images, for section 1's budget |
| 5. Track C count confidence | none; section 1's fresh flat round, if earned, is its flat confirm too |
| after 6. Track T go/no-go | **+ section 1 Stage 0** (controls, then the r35 ceiling check) |
| after 6 | **+ section 2b** if 2a said go |
| 7. Track S steps 2-4 | the corrected skip table in section 3 |
| 9. Fresh rounds | a flat count round only if section 1 passed; a text-question confirm only if 2b passed |

Every step still stops for the user's go.

## 5. Decisions (the user, 2026-12-18)

All four answered as recommended:

1. **The three drops are accepted:** OCR super-resolution, `confidence.py` now, and the Track N reorder.
2. **Section 1, the flat geometry Stage 0, runs** as written: LFM3's boxes choose the shape class, the 8 negative
   controls first (`neg_spotted_ball` before anything), then the r35 ceiling check with the bar "fix at least 8, break
   at most 2, flat absent unchanged". A pass earns a fresh flat round, which is also the flat count confirm decision 2
   of the approved plan left open.
3. **Section 2:** the text-question miss split runs inside approved step 2; the extractor (2b) is built only if
   "quoted, answered wrong" is at least a third of the misses and at least 15 items across rounds 31+32.
4. **Placement:** section 1 runs after Track T's go/no-go (approved step 6), keeping the approved order intact; it
   moves earlier only if Track T is delayed.

## Not in this plan

These are carried from the approved plan's section 10:

- No prompt, tile, token or threshold screens on LFM2.5 or LFM3. Reading their token probabilities is in scope.
- No restorers or super-resolution.
- No pixel-colour heuristics for counting or zoning. Geometry over model masks (section 1) and over OCR words (Track T)
  is gated separately.
- No small quantised general VLM swaps without Stage 0.
- No GPU.
- No new Chinese-developed models, bases included.
- No fine-tunes or LoRAs until the suite is "good".
- No image or crop handed back to the caller.

The verification rules are the approved plan's section 11. In short:

- Every measurement runs through VisionBench.
- Bars are fixed before each run.
- Code-only changes are gated on equivalence.
- A fresh round comes before "shipped".
- `pytest tests -q` runs only while no benchmark holds a model.
- A changed figure updates the tool's description, `manifest.json` and the README tiers.
