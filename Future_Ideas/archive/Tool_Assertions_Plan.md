# Tool assertions plan: say what is measured, and give the caller ways to raise confidence

**Status:** drafted 2026-11-05 by Opus 5.5, for the user's review. Nothing here is implemented yet.

## Why

FusionVisionMCP is a set of vision tools for a calling model that makes the decisions; it is not meant to replace
that model. Its small models (3B at most) are at or above frontier level for some jobs and well below it for others
(`frontier_capability_gaps.md`). A blanket "could be wrong" disclaimer makes a tool close to worthless, because the
caller then has to check everything. What makes a tool worth calling is **knowing, by case, when its output can be
acted on**, plus a route to more confidence when it can't: another tool, a check option, or the caller's own
(non-local) vision.

**The rule this plan applies to every tool.** Every output is either:
- a **measurement or reading** with a measured reliability (text, boxes, masks, distances, scores, probabilities), or
- a **small model's opinion**, labelled as evidence with its measured reliability for that kind of case.

No output presents itself as the judgement. Where reliability is low and nothing in the server does better, the tool
says so and points to the caller's own vision; where a claim is not supported at all, the tool stops making it.
`ocr` is the model to follow: its 0.75 floor drops a line rather than garble it, so what it asserts can be trusted.

## 1. What each tool can assert today (measured)

Figures are from the gate records (`docs/history.md`) and the scoreboard; "fresh" means a set the shipped tool was
not tuned on.

| Tool | Can assert (figure) | Must not assert | Caller's next step when it matters |
|---|---|---|---|
| `ocr` | Clean screens/documents: 97.3% of lines verbatim. Real images: 76% of lines (label ceiling ~80%). Empty on text-free images (87% on phase 11). Kept spans are >= 0.75 confidence | That a missing line isn't there (small or blurred text is dropped); handwriting (none); blurred text (62% of key phrases vs 84-96% frontier); TextVQA photos 68.5% | `caption(region=...)` on a small area; native vision for blur or handwriting |
| `caption` | `Visible text` line = `ocr`'s reading (reliable); prose names 73.2% of key facts; names an absent object 12.4% (COCO) | That the prose quotes text; `Image type` is a fact (it matches the labelled kind about 7 in 10) | `ocr` for text; `query_image` or `detect_objects` for one detail |
| `query_image` | Fresh round 31, by kind: yes/no 94.9%, colour 86.9%, absent object 84.6%, "no text" 82.3%, position 84.2% (n 19), count 78.9% (n 38), reading text 77.4% (78.3% under grader v2), **object name 76.5% under grader v2** (58.3% strict v1: the old grader missed synonyms and spellings; step S). **"There is none" answers right 192 of 201 (95.5%).** A short text answer whose words all appear in `ocr`'s reading: right 78-86% on all five sets; when none appear: 41-43% | An object's name on its own word (76.5%, about 1 in 4 wrong); text it read without OCR support; that a thing is present because it answered about it (it answers a false premise 16.5% of the time on round 31) | `ocr` for text; `classify_image` when the options can be listed; `detect_objects` to corroborate an object; `check_consistency`; native vision for object names that matter |
| `classify_image` | Probability >= 0.5: right 197 of 198 (gate Z2, famous images; everyday photos 79.9% overall) | That any label fits: it always picks one | Add a catch-all label ("something else") |
| `detect_objects` | First box lands on a real instance 71-73%; absent object boxed 9% (generalist) | That a box proves presence; later boxes are instances; recall on app/web (40%) and game UI (56%) | `query_image` presence; native vision for UI elements |
| `count_objects` | Fresh round 26 photo counts, exact by true count: 1: 97.7%, 2: 64.5%, 3: 43.5%, 4-5: 38.1%. `crowd_range` holds the truth 86% on crowds of 4-30. Flat images 68.4% exact | **Presence**: on verified-absent objects it returns non-zero 69% of the time, so a count of 1 says nothing about whether the thing is there. Any exact count above 2 | `query_image` presence ("absent object" 84.6%) first; report `crowd_range` for crowds; native vision for exact counts above 2 |
| `spatial_relations` | Contact 92%, containment 84%; held-object pairs agree with the user 83% | Which instance it measured when there are several of a class (it takes the best box per name) | Distinguishing names per object |
| `dense_region_caption` | 74% box recall | That the labels are right (they misled LFM, -5.6 on object questions) | `detect_objects` for a named object |
| `score_aesthetics` | Ranking edits or shots of one subject (rho 0.49 against people's ratings) | An absolute verdict; anything about non-photographic media without `style_context` | The caller's own judgement |
| `measure_framing` | Subject box matches a labeller 84.4%; same fifth across 88-90%, down 80-87%; size class 76-82% | Whether framing is good; background blur; the prose note (about -7 vs frontier) | The caller writes the critique from the numbers |
| `query_image(structured_analysis)` defect probe | Round 10 (unseen generators): catches 44.8% of defective images, leaves 84.1% of clean ones alone | **"No defects"**: it misses more than half | Treat a flag as "look here"; native vision or `geminivision.detect_generation_errors` for a verdict |

## 2. Changes

### S. Scorer fix first (VisionBench only; no tool change)

The object figure is understated by the scorer, and every reliability figure section B puts into an output would
inherit the error. Of round 31's 55 object misses, about 22 are right or arguably right: "mini-map" against
"minimap" (twice), "ship's hull profile drawing" against "ship hull", "amphitheater" against "anfiteatro",
"merry-go-round" against "carousel", "life preserver" against "lifebuoy", "martini glass" against "cocktail glass".
On the four older sets, 17 of 65 object misses were synonyms. A fair object figure is probably near 70-75% on round
31, not 58.3%.

The fix must stay non-circular: nothing in it may be read off the tool's answers.
1. **Mechanical normalisation** in a new, versioned grader (VisionBench `benchmarks/vqa_grade_v2.py`, tests in
   `tests/test_grade_v2.py`; `run_visionbench.grade_answer` stays frozen so past gates still reproduce): case,
   hyphens and spaces inside a word ("mini-map" = "minimap"), singular/plural, leading articles. Pure string rules,
   fixed and unit-tested before any re-score.
2. **Accepted alternatives written blind to the answers.** For every object question on the five sets (433), a
   worker (Gemini 3.8 Flash; labelling, not coding) writes the other names a careful person would accept for the gold
   answer, seeing the image, question and gold answer but no tool or frontier answer. The user spot-checks a sample
   on the usual card page, as for round 31. Stored beside the questions on the labels branch, as `accept` lists.
3. **Re-score everything the same way**: every arm of Gates V5-V9 that quotes an object figure, the shipped tool by
   kind on all five sets, and the frontier 240 (`frontier_vqa_score.py`), so the gap stays like with like. No gate
   decision is re-opened: each gate's verdict was made under its own scorer and stands as recorded; the re-score
   changes the quoted figures, not what shipped.
4. Report old vs new figures side by side for every kind (normalisation changes text answers too), and update the
   scoreboard row and the figures section 1 quotes.

Rules fixed before the alternatives exist: an alternative is accepted only if the worker wrote it and the user's
spot-check passed (the same 90% floor as round 31's premise cards); the normalisation is the same function for every
arm and the frontier.

**Tightened 2026-11-05, before scoring:** instead of a sample, the user decides every flip (an answer v2 accepts and
v1 rejects, mechanical or by an alternative, shipped and Sonnet alike): 77 cards (VisionBench
`vqa_accept_check_serve.py`, port 8789), and only g flips count (`vqa_rescore_v2.py score`). So v2 can only fall back
toward v1. Gemini's file: labels 8304e8e, 433 of 433, 1,428 names; v1 reproduces (frontier 198 / 218, round 31 79.0%).

**Result (2026-11-05, VisionBench 71a6f6f).** The user kept 71 of 77 flips (Gemini's names 47 g / 3 b / 2 u, 94% of
decided, over the floor; mechanical 24 g / 1 u). Every b was a matched word inside a wrong answer or a denial. Shipped
tool, v1 -> v2: round 31 79.0 -> 82.0 (object 58.3 -> 76.5), r30 81.5 -> 83.6 (object 70.7 -> 85.9), r29 84.1 -> 85.5
(object 78.5 -> 89.2), r23 86.3 -> 87.1, p11 85.0 -> 85.5; text +0.5 to +1.6. Frontier 240: 203 vs Sonnet 219, gap 6.7
points (was 8.3). Object naming is a real weakness, about 1 in 4 wrong on fresh questions, but not the 4 in 10 v1 showed.
Step S is done; section 1 quotes v2 for object and text.

### A. Descriptions and manifest (no output changes, no gate)

1. **`manifest.json` and `server.json` are out of date and overclaim.** The server description lists Florence-2,
   Moondream2, EasyOCR and Grounding DINO but not LFM2.5-VL or SAM 3; the `ocr` entry says "backed by EasyOCR" and
   "handles printed, stylized, cursive and low-contrast text alike". There is no handwriting support. Rewrite both
   from the table above, with the framing in "Why".
2. **Each tool docstring and manifest entry opens with what it can and cannot assert**, from the table, before any
   history. History and gate names move below, or out to `docs/history.md`. Docstrings are what a calling agent
   reads at selection time, so keep each opening to 2-3 lines.
3. **README:** a short "what this server is and isn't" section near the top, in three tiers (assert / evidence /
   don't rely on it), linking the scoreboard.
4. **The user's global `CLAUDE.md` routing section** and the Cline rule are updated to match.

**Done 2026-11-06 (with D), after the user read the drafts.** Each tool docstring and manifest entry opens with
what it can and cannot assert, with round 32's figures for `query_image` and C4's for presence; dated "since ...,
replacing ..." sentences were cut from `caption`, `detect_objects` and `query_image` (the record stays in
`docs/history.md`). Corrections
the new figures forced: `detect_objects` no longer says "confirm presence with `caption` or `query_image`"
(`query_image`'s yes/no was the worst presence check, 41.9% false yes), and `count_objects` names which kind of
absent object its 69.1% and 29.7% come from. `manifest.json` and `server.json` rewritten (PP-OCRv6, LFM2.5-VL, SAM
3 named; the EasyOCR / Moondream2 / default-consensus claims gone). README has a three-tier "What this server is,
and isn't" section. The global `CLAUDE.md` and both Cline rules (`computer-vision-tool-preference.md`,
`image-analysis.md`, which still routed stylized text to `query_image`) match.

### B. Reliability travels with the output (metadata only; answers unchanged)

The description is read once; the output is read every time. Each opinion-type output gains a small block the
caller can act on without re-reading the description:

- `query_image`: `kind` (yes/no, colour, count, position, text, object, other: a deterministic classifier over the
  question, reusing `VQA_TEXT_QUESTION`, `question.py`'s count nouns and the colour/position words) and
  `kind_reliability` (round 31's figure for that kind). **The classifier must be checked against the labelled types
  on all five sets before the figures are quoted** (a figure attached to the wrong kind would be worse than none).
- `query_image` on routed text questions: `ocr_match: "all" | "some" | "none"` (the answer's words against the OCR
  reading the prompt used) with its figure (all 78-86%, none 41-43%). This is the strongest new signal found: it
  held on all five sets, it costs nothing, and it tells the caller exactly when to call `ocr` itself or look.
- `query_image` "none" answers: note that a "there is none" was right 95.5% on fresh questions.
- `count_objects`: `reliability` from the reported count's size (1 / 2 / 3 / 4+), and a fixed note that a non-zero
  count does not establish presence. **Needs one offline step first:** the round 26 figures are by *true* count; the
  caller sees the *reported* count, so recompute exactness by reported count from the cached rows.
- `detect_objects`: `trust: "top"` on the first box and `"candidate"` on the rest (the description already says
  this; the output does not).
- `caption`: the CLIP probability behind `Image type`, so a 0.3 guess and a 0.9 one look different.
- Defect probe: the probe probability and the two operating figures, and the wording "flagged for a look" /
  "not flagged (misses about half)" instead of a verdict.

These change no answer, so they need no VisionBench gate, but each figure quoted in an output must come from a
named, reproducible computation (a script in VisionBench) so it can be refreshed when a tool changes.

**Fresh confirmation (added 2026-11-05).** The "none" 95.5%, `ocr_match` and per-kind figures were all found on sets
already looked at (round 31 included), so quoting them as reliabilities would be fitting the test. Round 32 (VisionBench
`worker_handoff/ROUND32_PLAN.md`, Gemini sourcing then questions, as round 31) is the fresh set: the figures quoted in
outputs are round 32's, and a signal that does not hold its direction there (all > none for `ocr_match`, "none" above
90%) is not shipped. The exact checks are written here before round 32 is answered by any tool.

**Round 32 checks (fixed 2026-11-05 by Opus 5.5; round 32 built, questions written and committed, no tool run yet).**
Set: labels `benchmarks/mixed_round32/` (229 images; slice a Gemini 3.8 Flash, slice b Sonnet 5.5), minus any question
the user marks b on the spot-check page (`round32_check_serve.py`); if fewer than 90% of the premise cards judged g or
b are g, stop and report. Grading: grader v2. Its `accept` lists for round 32's object questions are written first,
blind, by Gemini 3.8 Flash under `ACCEPT_PLAN.md`'s rules, and every flip is decided by the user, as in step S.
Answers: the shipped `query_image` (NE, presence check on, defaults), one call per question, seed as Gate V9.

1. **Kind classifier.** On all six sets, the classifier's kind against the labelled type. False-premise questions
   (`no_text`, `no_object`) are left out of this check: their wording looks like an ordinary question, and the tool
   cannot know the premise is false. A kind's figure is quoted only if the classifier's precision for it is at least
   90% on round 32; otherwise those questions report `kind: "other"` with the pooled figure.
2. **Per-kind figure.** The quoted `kind_reliability` is round 32's rate for that kind, with n. Kinds with n < 30 on
   round 32 quote round 31 + 32 pooled and say so.
3. **"There is none."** The note ships if round 32's "none" answers are right at least 90% (n >= 50); the quoted figure
   is round 32's.
4. **`ocr_match`.** On routed text questions, ships if "all" is right at least 15 points more often than "none" on
   round 32 (each bucket n >= 20); the quoted figures are round 32's. Fails: not shipped.
5. **Nothing else is read off round 32** before these are scored: no prompt, regex or threshold changes on its answers.
   It then becomes a seen set like the others.

**Round 32 result (2026-11-06, VisionBench `vqa_round32.py score` -> `results/vqa_round32.json`).** 916 questions,
0 errors; 25 flips, the user marked 22 g, 2 b, 1 u. Overall v1 76.9%, v2 79.3%.

- Check 1: waits for the classifier (step B), written without reading round 32.
- Check 2, per labelled type (v2, n): yes/no 92.2% (77), colour 81.5% (124), no_object 82.1% (117), no_text 82.1%
  (112), object 80.6% (124; v1 64.5), count 76.5% (34), text 73.8% (320), position 50.0% (8, so pooled with round 31).
- Check 3 **passes**: "none" answers right 93.0% (186 of 200). The note ships with 93.0%, not 95.5%.
- Check 4 **fails**: on routed questions "all" 77.8% (257) vs "none" 76.2% (130), a 1.6-point gap against 15.
  `ocr_match` is not shipped. On labelled text questions it still separates (all 83.0% of 235, none 45.2% of 31), but
  the tool cannot know a question's labelled type, and the check was fixed on routed questions. Why it collapses there,
  read after scoring: 62 of the 130 routed "none" answers are "there is none" replies (55 of them right no_text
  answers), whose words are naturally not in the reading. Leaving those out still gives only 64.9% (37 of 57), a 12.9
  point gap, so no redefinition rescues it on this set, and any redefinition would need a fresh set anyway.

**Step B decisions (2026-11-06, before anything in B was scored).** `query_image` always returns a dict per image
(the user's choice). `kind_reliability` is round 32's rate by the classifier's kind (what a caller sees), not by
labelled type (Opus 5.5). Handoff for Sonnet 5.5: [Tool_Assertions_B_handoff.md](Tool_Assertions_B_handoff.md).

**Step B result (2026-11-06, Sonnet 5.5; VisionBench 951a3ea, 9d62ccd, 15ded45).** Metadata only: no answer, count, box or
caption changed. Every figure sits in `constants.py` with the script and output that produced it.

- **Check 1, kind classifier** (`question.question_kind`, written and tuned on p11, r23, r29, r30, r31 only, VisionBench
  `vqa_kinds_seen.py`; confusion tables per set there). Seen, all five: precision yes_no 100%, colour 98.6%, count 97.7%,
  position 89.3%, text 92.8%, object 80.8%. **Round 32** (`vqa_round32.py kinds` -> `results/vqa_round32_kinds.json`,
  false-premise questions left out): yes_no 100% (72), colour 97.6% (123), text 93.4% (317) pass the 90% floor; **count
  87.2% (39), object 84.3% (121), position 55.6% (9) fall to `kind: "other"`**. Rates by reported kind (v2, all 916
  questions, false premises included): yes_no 94.4% (72), colour 81.9% (171), text 75.1% (457), other 81.0% (216); every
  kind has n >= 30 on round 32, so none pools with round 31.
- **`query_image`** returns `{answer, kind, kind_reliability: {pct, n, basis}, note?}` per image (`check_consistency` adds
  its fields to the same dict; `structured_analysis` keeps its shape). The "none" note quotes 93.0% (186 of 200) and fires
  only off the copied `NONE_RE`. VisionBench: `rv.query_answer` / `rv.call_query_answer` parse either shape; `absent_c4.py
  score` reproduces 41.9% / 98.3% from its cached text rows. `ocr_match` not shipped (check 4).
- **`count_objects`** (`count_reported_r26.py` -> `results/count_reported_r26.json`, round 26's cached rows, shipped defaults,
  present objects, 134 pairs; its 1-5 exactness reproduces the gate's 68.1%): exact by *reported* count 1: 70.5% (61), 2:
  67.7% (31), 3: 62.5% (16), 4+: 64.0% (25). Very different from the by-true-count figures (97.7 / 64.5 / 43.5 / 38.1),
  because a reported 1 is often a 2+ scene, and small n. Reported 0 has one pair, so it carries no figure. Including the
  absent stratum (where any reported 1+ is wrong) reported 1 falls to 47.8%; that mix is the test's design, not a rate a
  caller meets, so it is in the file but not quoted. `count_reliability` is on photo counts at the defaults only; **flat
  images carry none: round 28's figures are by true count only** (`count_gate5_round28.json`). `presence_note` (the
  docstring's sentence) is on every result.
- **`detect_objects`**: `trust` per box; `top_box_reliability` 70.9-72.9% on SAM 3 results. **The source:** the 70.9 / 72.9%
  are quoted in `detect_wrong_boxes.py`'s docstring but that script does not compute them. New
  `detect_top_box.py` -> `results/detect_top_box.json` does, from the same cached boxes and rule (tune 234 of 330, confirm
  258 of 354), and is what `constants.py` cites.
- **Defect probe**: each probe anomaly says "Flagged for a look" and carries `probe: {probability, threshold, caught_pct,
  clean_left_alone_pct, basis}`; every structured result carries `defect_status` ("flagged for a look" / "not flagged
  (misses about half of defective images)") and `defect_probe_figures` (44.8% caught of 154, 84.1% clean left alone of
  145). **The handoff named `ai_defect_e2e.py` for those figures; they come from `defect_round10.py` ->
  `results/defect_round10.json`** (probe `dinov2-large-clspmean__r7__std`). `ai_defect_e2e.py` now also recognises the new
  anomaly wording.
- **Stopped, for the user's decision: `caption`'s image-type probability.** The default caption is a bare string, so a
  separate field has no place to go without changing the return shape (a dict per image, as `query_image` did, or a
  parallel list), and the handoff says not to pick one. Not shipped.
- VisionBench's `test_round3_datasets.py::test_sourcing_round3_contract` and `test_inspection_coco.py` (a missing
  `defect_embedder` on its stub app) failed before these changes and still do; neither touches step B.

**C4 result (2026-11-06, VisionBench `absent_c4.py`, 1,377 calls, 0 errors).** On the 229 absent and 230 present
objects, says present when absent / when present: `count_objects` 29.7% / 94.8% (exact on 162 of 215 present counts),
`detect_objects` 21.0% / 84.3%, `query_image`'s yes/no presence question 41.9% / 98.3%. The fixed rule (lowest false
presence with recall >= 85%) routes to **`count_objects`** itself; `detect_objects` misses the floor by 0.7 points.
These absent objects fit the setting but do not resemble anything visible (the look-alikes were dropped), which is why
the figures are far below the 69% quoted for hard negatives; a description quoting them must say which kind of absent
object they come from.

### C. Strengthening the weak tools where they can still give insight

Each item is a measurement, not a new answer path, and each gets its rule fixed before it is measured.

1. **`query_image` object names: corroboration, not correction.** Run SAM 3 on the noun the answer names. If
   "found" separates right from wrong answers (as `ocr_match` does for text), ship it as
   `corroborated_by_detector`. Offline on the cached object answers of the five sets (~600 SAM 3 calls, about an
   hour on CPU). Rule: ship only if corroborated answers are right at least 15 points more often than uncorroborated
   ones on every set with 50+ object questions.
2. **`count_objects` agreement signal.** `lfm_check` already asks LFM to count; compare its reply with the detector's
   count. If agreement separates exact counts from wrong ones, report `agreement` (cached replies exist for round 26,
   so this is offline). Same 15-point rule.
3. **`ocr` degradation flag.** A pixel measure of blur (variance of the Laplacian, or the sharpened pass's gain) to
   report `degraded: true` with the measured recall drop, so the caller knows when to lean on its own vision. Check
   on the blur rounds (25/25b) against sharp controls; rule: the flag must catch most real-blur images while firing on
   few sharp ones (thresholds fixed before the run).
4. **`count_objects` presence.** Stop implying presence: when the caller needs it, the description routes to
   `query_image`'s presence answer (absent object 84.6%) or `detect_objects`; no new code. **Test set:** VisionBench
   `worker_handoff/ABSENT_PLAN.md` (2026-11-05): on round 31's 230 images, Gemini names 2 checked-absent objects (one
   that fits the setting, one that resembles something visible) and 1 checked-present object with its count; the
   user spot-checks a sample. It gives fresh rates for "non-zero count on an absent object", `detect_objects`' "not
   here" and the presence answer, all on the same objects. **Checked 2026-11-05:** the look-alikes failed the user's
   check (13 of 18 really absent) and are dropped; the scene-fitting objects passed (19 of 20, then 18 of 18 decided
   on a fresh sample). Answer key: 229 absent objects and 230 present ones (VisionBench `absent_check_serve.py`).

**C1-C3 results (2026-11-06/07, VisionBench `worker_handoff/STEP_C_REPORT.md`, commits c12e53e..83a051e).** Rules fixed
before any run and reviewed; two changes by the user before the runs (C1 needs round 32 measured to ship; C2 asks
round 27 too).

- **C2 passes on both sets and ships** (FusionVisionMCP, 2026-11-07) as `count_objects`' `count_agreement`: present
  photo counts at the defaults were exact 89.7% (n 78) / 97.8% (n 91) when LFM's count matched the detector's, 35.7%
  (n 56) / 27.6% (n 29) when not (rounds 26 / 27; gaps +54.0, +70.2). Costs one LFM call per photo count; never
  changes the count. The shipped `count_agreement` reproduces `step_c2_agreement.py`'s buckets on the cached replies.
- **C1 does not ship:** 1 measured set of the 3 needed. SAM 3 boxed the named object on 78-100% of parsed answers, so
  the not-found bucket fell under 20 on five of six sets; where readable the gap was small (r31 +15.1, r30 +0.3,
  round 32 +8.1 on 14).
- **C3 fails:** the Laplacian threshold from round 25 (T 118.89) caught 60.6% of round 25b's 71 blurred images (needs
  70%) and fired on 36.0% of its 50 sharp ones (limit 10%). Flagged images read 54.2% of key phrases vs 62.1%
  unflagged.

**Yes/no route (2026-11-07, user's question; VisionBench `vqa_yesno_route.py`, rule fixed in 757c24d before any call):**
round 32's 124 colour + 124 object questions asked as 'Is the answer to the question "..." X?' for the labelled answer
and a fixed distractor, through the shipped path. Right on both 84.7% vs open 81.0% (+3.6, needs +5); false yes on the
distractor 12.5% (cap 15); colour +4.8, object +2.4; yes on the right candidate 96.8%. **Fails: no nudge.** The
description now says the 94.4% is for naturally yes/no questions, not open ones rephrased. Object distractors came
from other images, so their 12.1% false yes is a lower bound.

### D. Retirements (the user's decision)

- `score_aesthetics(artistic_judgment)`, the Ollama reasoner: interpretation is the calling model's job, and it does
  it better. **Retire: approved by the user 2026-11-05. Done 2026-11-06:** `reasoner.py`, `--reasoner-provider`,
  `--reasoner-model`, `AppContext.reasoner` and their tests removed; VisionBench `run_battery.py` no longer passes
  them.
- ~~`measure_framing`'s prose note~~: **kept** (user, 2026-11-05). It stays below `low_score_threshold` and is
  described as a weak opinion (about -7 against frontier critiques).

### E. Tool renames (after A and B)

The server keeps its name. **Tool renames and description changes are cleared by the user (2026-11-05)**: the user
is the server's only user, so a rename needs no transition alias. Decide after the new descriptions exist.
`query_image` is the only candidate: if, with per-kind reliability in its output, it still reads like "ask me
anything", rename it (`ask_local_vlm` or similar) and update, in the same change, the global `CLAUDE.md` routing
section, the Cline rule, client auto-approve lists, and every VisionBench script and test that calls it by name.

**Closed 2026-11-07: no rename** (the user's decision). With `kind_reliability` in every answer and a description that
opens with its limits (and, since 881cdf1, says the yes/no figure is for naturally yes/no questions), `query_image`
no longer reads like "ask me anything". **The plan is done.**

## 3. Order

Stop for the user's go-ahead between steps.

1. **User reviews this plan** (especially section 1's table and D).
2. **S, scorer fix** (Opus 5.5 writes the normalisation and its tests, and the worker brief; Gemini writes the
   alternatives; the user spot-checks; Opus re-scores). Figures in section 1 are refreshed from it before A quotes
   them.
3. **A, descriptions and manifest** (Opus 5.5, this session or a new one: the wording is the work). User reads the
   drafts before they ship.
4. **B, offline figures first** (Sonnet 5.5, new session + handoff): the `query_image` kind classifier checked
   against labels on five sets; count exactness by reported count; then the output fields and tests.
5. **C1-C3 measurements** (Opus 5.5 writes the rules and scripts; long runs queued for when the user is away), then
   implementation of whichever pass (Sonnet 5.5).
6. **D** (retire `artistic_judgment`, approved) goes with A. **E** (tool renames, cleared) is decided after B,
   on how the new descriptions and outputs read.
