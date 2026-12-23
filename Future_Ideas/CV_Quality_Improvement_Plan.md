# CV-quality improvement plan (2026-12-22)

Status: **reviewed 2026-12-23 — Section 0 supersedes the sections below where they disagree.** Two zero-cost
offline checks ran in that review (cached data, no model calls); nothing else has run. A separate plan from [NEXT_GEN_IMPROVEMENT_PLAN.md](NEXT_GEN_IMPROVEMENT_PLAN.md)
(speed/memory, same date). That plan makes the server fast and light; this one makes what it *sees* better — under the
same hard limits: **CPU-only, no model larger than what ships today, every proposal carrying its own latency and memory
budget fixed before its run.** A quality win that doubles a tool's median time is a fail here, not a win.

Standing rules carried over unchanged: VisionBench-only measurement; bars fixed before runs; fresh rounds before
"shipped"; no restorers or super-resolution; no prompt/tile/threshold screens on LFM2.5 or LFM3 (reading token
probabilities is allowed); no fine-tunes or LoRAs until the suite is "good"; no GPU; Chinese-developed models are a
preference against, not a bar; no heavy tuning of Grounding DINO or PP-OCRv6 while they wait for replacement;
`pytest tests -q` and replay fixtures after every change; a changed figure updates the tool description, `manifest.json`
and the README tiers.

## 0. Review (2026-12-23, Opus 5.5) — supersedes below

Verdict: of the five proposals, **one survives as a run (Q1(b) mining), two are rules or notes (Q4, Q5), and three are
already answered**: Q3 repeats a screen that failed, and Q1(a) and Q2 fail on data already cached.

### 0.1 Offline checks run in this review (zero model calls, DuckDB over cached results)

- **Q1(a) contested flag, on C4's 229 absent / 230 present items** (VisionBench `results/absent_c4_rows.jsonl`, which
  holds the shipped `detect_objects` and `count_objects` replies per item; the count's Grounding DINO boxes are at 0.425,
  after the envelope and nested filters, pre-C1). Photo path only:
  - absent, SAM 3 boxed something: 44 items; top box has a Grounding DINO box at IoU >= 0.5 on **10** (34 contested, 77%).
  - present, SAM 3 boxed something: 184 items; top box has a counterpart on **86** (98 contested, **53%**).
  - So "contested" separates absent from present at only 77% vs 53% (likelihood ratio ~1.45). Dropping contested top
    boxes would lose half the present objects (gate V already failed on far less); reordering them does not change
    whether an absent object is boxed at all (see 0.2). A lower Grounding DINO threshold (0.35 raw) would raise
    counterparts on both sides and was not cached. **Q1(a) as written is closed.**
- **Q2 contact tolerance, on rounds 12 + 12b with Grounding DINO + SAM2** (`results/gd_sam2_held_compare.json`, 167
  rows, the shipped mask source):
  - labelled contact but measured separate: 22, median gap **54.9 px**; only 5 within 5 px.
  - labelled separate and measured separate: 30; 7 within 5 px.
  - A 5 px tolerance would gain 5 contacts and lose 7 separates (net -2). SAM2's contact misses are locating errors
    (tens of pixels), not the few-pixel shortfall SAM 3's masks had. SAM2's larger error runs the other way: 23 of 53
    separate pairs measured touching or overlapping (a box in front of another). **Close the tolerance item as
    measured, not stale** (seen data is enough to close an idea, not to ship one), and update
    [Open_Ideas_By_Tool.md](Open_Ideas_By_Tool.md)'s `spatial_relations` entry.

### 0.2 Errors in the sections below

- **Q1(a)'s bar cannot be met by its technique.** "Absent-boxed 21% -> <= 12%" counts items with any box; a reorder
  leaves every box in place. A reorder can only move a *top-box* or *flag-aware* metric, which the plan never defined.
- **Q1(a)'s budget is wrong.** "+0 s when detectors agree" is impossible: Grounding DINO must run on every photo
  `detect_objects` call to know whether it agrees (~3.5 s a call). Its memory is 2.1 GB peak / 0.8 resident
  (NEXT_GEN table), not "~0.3 GB headroom" — the 0.3 GB in NEXT_GEN 0.2 is what *SAM2* holds.
- **Q1(a)'s fallback is wrong.** On photos SAM 3's fallback is Grounding DINO at 0.35 (`DETECT_BOX_THRESHOLD`), not
  Florence-2 (that is flat images). With SAM 3 unavailable, the "second detector" is the first one.
  `choose_count_backend` is in `routing.py`, not `analysis.py`.
- **Q3 re-proposes a failed screen.** OCR-1b (gated PP-OCRv6 medium, `wave1_ocr1b_screen.py`, rules `f7f857e`,
  2026-12-04) already ran medium models only on pages with text, which removes text-free strays by construction. It
  failed: **+1 net** (not +8: `lfm_read` and the sharpened pass now cover most of October's gain), median 9.98 s
  against an 8.0 s cap, 18.3% repeats. A stray filter cannot fix the latency or recover a gain that is already gone.
  Q3 moves to the graveyard. If a stray filter is ever wanted, `analysis.clean_ocr_page`'s lone-character / short-CJK
  rule already exists for the VQA context and is the baseline to beat.
- **Q4 Fact 2 is settled.** NEXT_GEN M-N3 (b) was dropped by the user on 2026-12-22 (the memory watcher already
  releases the deep copy under pressure). Nothing in this plan now blocks the Handoff plan's A4 or escalate
  re-derivation.
- **Q2's dates and sets.** The mask export shipped 2026-12-19 (`3f0a2f5`), not 12-22. Round 12b is 72 pairs labelled
  contact / separate / ambiguous, with **no containment pairs and no pixel boundary truth**, and it has been used
  (gate T, `gd_sam2_held_compare.py`). Its images are archived on D: (`MOVED_TO.txt`). The containment row (84%) has
  no proposal at all; the table's "Q2 checks whether an open item exists" is the only text about it.
- **Scoreboard, `verify_presence` row.** It shipped 2026-12-01, not 2026-11-05. "Inventions flagged 46.9%, present
  objects lost 0.5%" and the flat-image skip (`VERIFY_OBJECTS_FLAT_NOTE`) are `caption(verify_objects=true)` (CAP-3,
  2026-12-04), a different feature. NEXT_GEN 0.2 also notes the 92% / 84% spatial figures came "from no record found";
  Tool_Assertions line 35 is the record, but it gives no set or n.
- **Q5 "per-watt"** means per call (median seconds + resident GB); no watts are measured. Rename to "per-call cost".

### 0.3 What survives, and the order

| # | Step | Model | Cost | Stops for |
| --- | --- | --- | --- | --- |
| 1 | **Q1(b) mining**: DuckDB over `step3_c3_gate_rows.jsonl` / `_flips.jsonl` (r38, C3) and `wave1_p2_gate.json` / `_flips.jsonl` (r40, P2). List the look-alike absent items still counted 1+ after P2; tabulate by trigger (`disputed` / `agreeing_low_score` / `agreeing_sam3_zero` / not triggered), Grounding DINO top score, LFM2.5 count, LFM3 crop reply, CLIP vote, object category, and whether the look-alike is a near-synonym (llama/alpaca) or a part. Report the shares; propose nothing | Opus 5.5, this kind of session | hours, zero model calls | the user, with the table |
| 2 | If step 1 finds a pattern covering >= 25% of the residual, write a trigger's rules (bar, budget, and which fresh round) *before* any run; r38/r40 become seen data for it | Opus 5.5 (rules); code Sonnet 5.5 + handoff | — | the user's go and a fresh round |
| 3 | Record 0.1 in Open_Ideas_By_Tool.md (close the 5 px tolerance; add the Q1(a) contested ratio and Q3's OCR-1b pointer to the graveyard) | Sonnet 5.5 or this session | minutes, docs only (`SKIP=pytest`) | nothing |
| — | Q4 (A4, escalate re-derivation) | runs in the Handoff plan, now unblocked | — | that plan |
| — | Q5 per-call-cost rule | a rule for the next intake | — | the user reopening intake |

### 0.4 Q1(b) result (2026-12-23, DuckDB, zero model calls)

Source: `VisionBench/scratch/wave1_p2_gate/raw.jsonl` (310 rows: the shipped pipeline through C3 on round 40, plus
P2's trigger inputs and crop replies), joined to `datasets/round40_sourcing.json` (asked name, look-alike shown) and
P2's count recomputed as `wave1_p2_gate.p2_count` does. Reproduces the gate: absent counted 0 shipped 55.7%, P2 72.9%.
Residual list: `VisionBench/benchmarks/results/q1b_residual_r40.csv` (52 rows, untracked).

| Path the 52 still-counted absent items took | n | share |
| --- | --- | --- |
| Grounding DINO 1-2, LFM2.5 agrees, P2 checked, **did not fire** (top score >= 0.55, SAM 3 boxed it) | 43 | 82.7% |
| Flat path (Florence-2, LFM3 boxes) | 4 | 7.7% |
| P2 fired, crop check kept it | 3 | 5.8% |
| Count 3+ (no check runs) | 2 | 3.8% |
| C3 ran (disputed), kept | 0 | 0 |

- **The residual is confident, agreeing, same-shape confusions**: alpaca/llama, wolf/husky, cow/bison ×3,
  sunflower/dandelion ×2, sheep/goat ×2, goose/swan ×2, bagel/donut ×2, penguin/puffin ×2, airplane/helicopter ×2,
  ambulance/fire truck ×2, birdhouse/mailbox ×2. Median Grounding DINO score 0.84.
- **No trigger signal separates them from real objects** on the same path (43 absent vs 80 present, agreeing,
  checked, not fired): Grounding DINO score quartiles 0.74 / 0.84 / 0.92 vs 0.74 / 0.82 / 0.91; SAM 3 boxing more
  than the count 33% vs 28%. SAM 3 count = 1 looks like a gap pooled (65% vs 36%) but is the count mix: at a count of
  1 it is 28 of 40 absent vs 29 of 42 present (70% vs 69%), and present has 38 counts of 2. So no new trigger is proposed (rule from 0.3 step 2: no pattern >= 25%
  that a trigger can see).
- **The discriminator is the crop check itself, which never sees these items.** Wherever it ran on round 40 it
  lowered 85 of 88 absent counts (C3 52/52, P2 33/36) and sent 1 of 22 present objects to 0. It has never been
  measured on high-score agreeing counts, where an LFM3 "YES" is likelier (fine-grained look-alikes fool VLMs too).
- **Candidate arm for the user's decision, not a run: "crop-check every Grounding DINO count of 1-2"** (drop P2's
  trigger). Upper bound +22.4 points (all 43 caught: 72.9 -> 95.3%). Its cost may be *lower* than shipped: the crop
  check is ~4.4 s median (C3), while P2's trigger step adds a median 15.8 s per checked item (a second Grounding DINO
  detect plus SAM 3) and would no longer be needed. The risk is present objects: 80 would newly be checked, and at
  P2's observed 1-in-15 loss that is ~5 sent to 0, which would fail P2's own "present to 0 <= 1" rule.
  - **Screen** (seen data, decides whether a fresh round is worth building): the crop check alone on round 40's 123
    agreeing-checked-unfired items (43 absent, 80 present; images on C:), ~10 min CPU. Rules to fix before it runs:
    absent zeroed >= 15 of 43; present sent to 0 <= 1 of 80; median added time <= P2's.
  - **Then** a fresh look-alike round (round 40's design, owner blind-checked labels) to ship.
  - Interacts with the C1 note in CLAUDE.md ("C3 zeroing a present object on a flat-looking photo"): more checking
    means more chances at that open gap.
- The other 9 are small and mixed (4 flat, 2 counts of 3+, 3 kept by the crop check); nothing to propose.

**Screen result (2026-12-23): PASS on seen data — earns a fresh round, not a ship.** VisionBench
`q1b_crop_all_screen.py` (rules `693b997`, harness fix `b433f8a`, result `48da649`):

| Rule | Bar | Result |
| --- | --- | --- |
| Absent look-alikes counted 0 | >= 15 of 43 | **36 of 43** |
| Present sent to 0 | <= 1 of 80 | **0 of 80** |
| Median crop-check time per item | <= 15.77 s (P2's added time) | **2.19 s** (p90 3.59) |

- Round-40 projection (every other item keeps its P2 result): absent counted 0 **72.9 -> 91.7%**; present exact
  **92.4 -> 91.5%** (one more loss: barn 2 -> 1; LFM3 denied a box on 7 of 80 present items, CLIP vetoed the rest).
- Kept absent items: alpaca/llama, sheep/goat, chair/side table, chisel/screwdriver (LFM3 said YES), and three LFM3
  denied but CLIP overruled (surfboard/snowboard, wolf/husky "dog", rake/shovel "saw").
- Drift: on P2's 51 fired items, 64 of 65 box decisions match the onnxruntime 1.30 cache (98.5%).
- **Cautions before a fresh round.** (1) Round 40's present objects are look-alike-pair categories at counts of 1-2;
  in real use the check would run on *every* agreeing photo count of 1-2, so present-object loss on generalist images
  is unmeasured. A second seen-data screen on round 33's photo counts (present objects, C1's gate set) would measure
  it cheaply. (2) More checking means more chances at the open "C3 zeroes a present object on a flat-looking photo"
  gap. (3) The speed figure is the crop check alone; shipped P2 also spends a second detect and SAM 3 that this arm
  would remove, so the arm should be faster than shipped, but that needs a timing check on the real path.
**Round 33 screen (2026-12-23): FAIL — the arm is not safe on generalist photos as specified.** VisionBench
`q1b_crop_all_r33_screen.py` (rules `6fea419`, result `22081c1`): the 79 round-33 photo counts the arm would newly
check (61 present, 18 absent), re-run through the shipped pipeline for their boxes (none moved out of the condition).

| Rule | Bar | Result |
| --- | --- | --- |
| Present sent to 0 | <= 1 | **3 — FAIL** (fedora -> "hat", bowl -> "plate", airplane -> "helicopter") |
| Present exact lost | <= 2 | 2 (pass) |
| Median crop-check time | <= 15.77 s | 1.86 s (pass) |

- Reported: absent (truth 0) zeroed 14 of 18; round-33 projection exact 64.5 -> 69.7%, absent 63.2 -> 79.3%,
  present 65.3 -> 63.9%. LFM3 denied 7 of 61 present items; CLIP vetoed 4 and agreed on 3.
- Two of the three losses were CLIP near-ties against a broader or neighbouring name (0.49 vs 0.51, 0.47 vs 0.53); on
  round 40 the look-alike names are narrow, which is why it passed there. A CLIP margin would be a **new arm**, read
  off this seen set: it needs its own rules and data that has not been looked at, and is not proposed here.
- **Q1(b) stops here unless the user reopens it.** The round-40 gain is real, but the arm as specified fails its
  generalist safety rule, so no fresh look-alike round is built for it.

- **Found while running it: a latent load race in `lfm3_onnx`.** (Fixed 2026-12-23 in FusionVisionMCP: `transformers`
  is imported on the calling thread before the pool; `tests/test_lfm3_onnx_load.py` pins it.) R2's parallel load imports `transformers` from two
  worker threads (`_load_tokenizer`, `_load_image_processor`); when LFM3 is a process's first `transformers` user this
  raises `ImportError: ... partially initialized module 'transformers.utils'`. Unreachable through the server today
  (Grounding DINO or Florence-2 always loads first in `count_objects`), but a standalone caller hits it. Fix: import
  `transformers` on the calling thread before the pool. LFM2.5's parallel load has one importing thread and is not
  affected.

A detect absent-boxing idea that could still work would have to *remove or flag* the box set as a whole, and the
0.1 numbers say cross-detector agreement is too weak a signal for that; it would need a new signal, not a new rule.

## 1. The CV-quality scoreboard, and who owns each row

Figures come from the 2026-12-16 phase-11 run #5 scoreboard (preserved in
[archive/Improvement_Plan_2026-12-18.md](archive/Improvement_Plan_2026-12-18.md), which is **done and archived
2026-12-22**), the tool descriptions in `src/fusion_vision_mcp/tools/` and `constants.py`, and the measured-assertion
table in [archive/Tool_Assertions_Plan.md](archive/Tool_Assertions_Plan.md). They are seen sets; fresh rounds confirm
any ship. "Owner" is where the row is already worked. With the 2026-12-18 plan closed (its Track C confidence and
top-box items failed their gates, Track T went NO-GO, Track M closed for now), the live owners left are the approved
addendum ([Lagging_Tools_Improvement_Plan_2026-12-18.md](Lagging_Tools_Improvement_Plan_2026-12-18.md), section 2,
nothing run yet) and the approved [Handoff_And_Specialists_Plan.md](Handoff_And_Specialists_Plan.md) (owns caption
A4). This plan takes a row away from neither.

| Gap | Now | Frontier / ceiling | Gap | Owner | This plan |
| --- | --- | --- | --- | --- | --- |
| `count_objects`, flat 6+ | 40.0% (r35) | Gemini 95.6% | -55.6 | none — the flat shape-class Stage 0 failed 2026-12-18 and Track M closed for now (2026-12-22) | no new candidate; see graveyard |
| `count_objects`, vector charts | 51.5% (r35) | Gemini 98.5% | -47.0 | none — Track M closed for now | watchlist only (Q5) |
| `ocr`, heavy blur | 62.2% key phrases | ~97% upper bound | ~-35 | none — the `degraded_text` honesty field failed its gate 2026-12-19; Surya closed 2026-12-22 (it invents text) | honesty stays in the shipped descriptions, not a pipeline fix — nothing proposed |
| `query_image`, text questions | 71.0% | 94.2% | ~-23 | addendum §2 (approved, nothing run) | no duplicate |
| `count_objects`, photos | 64.5% (r33 replay, C1/C3/P2) | 86.6% | -22.1 | none — the count calibrator failed 2026-12-19 and the user closed confidence work (no count probability field) | **Q1(b)** mines the residual |
| `query_image` overall | 85.2% contained | 94.2% strict | -13.0 | none — Track M closed; Gemma 4 closed by the user 2026-12-22 | watchlist only (Q5) |
| `detect_objects`, first box right | 71-73% (description, 2026-11-06 verification sets); 67.6% (run #5 mix) | — | — | none — the top-box rule (Track C item 2) failed its gate 2026-12-19 | **Q1(a)** |
| `detect_objects`, absent objects boxed | 21% of checked-absent that fit the scene (description); 9.5% absent-boxed on run #5's phase-11 mix (different denominators — both records) | 0% | — | none | **Q1(a)** |
| `verify_presence`, wrong yes | ~7% on fresh photos (Q2-F description); inventions flagged 46.9%, present objects lost 0.5% | — | — | shipped (Q2-F, 2026-11-05); the flat-image skip is measured-correct (round 21 flagged a third of objects there, with no truth — `VERIFY_OBJECTS_FLAT_NOTE`) | nothing — extending the check to flat images is not proposed |
| `count_objects`, absent look-alikes counted | 69.1% of look-alikes counted (Tool_Assertions, pre-C3); counted-0 went 43.5 -> 63.0% (r38, C3) and 55.7 -> 72.9% (r40, P2) — shipped; the residual ~27% has no owner | — | — | C3/P2 narrowed it; residual unowned | **Q1(b)** |
| `spatial_relations`, contact | 92% (Tool_Assertions; held-object pairs agree with the user 83%) | — | — | the open "5 px tolerance" idea names SAM 3 masks, which `spatial_relations` stopped using 2026-10-13 — likely stale | **Q2** |
| `spatial_relations`, containment | 84% (Tool_Assertions); already mask geometry with occlusion-hole filling (67.6% -> 83.8% when it shipped; `tests/test_geometry.py` pins the hole-filling) | — | — | none | **Q2** checks whether an open item exists at all |
| `ocr` photos (answers read) | 78.6% (r22) | 87.0% | -8.4 | none — Track M closed; Surya closed | Q5's per-watt rule applies if intake reopens |
| `caption` key facts | 72.0-73.0% (run #5) | label ceiling 77.1% | ~-4 | [Handoff_And_Specialists_Plan.md](Handoff_And_Specialists_Plan.md) owns A4 and the escalate re-derivation (approved 2026-12-16, nothing run) | **Q4** adds one sequencing note |
| `classify_image` | 197/198 at p>=0.5 | — | — | done | nothing |

## 2. Proposals (all CPU-light; every one names its budget before it runs)

### Q1 — Cross-detector consensus on `detect_objects`, and error-mining the count residual

- **Target.** `detect_objects` boxes 21% of checked-absent objects that fit the scene (its description, 2026-11-06 verification sets; 9.5% absent-boxed on run #5's phase-11 mix — different denominators, both records), and its top box is right 71-73% / 67.6%. The *count* half of the old consensus idea is mostly shipped already: C1 re-makes counts of 1+ from LFM3's own boxes (2026-11-27), C3 crop-checks disputed 1-2 photo counts with LFM3+CLIP (2026-11-29: absent-counted-0 43.5 -> 63.0%), P2 extends the crop check to agreeing low-score counts (2026-12-04: 55.7 -> 72.9%). Genuinely open: detect's absent boxing, and the ~27% of look-alikes that still survive C3/P2.
- **Technique.** (a) For `detect_objects` on photos (SAM 3 primary, Florence-2 fallback — `constants.py` `DETECT_*`): when a returned box has no counterpart box (IoU >= 0.5) from Grounding DINO — the same tiny detector `count_objects` loads on the photo path (`analysis.py` `choose_count_backend`) — mark it `contested: true` and move it below the uncontested boxes. Reorder, not drop: gate V already tried *dropping* boxes a second model rejects (CLIP) and failed its recall bar (precision 25.4 -> 28.7%, recall -3.4 against a -3 limit, `detect_verify_gate.py`). (b) Zero-compute first: DuckDB over the cached r33/r40 replay results to list which absent look-alikes still pass C3/P2 and what they share; only a found pattern earns a new trigger, and no trigger is proposed here.
- **Budget (fixed before any run).** (a) +0 s when detectors agree (the common case); <= 2 s median on contested items; one extra resident model in the detect session only (Grounding DINO, already loaded by any photo count) — against the ~0.3 GB headroom the NEXT_GEN audit measured, so (a) queues behind NEXT_GEN's memory decisions. (b) hours of DuckDB, zero model calls.
- **Bars.** (a) absent-boxed on the fixture sets 21% -> <= 12%, with first-box-right and overall recall not lower (gate V's -3 recall limit is the guard); a fresh round confirms. (b) no bar until the mining finds a pattern; a found pattern gets its own bar in a follow-up.
- **Risk.** Grounding DINO fails literal-name controls ("ball", "rod" -> 0 boxes), so its silence must never be the veto — a downgrade requires the *shipped* box disagreeing, and a missing second box leaves the first uncontested. The `contested` flag is a disagreement fact between two shipped detectors, not a calibrated probability — the count calibrator failed and the user closed confidence work (2026-12-19, no count probability field), and this does not reopen it. The top-box rule (Track C item 2) failed its gate on 2026-12-19; arm (a) shares its subject and must clear its own fresh bar rather than assume continuity.

### Q2 — `spatial_relations`: check whether anything is still open (zero new models)

- **Target, corrected by the record.** Contact 92%, containment 84% (Tool_Assertions; held-object pairs agree with the user 83%). Two premises in the original draft of this plan were wrong. Containment is *already* mask geometry: it shipped as how much of one object's mask lies within the other's outline (67.6% -> 83.8% when it shipped), and `tests/test_geometry.py` pins that an occlusion hole is filled before containment is measured — there is no proxy rule to re-derive. The "5 px contact tolerance" open idea names **SAM 3** masks stopping a few pixels short of a hand; `spatial_relations` has run SAM2 masks since the 2026-10-13 revert (SAM 3 mask-based scoring was worse: 54 of 106 pairs vs 88 for Grounding DINO + SAM2), and the 2026-12-19 mask-export gate chose SAM2 over SAM 3's own masks (98% vs 84% inside the box). No record measures whether SAM2 masks share the shortfall, so the idea is stale, not proven wrong.
- **Technique.** One zero-model-cost step first: on the existing 12b held-object fixtures — and the mask export that shipped with Track N on 2026-12-22 — measure how far SAM2 mask boundaries sit from the contact ground truth. Do SAM2 masks also stop short at hands and other fine boundaries? If they do, re-arm the tolerance for SAM2 with a bar fixed before scoring; if they do not, close the tolerance item as stale, and the contact row with it.
- **Budget.** Milliseconds per relation over existing masks; the only real cost is a fresh held-object round if the fixture evidence earns one (the user's image budget, D3-style).
- **Bars.** Set only if the fixture step says a tolerance is worth scoring: contact >= 93% on a fresh set (it must clear the 92% it replaces, not tie), no contact regression from the shipped rule, near-miss negatives not newly called contact.
- **Risk.** Scoring a tolerance on the seen 12b set alone would be tuning on tune data — a fresh round is the gate, and if it cannot be spent, this stays parked rather than scored on the seen set.

### Q3 — The stray-filter retry for PP-OCRv6's medium models: geometry over OCR boxes this time

- **Target.** The open idea, verbatim from the registry: the medium models read more (+8 net on round 22's tune) but emit stray single characters and CJK glyphs on text-free images, strays score like real text, so "a confidence floor can't remove them. Needs a new idea for telling strays from text." The new idea: **strays are geometrically lonely** — single real characters almost never sit alone on a page; strays do. This is geometry over OCR boxes, which the rules gate separately and allow, not the banned pixel-colour heuristics.
- **Technique.** A post-read filter in `ppocr_engine.spans`: drop a span only when it is (a) a single character or CJK glyph, (b) no other accepted span within a radius of ~2x its own height, and (c) its confidence under the medium models' measured stray band. All three conditions together; any two alone leave it in. Rule picked on the text-free fixtures, frozen before any real round is scored.
- **Budget.** Zero model cost, zero new memory, < 5 ms a page. The medium models themselves are not a memory add (PP-OCRv6 recognisers swap inside the 0.5 GB slot).
- **Bars.** Every text-free fixture (the sets the October tune scored on) returns empty; strays gone on a re-run of the cached medium-model arm; key phrases on real pages not lower than the small-model baseline (the +8 the medium tune bought must survive the filter). A fresh round 22-equivalent confirms, because r22's 154 confirm questions are used up.
- **Risk.** A real lone character (a sign with one glyph, a page number) gets dropped — condition (c) is what keeps this rare, and the drop is *reported* (`low_confidence`/a note), not silent. If the fixtures say the radius rule breaks, close the row again; two failed filter ideas (confidence, this) would close it for good.

### Q4 — `caption`: owned by the Handoff plan; this plan adds one sequencing constraint

- **Correction.** The draft of this plan proposed A4 (a checked second pass on `deep`, keep each addition only if SAM 3 boxes it) and an offline re-derivation of "escalate to `deep`" from cached captions. Both are already owned, verbatim, by the approved [Handoff_And_Specialists_Plan.md](Handoff_And_Specialists_Plan.md) (2026-12-16, nothing run yet): "Run A4, the second pass on `deep` checked by SAM 3" and "Re-derive 'escalate to `deep`' from cached captions, offline, before any run." This plan does not duplicate them; it records two facts that run should carry:
- **Fact 1.** The escalation premise dates from when the default caption was Florence-2 (worth about +2 then). The default is LFM2.5-VL-3B now and `deep` is the same model in bf16 with 4 tiles (74.8% vs the default's 72.0-73.0% on run #5) — the offline re-derivation is what decides whether an escalation class exists at all.
- **Fact 2.** Escalation loads the ~7 GB HF deep copy more often, which interacts with NEXT_GEN M-N3 (the deep-copy release policy, still the user's decision). An auto-escalate plus a never-released deep copy is the worst combination; no escalation runs until M-N3 is settled.
- **Budget.** None here — this plan proposes no run for this row.

### Q5 — Watchlist item, not a proposal: bigger models must *beat the budget*, not just the scoreboard

- **Target.** The largest gaps (flat 6+ at -55.6, charts at -47.0, VQA -13.0, heavy blur ~-35) are model-intake rows. Track
  M is closed for now (2026-12-22: Gemma 4 closed by the user as worse than shipped LFM2.5; Ferret-UI research-only;
  Surya closed — it invents text). Its Stage 0 process (CPU speed, peak memory, answer format, the C0 controls) is
  still the gate any future candidate must pass. This plan adds one condition to any candidate the watchlist brings:
  **the quality bar is per-watt.** A candidate
  must beat the shipped model *at equal or lower cost per call* (median seconds + resident GB), or justify the overrun
  explicitly for the user's decision — the suite's fast/light constraint is a gate, not a tiebreaker.
- **Why this line exists here:** the graveyard (section 3) is full of accurate-but-unusable entries — PaliGemma 2 3B
  (parked, "too big for the gain"), Restormer (+0.8 at ~41 s a page), Granite-Docling 258M (unfinished after 62 min
  on CPU). Track M's monthly intake is the right process; this is the budget discipline bolted onto it.
- **Not a proposal to run now.** No screen is requested here; the condition applies if and when the user reopens
  model intake.

## 3. The graveyard: not re-proposed, so the next audit does not re-litigate

Tried and failed/closed, with the reason — every one of these looked like a CV-quality win and was not:

- **Restorers / super-resolution / upscaling** (Restormer +0.8 at 41 s a page; 1.5x upscale and the blur plan's B2 arm
  both ~+0; ESRGAN/Real-ESRGAN are Chinese-origin; the Laplacian blur trigger was 36% wrong). Heavy blur stays an
  honesty field (`degraded_text`), not a pipeline fix.
- **Flat-6+ / chart counting by geometry or grouping** — three definitions of "one mark" failed (colour regions, CLIP
  naming over SAM2 segments, and the 2026-12-18 shape-class Stage 0: positives regressed 9/10 -> 6/10, occluded
  instances form their own shape class; plus 20.2 s median SAM2 time, 2x the budget). Closed until Track M's model.
- **Small-model swaps for `query_image`/`measure_framing`** — Granite Vision 5B/3.2B, Phi-4-multimodal (no CPU ONNX
  build), Gemma 4 E4B UD-IQ2 (failed every control), LFM3 for VQA/caption/deep (worse everywhere it was tried),
  Moondream2 retirement for `measure_framing` (both replacement models failed). Reopen only via Track M Stage 0.
- **CLIP-on-crops naming** (rejected true petals, accepted a ball's spots) and **pixel-colour heuristics** — both
  banned by the standing rules, both recorded failures anyway.
- **Fine-tunes and LoRAs** — gated on the suite reaching "good"; DINOv2 probes got *worse* with more labels.
- **The excerpt/length and prompt angle on LFM2.5/LFM3** — no prompt, tile, token or threshold screens, per the
  2026-12-18 plan's section 10; NE already shipped on the excerpt rule.
- **OCR zoning by ink or by OCR-box grouping** — both failed the owner's look (16 b of 24 and 16 b of 36 cards);
  "it would need a layout model, which means a new model."
- **Real-world table structure readers** — TableFormer (41 vs 40, bar +5), Granite-Docling (62 min, unfinished),
  TableReadLab port (15 vs 15, CI -4 to +4, closed), and Track T's `tables_grid.py` retry, which went **NO-GO on
  2026-12-22**: 20 of 32 real tables right vs the shipped `aggressive`'s 25 (paired -5, CI -9 to -1), partly ruled
  16 vs 18. Real-world table structure stays an open gap with no untried direction.
- **Confidence and status fields for count/detect (2026-12-19)** — the count calibrator reached no cut at 96% on fit
  (test AUROC 0.762) and the user closed confidence work there ("no count probability field"); Track C items 2-3
  (`unread_regions`, `degraded_text`, and the detect top-box rule) also failed their gates the same day. Not
  re-proposed; Q1's `contested` flag is deliberately not one of these.
- **Gate V: dropping detect boxes a second model rejects** (`detect_verify_gate.py`) — precision 25.4 -> 28.7% but
  recall -3.4, past the -3 limit, so not shipped. Reordering contested boxes (Q1) is allowed; dropping on
  disagreement is not.
- **SAM 3 masks as `spatial_relations`' mask source** — tried and reverted 2026-10-13 (54 of 106 pairs vs 88 for
  Grounding DINO + SAM2; masks stop short of a hand); the 2026-12-19 mask-export gate independently chose SAM2
  (98% vs 84% inside the box). Any spatial mask work builds on SAM2.

## 4. Order, budgets, and how this fits the live plans

| # | Step | Cost | Depends on |
| --- | --- | --- | --- |
| 1 | Q3 stray-filter rule on fixtures, then the cached medium arm | zero model cost | nothing — can start first |
| 2 | Q1(b) count-residual mining over the cached r33/r40 replays (DuckDB) | zero model calls | nothing |
| 3 | Q2 fixture check: do SAM2 masks stop short at contact boundaries? | zero model cost | nothing — can start first |
| 4 | Q1(a) detect consensus, fixtures then fresh round | <= 2 s median on contested only | NEXT_GEN's memory decisions (the ~0.3 GB headroom) |
| 5 | Q2 tolerance scoring, only if step 3 earns it | the user's image budget | the user's go on a fresh round |
| 6 | Q5 per-watt bar, applied if model intake reopens | zero — a rule, not a run | the user reopening intake |
| — | Q4 (A4 + the escalate re-derivation) | none — owned by the Handoff plan | run there, after M-N3 is settled |

Every step stops for the user's go; bars are fixed before runs; fresh rounds before "shipped"; changed figures update
the tool descriptions, `manifest.json` and the README tiers. Nothing in this plan adds a model, a dependency, a GPU
path, or a Chinese-origin model (a preference, not a bar); nothing tunes Grounding DINO or PP-OCRv6 beyond using them
as they ship (Q3 filters their *output*, which is the allowed direction while they wait for replacement).

**Relation to the other plans:** Improvement_Plan_2026-12-18 is **done and archived (2026-12-22)** — its failures and
closures are carried in section 3 here so no future audit re-proposes them. The Lagging addendum keeps its one live
section (text-question split/extractor; its flat Stage 0 is closed). The Handoff plan owns caption A4 and the
escalate re-derivation. NEXT_GEN (speed/memory) is complementary: M-N1 and M-N4 were dropped on the user's review,
M-N3 (the deep-copy release policy, still the user's decision) gates any escalation, and its memory decisions gate
Q1(a)'s one extra resident detector; its savings are what keep multi-detector sessions affordable.
