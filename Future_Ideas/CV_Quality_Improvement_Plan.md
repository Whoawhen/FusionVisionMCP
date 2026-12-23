# CV-quality improvement plan (2026-12-22)

Status: **proposed, nothing run.** A separate plan from [NEXT_GEN_IMPROVEMENT_PLAN.md](NEXT_GEN_IMPROVEMENT_PLAN.md)
(speed/memory, same date). That plan makes the server fast and light; this one makes what it *sees* better — under the
same hard limits: **CPU-only, no model larger than what ships today, every proposal carrying its own latency and memory
budget fixed before its run.** A quality win that doubles a tool's median time is a fail here, not a win.

Standing rules carried over unchanged: VisionBench-only measurement; bars fixed before runs; fresh rounds before
"shipped"; no restorers or super-resolution; no prompt/tile/threshold screens on LFM2.5 or LFM3 (reading token
probabilities is allowed); no fine-tunes or LoRAs until the suite is "good"; no GPU; Chinese-developed models are a
preference against, not a bar; no heavy tuning of Grounding DINO or PP-OCRv6 while they wait for replacement;
`pytest tests -q` and replay fixtures after every change; a changed figure updates the tool description, `manifest.json`
and the README tiers.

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

### Q1 — Cross-detector consensus: cut false boxes and false "yes" with models already loaded

- **Target.** Three failure modes share one cause: a single detector's over-confidence on look-alikes. `detect_objects` boxes 21% of absent objects; `verify_presence` says yes wrongly ~7% of the time; `count_objects` counts 69% of absent look-alikes. Three *different* models already in memory see the same image: SAM 3 (photos), Grounding DINO, and LFM3-VL-2B (boxes). Where two disagree, the answer today is whichever fired.
- **Technique.** A disagreement check, not a new model and not tuning: when a photo-path box has no counterpart box (IoU >= 0.5) from the second available detector, mark it `contested: true` and — for `detect_objects` only — move it below the uncontested boxes instead of trusting the order. `verify_presence` already cross-checks a "yes" with `detect_objects`/`count_objects`; the addition is a *second* cross-check for the kinds it currently skips, on the same evidence, no new calls. The `count_objects` look-alike half (absent items with 1-2 counted) gets a one-question LFM2.5-VL crop check per contested box — the one place new inference is spent, and only on disagreement.
- **Budget (fixed before any run).** +0 s when detectors agree (the common case); <= 2 s median on contested items; <= +4 s p90; zero new models, zero new memory above today's peaks (all three detectors are already resident in a detect-then-count session).
- **Bars.** VisionBench, on fixtures first then a fresh round: absent-object boxing 21% -> <= 12%; wrong-yes ~7% -> <= 4%; no loss on first-box-right (the uncontested order is unchanged); `count_objects` photo exact rate not lower than r33 replay. A miss on any bar drops the arm that missed it — they are separable arms.
- **Risk.** Grounding DINO fails literal-name controls ("ball", "rod" -> 0 boxes), so it cannot *veto* SAM 3 on its own; the consensus rule must require agreement for a downgrade, never a single detector's silence. The NEXT_GEN M-N4 screen (SAM 3 replacing Grounding DINO) interacts: if M-N4 ships, Q1's second detector changes — re-run Q1's bar after any M-N4 ship.

### Q2 — `spatial_relations`: finish the two open geometry items (zero new models)

- **Target.** Contact 92%, containment 84% — both measured on masks the tools already compute. Two open items: the 5 px contact tolerance for SAM 3 masks (Gate T's guard was written wrongly; waits on a fresh held-object set, round 12b), and containment, which has no open step despite being the weaker figure.
- **Technique.** One fresh held-object round (the user's image budget, D3-style) scored for both: (a) contact with the 5 px tolerance re-armed correctly, bar fixed before scoring; (b) containment re-derived from mask *geometry* — area overlap ratio and the fraction of the inner object's mask inside the outer's, with a hole/enclosure check — rather than whatever proxy rule is shipped. Both are code-only over existing SAM2 masks; no model loads, no inference, milliseconds per relation.
- **Budget.** Round build: the only cost, and it is the user's images. Runtime: <= 10 ms per relation over today.
- **Bars.** Contact >= 93% (the tolerance must clear the 92% it replaces, not just tie); containment >= 86% with no contact regression; near-miss negatives (a documented pair from the round) not newly called contact.
- **Risk.** A tolerance helps contact and can false-positive near-misses; that is what the bar decides. If the fresh round cannot be spent soon, this stays parked rather than scored on the seen set.

### Q3 — The stray-filter retry for PP-OCRv6's medium models: geometry over OCR boxes this time

- **Target.** The open idea, verbatim from the registry: the medium models read more (+8 net on round 22's tune) but emit stray single characters and CJK glyphs on text-free images, strays score like real text, so "a confidence floor can't remove them. Needs a new idea for telling strays from text." The new idea: **strays are geometrically lonely** — single real characters almost never sit alone on a page; strays do. This is geometry over OCR boxes, which the rules gate separately and allow, not the banned pixel-colour heuristics.
- **Technique.** A post-read filter in `ppocr_engine.spans`: drop a span only when it is (a) a single character or CJK glyph, (b) no other accepted span within a radius of ~2x its own height, and (c) its confidence under the medium models' measured stray band. All three conditions together; any two alone leave it in. Rule picked on the text-free fixtures, frozen before any real round is scored.
- **Budget.** Zero model cost, zero new memory, < 5 ms a page. The medium models themselves are not a memory add (PP-OCRv6 recognisers swap inside the 0.5 GB slot).
- **Bars.** Every text-free fixture (the sets the October tune scored on) returns empty; strays gone on a re-run of the cached medium-model arm; key phrases on real pages not lower than the small-model baseline (the +8 the medium tune bought must survive the filter). A fresh round 22-equivalent confirms, because r22's 154 confirm questions are used up.
- **Risk.** A real lone character (a sign with one glyph, a page number) gets dropped — condition (c) is what keeps this rare, and the drop is *reported* (`low_confidence`/a note), not silent. If the fixtures say the radius rule breaks, close the row again; two failed filter ideas (confidence, this) would close it for good.

### Q4 — `caption`: the two open ideas, re-derived before anything runs (zero model cost first)

- **Target.** Key facts 72-73% against a 77.1% label ceiling — a ~4-point row, most of which Track M owns via better models. Two open ideas are pre-model and cost nothing to re-check: A4 (a checked second pass on `deep`, keep each addition only if SAM 3 boxes it) and the escalate-to-`deep` premise (worth about +2 when the default was Florence-2; both slots are LFM2.5-VL now, so the premise must be re-derived from cached captions before it can run).
- **Technique.** Step 1 is zero-compute: DuckDB over the cached captions and the run #5 replies JSONL (6.9 MB, never read into context) — which images does `deep` actually answer better, and is there a predictable signal (long images, small text, clutter) that would justify escalation at all. A4 runs only if step 1 says `deep` is reliably better on a class worth escalating to; A4's own bar is the registry's: key-facts gain CI > 0 over a length control, CHAIR no worse, within `deep`'s 35 s.
- **Budget.** Step 1: hours of DuckDB, zero model calls. A4 if earned: `deep` path only, opt-in, no change to the default 14.9 s median.
- **Bars.** A4: as the registry fixes them. Escalation (if step 1 justifies it at all): >= +2 key facts on the escalated class, no regression elsewhere, and the escalation budget <= +10 s median on the escalated class only.
- **Risk.** Escalation loads the 7 GB HF deep copy more often — this interacts with NEXT_GEN M-N3 (the deep-copy release policy). Decide M-N3 first; an auto-escalate plus a never-released deep copy is the worst combination, and this plan does not propose escalation until M-N3 is settled.

### Q5 — Watchlist item, not a proposal: bigger models must *beat the budget*, not just the scoreboard

- **Target.** The largest gaps (flat 6+ at -55.6, charts at -47.0, VQA -13.0, heavy blur ~-35) are Track M model-intake
  rows, and Track M already runs a Stage 0 that checks CPU speed, peak memory, answer format and the C0 controls.
  This plan adds one condition to any candidate the watchlist brings: **the quality bar is per-watt.** A candidate
  must beat the shipped model *at equal or lower cost per call* (median seconds + resident GB), or justify the overrun
  explicitly for the user's decision — the suite's fast/light constraint is a gate, not a tiebreaker.
- **Why this line exists here:** the graveyard (section 3) is full of accurate-but-unusable entries — PaliGemma 2 3B
  (parked, "too big for the gain"), Restormer (+0.8 at ~41 s a page), Granite-Docling 258M (unfinished after 62 min
  on CPU). Track M's monthly intake is the right process; this is the budget discipline bolted onto it.
- **Not a proposal to run now.** No screen is requested here; the condition applies when Track M brings its next
  candidate.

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
  TableReadLab port (15 vs 15, CI -4 to +4, closed). The retry the registry names is a *geometry-from-OCR-words*
  grid — Track T's `tables_grid.py` go/no-go, which is live and not duplicated here.

## 4. Order, budgets, and how this fits the live plans

| # | Step | Cost | Depends on |
| --- | --- | --- | --- |
| 1 | Q3 stray-filter rule on fixtures, then the cached medium arm | zero model cost | nothing — can start first |
| 2 | Q4 step 1: DuckDB re-derivation of `deep`/escalation from cached captions | zero model calls | nothing |
| 3 | Q1 consensus, fixtures then fresh round | <= 2 s median on contested only | decide M-N4's direction first (NEXT_GEN) |
| 4 | Q2 contact/containment round build + score | the user's image budget | the user's go on a fresh round |
| 5 | Q4 A4, only if step 2 earned it | `deep` path only | M-N3 settled (NEXT_GEN) |
| 6 | Q5 per-watt bar applied to the next Track M candidate | zero — a rule, not a run | Track M's monthly intake |

Every step stops for the user's go; bars are fixed before runs; fresh rounds before "shipped"; changed figures update
the tool descriptions, `manifest.json` and the README tiers. Nothing in this plan adds a model, a dependency, a GPU
path, or a Chinese-origin model; nothing tunes Grounding DINO or PP-OCRv6 beyond using them as they ship (Q3 filters
their *output*, which is the allowed direction while they wait for replacement).

**Relation to the other live plans:** Improvement_Plan_2026-12-18 (Tracks C/S/T/N/M) keeps its order and its six
decisions; the Lagging addendum keeps its two live sections (text-question split/extractor, and its closed flat
Stage 0). This plan adds only rows no live track owns, and it names where it touches theirs (Q1 with Track C item 2,
Q3 with the OCR row, Q4 with A4/escalation, Q5 with Track M). NEXT_GEN (speed/memory) is complementary: its M-N3
decision gates Q4's escalation, its M-N4 outcome re-baselines Q1, and its memory savings are what make Q1's
three-detector sessions cheap to keep resident.
