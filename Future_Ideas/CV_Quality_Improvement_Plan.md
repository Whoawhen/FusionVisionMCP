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

Figures are the 2026-12-16 run #5 and the rounds cited in the record (a seen set; fresh rounds confirm any ship).
"Owner" is where the row is already being worked: this plan does not take a row away from the live
[Improvement_Plan_2026-12-18.md](archive/Improvement_Plan_2026-12-18.md) or its approved addendum
([Lagging_Tools_Improvement_Plan_2026-12-18.md](Lagging_Tools_Improvement_Plan_2026-12-18.md)); it adds to them.

| Gap | Now | Frontier / ceiling | Gap | Owner | This plan |
| --- | --- | --- | --- | --- | --- |
| `count_objects`, flat 6+ | 40.0% (r35) | Gemini 95.6% | -55.6 | Track M (geometry Stage 0 FAILED 2026-12-18) | no new candidate; Q3 leverages SAM 2 only |
| `count_objects`, vector charts | 51.5% (r35) | Gemini 98.5% | -47.0 | Track M | watchlist only |
| `ocr`, heavy blur | 62.2% key phrases | ~97% upper bound | ~-35 | none (honesty via Track C `degraded_text`) | honesty is the answer, not a fix — nothing proposed |
| `query_image`, text questions | 71.0% | 94.2% | ~-23 | addendum §2 (miss split → extractor) | no duplicate; Q4 depends on its outcome |
| `count_objects`, photos | 64.5% (r33 replay, C1/C3/P2) | 86.6% | -22.1 | Track C item 1 (count confidence) | Q1 attacks the look-alike half |
| `query_image` overall | 85.2% contained | 94.2% strict | -13.0 | Track M | watchlist only |
| `detect_objects`, first box right | 71-73% | — | — | Track C item 2 (top-box rule) | Q1 |
| `detect_objects`, absent objects boxed | 21% | 0% | -21 | no owner | **Q1** |
| `verify_presence`, wrong yes | ~7% on fresh photos | — | — | shipped Q2-F, no open step | **Q1** |
| `count_objects`, absent look-alikes counted | 30% counted 0; 69% of look-alikes counted | — | — | open (C3, P2 narrowed it) | **Q1** |
| `spatial_relations`, contact | 92% | — | — | open: 5 px tolerance, needs fresh set | **Q2** |
| `spatial_relations`, containment | 84% | — | — | no owner | **Q2** |
| `ocr` photos (answers read) | 78.6% (r22) | 87.0% | -8.4 | Track M | Q5 helps the model side of it |
| `caption` key facts | 72.0-73.0% | label ceiling 77.1% | ~-4 | Track M; A4 open | **Q4** |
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
