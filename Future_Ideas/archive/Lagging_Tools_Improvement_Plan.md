# Improvement Plan: Closing the Gaps in FusionVisionMCP's 4 Lagging Tools

> **Status:** **Done 2026-12-07; archived.** Every item is shipped, failed or closed: see **Status** below, the one authoritative table. Approved 2026-12-02; §0.5 overrides later sections where they disagree. What is still open moved to [Open_Ideas_By_Tool.md](../Open_Ideas_By_Tool.md).
> **Supersedes:** [Frontier_Gaps_Orchestration_Plan.md](Frontier_Gaps_Orchestration_Plan.md) (post-Wave 1/2, post-`Q2-F` & `Q4b` outcomes through `2026-12-01`) and coordinates next waves across [OCR_TextVQA_Improvement_Plan_2.md](OCR_TextVQA_Improvement_Plan_2.md), [OCR_Blur_Improvement_Plan_2.md](OCR_Blur_Improvement_Plan_2.md), [Counting_Improvement_Plan_3.md](Counting_Improvement_Plan_3.md), [Query_Image_Improvement_Plan_3.md](Query_Image_Improvement_Plan_3.md), and [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md).
> **Evaluation repo:** `C:\AI\Projects\VisionBench` (per [10-visionbench-testing.md](../../.clinerules/10-visionbench-testing.md) — zero benchmark scripts in this repo, zero accuracy-altering `src/` changes before VisionBench gates pass).

---

## Status (2026-12-07, authoritative)

States: **shipped**, **confirmed, not shipped**, **failed** (a screen or gate missed a bar fixed before the run),
**dropped** (an audit or bound showed it could not pass, so it never ran), **closed**. Scripts are in VisionBench
`benchmarks/`. "Seen" sets have influenced a decision and are no longer fresh; a confirm set used for a gate is
"consumed". Detail for every row is in the sections below and in [docs/history.md](../../docs/history.md).

| Item | Tool | State | Evidence | Data |
| --- | --- | --- | --- | --- |
| Wave 0A repairs | several | shipped 2026-12-02 (not shipped: `cut_loop` on LFM, rod solidity) | `wave0a_*` replays | cached |
| `S1` IO binding + denormal flush | LFM2.5 ONNX | shipped 2026-12-02 (speed level, ~1%) | `wave0b_s1_iobinding.py` | 40 replies |
| `S2` SAM 3 encode cache | `detect_objects` | shipped 2026-12-02 (4 names 26.6 -> 8.9 s) | `wave0b_s2_sam3_cache.py` | 80 calls |
| `CNT-0`, `CAP-0` audits | count, caption | done; fed the bucket rule | cached | cached |
| `CNT-1` LFM3 at 1024 tokens, flat | `count_objects` | failed (6+ +2.2, charts +0.0; bar +10) | `wave1_cnt1_screen.py` | flat r35, seen |
| `CNT-2` P1 + P2 | `count_objects` | failed screen (+4.4, bar +5) | `wave1_cnt2_screen.py` | r38, seen |
| `P2` agreeing-count crop check | `count_objects` | **shipped 2026-12-04** (+17.2, CI 12.0 to 22.4) | `wave1_p2_gate.py` | r40, consumed |
| `VQA-1` (2D excerpt, sharpened, guarded suffix) | `query_image` | failed (no arm's CI above 0) | `wave1_vqa1_screen.py` | all3789, seen |
| `VQA-2` selective 4 tiles | `query_image` | dropped (+1 / -0 on its 47 triggers) | `wave1_vqa2_t4_prescreen.py` | p11, seen |
| `VQA-3` count routing | `query_image` | dropped (oracle bound -1.9 vs +5) | `wave1_vqa3_bound.py` | all3789, seen |
| `OT1` LFM3 `lfm_read`, photos | `ocr` | failed (-2.1) | `wave1_ocr_lfm3_screen.py` | r22 tune, seen |
| `OB1` LFM3 `lfm_read`, blur | `ocr` | failed (1024/off +4.0 vs LFM2.5, CI 0.0 to 9.2; bar CI > 0) | `wave1_ocr_lfm3_screen.py` | pool_tune, seen |
| `OT2`/`OB2` two-signal empty-page gate | `ocr` | failed controls (1 text-free page made non-empty) | `wave1_ocr_lfm3_screen.py` | 165 text-free |
| `OCR-1a` sharpened OT0 / LFM zoom | `ocr` | failed (+1 net, one text-free page non-empty; -4) | `wave1_ocr1a_screen.py` | r22 + pool tune, seen |
| `OCR-1b` gated PP-OCRv6 medium | `ocr` | failed (+1 net, 9.98 s, 18.3% repeats) | `wave1_ocr1b_screen.py` | same |
| `OCR-2` SAM 3 + LFM empty-page rescue | `ocr` | confirmed, not shipped (user, 2026-12-06): +3 of 578, 6.75 s on every empty photo | `wave1_ocr2_confirm.py` | r41, consumed |
| `CAP-1` V `verify_text` on OCR spans | `caption` | **shipped 2026-12-04** (`d19577a`) | `wave1_cap1_screen.py` | p11 text, seen |
| `CAP-1` L sharpened `Visible text:` | `caption` | failed (time; blur-only variant gain 0.0) | `wave1_cap1_screen.py`, `wave1_cap1b_blur_line.py` | r20, seen |
| `CAP-2` text-aware prompt, CLIP type floor | `caption` | failed | `wave1_cap2_screen.py` | tune, seen |
| `CAP-3` `verify_objects` | `caption` | **shipped 2026-12-04** (`88eb1c3`; fresh gap 86.0, CI 76.9 to 93.4) | `wave1_cap3_confirm.py` | coco_chair3, consumed |
| `CAP-4` `Image type:` on `deep` | `caption` | **shipped 2026-12-04** (`88eb1c3`; +1.7, CI 0.9 to 2.7). LFM3 `deep` (A5) failed | `wave1_cap4_deep_type.py` | r21 reused |
| `OCR-3` Restormer on text bands | `ocr` | failed (Stage 0 memory 1.000 GB; screen +0.8, bar +5) | `wave2_ocr3_stage0.py`, `wave2_ocr3_screen.py` | pool_tune + ladders, seen |
| `VQA-4` Granite Vision / Phi-4-mm | `query_image` | failed Stage 0; `VQA-4a` failed; closed | `wave2_vqa4_stage0.py`, `wave2_vqa4a_screen.py` | 20 probes |
| `VQA-5` DINOv2-base probe | defect probe | failed (unseen AUC 0.737 vs 0.810) | `wave2_vqa5_screen.py` | round 10 results |
| `K3` LFM3 for `measure_framing` | `measure_framing` | failed (subject -10.3; busy 42.3% vs 69.2%) | `wave2_k3_lfm3_screen.py` | K1 + box2, seen |
| Waves 3 and 4 | all | done inline: fresh rounds 40, 41 and coco_chair3; merges with replay parity | per item | - |
| Caption A4 (`deep` second pass, SAM 3-checked) | `caption` | never run; in Open_Ideas_By_Tool | - | - |

Still open after this plan (no candidate in hand): flat 6+ counts and vector charts (-48.9 / -42.6), heavy blur
(Restormer and 12 classical arms gave about +0), photo absent look-alikes (narrowed by C3 and P2), `query_image`'s
-6.7 (no new candidate passed Stage 0).

---

## 0. Owner Decisions Locked (`2026-12-02`)

1. **4-Tool Scope Confirmed:** Scope is locked to the four tools with active improvement plans and remaining capability gaps:
   - **`ocr`** (both `🔻` TextVQA photos and `🔻` real blurred images),
   - **`count_objects`** (`🔻` flat crowds / vector charts and photo absent look-alikes),
   - **`query_image`** (`🔻` overall VQA across `count`, `object`, `false premise`, and `text`, plus `structured_analysis`),
   - **`caption`** (`≈` ceiling gap on UI/charts/AI images, object-invention verification, `verify_text` `2.9 GB` memory waste, and `7.0 GB` `deep` model consolidation).
2. **Wave 0A Bug & Contract Fixes Approved:** All concrete codebase bugs and contract drifts uncovered in the `src/` audit (§3.1) are approved to land in Wave 0A with unit tests, including upgrading `batch_analyze_images` (`"caption"`, `"count"`, and `"detect"`) to route through the shipped default pipelines rather than silently falling back to legacy `Florence-2` / raw `Grounding DINO`.
3. **Model Origin & Existing-Project Model Policy (`2026-12-02`):**
   - **Avoid new Chinese-developed models:** Prefer non-Chinese (US, EU, UAE, etc.) models for all **new** additions (`LiquidAI LFM2.5 / LFM3`, `Meta SAM 3 / SAM2 / DINOv2`, `MBZUAI + Google Restormer`, `Microsoft Phi-4-multimodal-onnx`, `IBM Granite-Vision-3.2-2B`, `OpenAI CLIP`). Do not introduce new Chinese model families (`Qwen*`, `NAFNet`, `YOLO-World`, etc.) when viable non-Chinese alternatives exist.
   - **Pragmatic exception for models already in the project (`PP-OCRv6` via `RapidOCR`, `Grounding DINO`):** Where no better non-Chinese alternative passes the gates (`docTR` trailed `PP-OCRv6` by `-13.5 pts`; `SAM 3` and `OWLv2` failed literal C0 counting controls), continuing to leverage and tune the already-shipped `PP-OCRv6` and `Grounding DINO` components behind engine-portable interfaces is **explicitly permitted** (unlocking `OCR-1b` gated `PP-OCRv6` medium rescue if non-Chinese `OCR-1a` leaves a gap, and `Grounding DINO` candidate interplay in `count_objects`).
4. **Plan Committed First:** Committed to `Future_Ideas/Lagging_Tools_Improvement_Plan.md` prior to any implementation edits.

---

## 0.5 Review (Claude, `2026-12-02`): what was checked against `src/`, and what changed

Every Wave 0A claim was checked against the code at `07f6865`. Where this section and a later one disagree, this
section wins; the later sections have been corrected inline where the fix was short.

**Confirmed real (the plan is right):**
- `check_consistency` control question: `"Looking carefully at this image, answer precisely: …"` never matches
  `_VQA_TEXT_LOOKUP` (anchored `^\s*(?:what|which|who|where)`), so a lookup-routed question's control is asked
  **without** the OCR reading it was given (`vqa_answers` re-tests the control text at `analysis.py:1496`).
- `crowd_range`'s returned `reliability` string still says 85.9% (`analysis.py:636`); every description says ~80%.
- `_lfm_extra` never adds accepted lines to `have` (`analysis.py:1312-1320`), so a reply repeating a line adds it twice.
- `aesthetic.py:240/246`: `"an oil painting"[2:]` is `" oil painting"`; and `_enrich_aesthetics` (`analysis.py:455`)
  marks `"digital photograph"` as not photographic.
- `caption(deep=true)` samples (`do_sample=True`, `lfm.py:23`) with no seed: not repeatable.
- `batch_analyze_images` `caption` runs Florence-2 and `count` runs Grounding DINO + `drop_nested` only — neither is
  what the single tools ship. (`detect` already uses `execute_detection`; only `trust` is missing.)
- `inspection._check_anatomy` runs all six parts before returning on no person.
- `domain_router.py` is imported only by `tests/test_domain_router.py`.

**Corrected:**
1. **Wave 0A is not all "zero model gate".** Split it:
   - *0A-i, no measured output moves* (unit tests suffice): `crowd_range` string; `aesthetic.py` leading space;
     `verify_presence` `crowd_range` skip; `inspection` early exit (keep `hand` detected for the probe);
     `_lfm_extra` exact-duplicate drop **plus an offline replay of the 625 cached OT0 replies** showing key-phrase
     recall unchanged (CLAUDE.md: changing that merge otherwise means a fresh round); `batch_analyze_images` parity
     with the gated single-tool pipelines; `domain_router.py` removal; docs.
   - *0A-ii, a measured output moves* (each needs a replay or re-measure before its figure is quoted):
     the `check_consistency` OCR routing fix changes the shipped consistency figures (flags 12%, quiet on 92.5%,
     catches 31%) — **re-fit/replay on round 32's cached answers** before shipping, and keep the old figures out of
     the description until then; seeding and `cut_loop` on `deep` change the 74.8% / CHAIR 16.5% outputs —
     re-run the `deep` caption set (or at least a loop/length check) before quoting; `"digital photograph"` as
     photographic changes a reported field (contract fix, unit test + note in history).
2. **`verify_presence` skip must be conditioned on `det["detector"] == "sam3"`.** On the Grounding DINO fallback
   (SAM 3 gated) and on flat images (Florence-2) an empty `detect_objects` says nothing about SAM 3 at 0.30.
   `crowd_range` never changes `count`, so the presence decision is unchanged by construction either way; the saving
   is ~7 s **only when `possibly_more.upper >= 3`**, not on every `verify_presence` call.
3. **`geometry._radial_lobes` NaN `solidity` is by design, not a counting bug.** The elongated branch returns the
   documented `unmeasured` dict; no code reads `solidity` for a decision (it is only reported). It is a cosmetic
   0A-ii item at most, it is **not** a `count_objects` bottleneck, and fixing it does not make `MiDaS`/`C-Part`
   any more viable (that Wave 2 note's premise is removed).
4. **`Florence-2` is not freed by `CAP-1`.** It still backs `dense_region_caption`, flat-image detection and
   counting, `measure_framing`'s subject box and `process`. `CAP-1` stops `verify_text` from *loading* it (and saves
   the `<OCR_WITH_REGION>` call); it does not remove 2.9 GB from the server. Also, `caption` only computes
   `ocr_pages` when `read_text` is on (default) or Moondream `deep` is the fallback; with `read_text=false` and
   `verify_text=true` CAP-1 must run `ocr_pages` itself. The "`9.9 GB` freed" headline is therefore
   "up to 7.0 GB if `CAP-4` ships, plus one fewer Florence-2 load".
5. **`OCR-1a` sub-item 1 is not text-free-safe by construction.** `_sharpened_extra` runs on **every** page, empty
   ones included (`ocr_pages`, `analysis.py:1270`); accepting 2-digit spans there can make a text-free image
   non-empty. Only sub-item 2 (LFM zoom, which runs only on non-empty pages) has that guarantee. Screen the two
   sub-items as **separate arms** with the `0` newly non-empty control bar applied to each.
6. **`S1` equivalence gate is 20/20, not 19/20.** IOBinding and pre-allocated KV buffers do not change the
   arithmetic, and the decode is seeded; any divergent reply is a bug to explain, not a tolerance.
7. **`VQA-1` is three levers under one pooled gate.** Score each arm alone (`2D excerpt`, `sharpened=True`,
   `256 tok + suffix`) on `all3789`, then the combination; ship only arms that pass alone. `GUARDED_TEXT_SUFFIX`'s
   +4.5 / +6.6 came from the failed `ROUND34` package on sets that are now seen — a screen, not evidence.
8. **`VQA-2` latency:** a `<10%` fire rate keeps the median flat by definition; add a bar on the **triggered**
   items' median (4 tiles cost ~3-4x the 256-token call) so the slow path is visible.
9. **Line references:** `_lfm_extra` is at `analysis.py:1300-1321`, not `634-638` (that is `crowd_range`).
10. **Memory table:** `constants.py` (`Moondream` 5.0 / 4.1, `LFM2.5-VL` bf16 7.0 / 6.6) is what this plan quotes;
    CLAUDE.md's 4.5 GB Moondream2 and 6.4 GB bf16 figures are the stale ones — add to the 0A docs sync.

**User answers (`2026-12-02`):** Decision 3 is the user's own call and stands (Grounding DINO score triggers and
PP-OCRv6 medium are allowed). The whole plan runs in **Opus 5.5**. Wave 0A fixes are repairs, verified on existing
images and cached replays; if a step needs new images or captions, the user is asked first, with a Gemini worker
prompt proposed. The original questions are kept below for the record.

**Wave 0A done (`2026-12-02`, Opus 5.5; record in [docs/history.md](../../docs/history.md), "Wave 0A repairs").**
Shipped: items 1 (control routed as its question; re-measured on round 29: flagged 12.1 → 8.7%, quiet on right
92.5 → 96.7%, catches 30.8% held, error ratio 3.2 → 4.65x, all Gate V5 bars held), the `verify_presence` coherence
fix, 2 (SAM 3 skip, exact; inspection early exit), 4 (`_lfm_extra` repeats: 28 lines on 15 of 625 cached pages, no
score changed; `crowd_range` string), 5 (seed only), 6 (batch parity), 7 (aesthetics; `domain_router.py` removed),
8 (four plans archived, `__init__` tool count). **Not shipped, with the reason:** `cut_loop` on the LFM captioners
(no real loop in ~2,100 cached captions; all 7 hits were repeating document rows it would have cut) and item 3's
solidity (the pixel-centre hull reads a thin rod as 1.12; nan stays). `CAP-0` moves to Wave 0B with `CNT-0`.
**Next: Wave 0B** (`S1`, `S2`, `CNT-0`, `CAP-0`), after the user's go-ahead.

**Wave 0B done (`2026-12-02`, Opus 5.5; record in [docs/history.md](../../docs/history.md), "Wave 0B").**
- **`S1` shipped, speed level:** IO binding plus denormal flush, 40/40 replies identical; median 7.644 s old, 7.670 IO
  binding, 7.561 with the flush. Both pre-registered rules passed; the gain is about 1%, not the plan's hoped-for cut.
- **`S2` shipped:** SAM 3 encodes an image once; 80/80 identical; 4 names on one image 26.6 → 8.9 s; 235 MB held
  (`MODEL_RESIDENT_GB` SAM 3 3.6 → 3.8, peak 7.1 → 7.3).

**Wave 0B audits (`2026-12-02`, cached data only, no model calls).**
- **`CNT-0`.** Flat round 35 (202 rows, `plan_c1_flat_r35_*.jsonl`): under C1 the count is in effect "LFM3 always";
  no present item was lost to Florence-2 returning 0 or to a presence "no". So `CNT-1` sub-lever 1 (guarded 0-rescue)
  has **0 items: dropped**. The 31 target misses (charts and flat 6+; charts exact 36.4%, chart 6+ 26.3%): LFM3's raw
  count under by 12, one full-frame box 4, raw over 13, filter made it worse 4 (2 of them exact before filtering).
  Sub-lever 2 (1024 image tokens) **advances** (16 >= 8); sub-lever 3 (point boxes, nested-filter fix) **dropped**
  (4 < 8). Round 38 (92 absent look-alikes, `step3_c3_gate_rows.jsonl`): 58 zeroed; of 34 survivors, 24 are counts
  of 1-2 with `count_agreement` agreeing (C3 skipped them) → that half of `CNT-2` **advances**; 4 disagreed and C3
  kept them; 6 are counts of 3+ → the 3+ half **dropped**. Grounding DINO scores are not cached, so the `< 0.55`
  trigger needs a Grounding DINO re-run on round 38's existing images in Wave 1.
- **`CAP-0`.** A0-A5 recorded in [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md) ("Screen results").
  A1, A2 and A5 failed on the tune screen; LFM3 is level per word but says half as much. Only the `Image type:` line
  on shipped `deep` (+0.9, CI 0.0 to 2.1, seen images) carries forward, to `CAP-4`'s fresh round.

**Wave 1, sprint 1 (`count_objects`; user's go-ahead 2026-12-02, Opus 5.5).**
- **`CNT-2` screen failed** (VisionBench `wave1_cnt2_screen.py`, rules committed `b25cb41` before the run; round 38,
  seen). Candidate (P1 + P2): absent look-alikes zeroed 63.0 → 67.4% (+4.4, bar +5.0: **fail**); present sent to 0:
  0 (bar ≤ 1); sample.jpg "petal" 0 → 1; C0 controls unchanged; median 17.8 s on triggered items. Sub-arms, reported
  and not gated: P1 alone +0.0; P2 SAM 3 trigger +5.5; P2 score trigger +4.4; P2 either +7.7 (5 and 15 of 79 fired).
  **P1 cost P2 three zeros**: the silhouette called an ambulance, a forklift and broccoli "collapsed rosettes"
  (`separable: "no"`), so the guard shields real look-alikes, not only the flower. P2 alone would have cleared +5,
  but choosing it after the run is fitting the screen: it needs a fresh round of its own (user's call).
- **`CNT-1` screen failed** (VisionBench `wave1_cnt1_screen.py`, rules committed `516f0c0` before the run; flat
  round 35, seen, same LFM3 runner and prompts as C1, only `max_image_tokens` 512 → 1024). Arm A (Florence-2 >= 3, 70
  fired): 6+ 40.0 → 42.2%, charts 51.5 → 51.5%, all 78.0 → 78.0%. Arm B (also LFM3@512 >= 3, 96 fired): 6+ 40.0 →
  40.0%, charts 51.5 → 52.9%, all 78.0 → 78.3%. Bars 1-2 need +10 each: **both arms fail**. Absent 88.0% held, median
  5.46 s, no token-cap hits. More pixels do not fix LFM3's crowd and chart undercounts. The controls bar was
  mis-specified: shipped itself holds 3/8 fixture-name negatives (the flat presence check zeroes the "petal" ones, as
  documented since 2026-10-29), and 1024 changed none of the 36 controls.
- **Sprint 1 ends with nothing shipped.** `count_objects`' remaining open gaps (flat 6+ and charts, absent
  look-alikes) stay open. P2 alone (agreeing 1-2 counts, SAM 3 == 0 or top Grounding DINO score < 0.55, +7.7 on
  seen round 38) **gets a fresh round (user, 2026-12-03)**: round 40, 200 look-alike absent and 120 present 1-2
  Commons photos, worker brief VisionBench `worker_handoff/ROUND40_PLAN.md` (`1954f18`). The gate's rules are fixed
  in its script before any tool runs, after the owner's blind check. Next sprint: `query_image` (`VQA-3`), after the
  user's go-ahead.

**Wave 1, sprint 2 (`query_image`, 2026-12-03, Opus 5.5; VisionBench `8468b4a`).**
- **`VQA-3` dropped without a run: it cannot reach its bar.** On a count of 1+, `count_objects`' answer *is* LFM3's
  box count (C1), which plan 3's Q1 already cached on all 311 `all3789` count questions (-7.1 vs LFM2.5's answer, 34
  gains / 56 losses). The steps around C1 can only zero a count (detector, LFM check) or lower a 1-2 count (C3), and 40
  of the 56 losses are LFM3 *under*counts. With every fixable loss assumed fixed (an oracle), the best case is -1.9
  points under the physical-noun filter (-4.2 without it) against +5.0 (VisionBench `wave1_vqa3_bound.py`). The
  `count_image` sync was tied to this gate, so `query_image`'s cross-check keeps its documented pre-C1 count.
- **`VQA-2` dropped by a cached pre-screen** (`wave1_vqa2_t4_prescreen.py`, rule fixed before reading the subset: run
  the screen only if 4 tiles net >= +2 there). `vqa_premise.py` ran single and 4-tile LFM2.5 on all 325 routed Phase
  11 questions; on the 47 VQA-2 would trigger on (photo, >= 1000 px, empty OCR) 4 tiles changed one answer (+1 / -0).
  Gate V3 (selective tiles, 2026-10) was planned but never run; this is the first measurement of its trigger set.
- **`VQA-1` audit** (`wave1_vqa1_audit.py`, 1,712 routed questions): lever 3a (256 tokens) dropped, 1 answer reached
  the 128-token cap and it is right; lever 1 (2D excerpt) acts on 278 questions (64 wrong); levers 2 (sharpened) and
  3b (`GUARDED_TEXT_SUFFIX`, untested on LFM2.5: its +4.5 / +6.6 were LFM3 in ROUND34) need a model run. Screen
  script `wave1_vqa1_screen.py`, rules fixed in its docstring before the run (the plan's bars per arm; 20-prompt
  parity first).
- **`VQA-1` screen: no arm passes** (run 2026-12-03, 10:33-15:12; parity held: 957/957 OCR readings matched the cache,
  20/20 base answers identical; VisionBench `results/wave1_vqa1_screen.json`). Pooled routed text + no_text, n=1,332:
  `D2` (2D neighbours) +0.2 (CI -0.2 to +0.5; 101 changed, 5 / 1); `SH` (sharpened) +0.5 (CI -0.2 to +1.1; 711
  changed, 15 / 11; median 6.97 s against the 7.0 cap); `GS` (`GUARDED_TEXT_SUFFIX`) -2.4 (CI -4.2 to -0.6; 65 / 245),
  though +10.8 on no_text and +5.9 on no_object: it buys premise refusals by refusing real text. Only rule 1 (CI lower
  bound > 0) failed for D2 and SH; no combination run. **Sprint 2 ships nothing**; `query_image` is unchanged.

**P2 fresh round (round 40) — shipped 2026-12-04.**
- Round 40: 320 Commons photos proposed by the worker (labelled "Gemini 4 Neon (High)", not the Gemini 3.8 Flash the
  brief named), 318 passed the Commons API check (2 exact duplicates of round 16), Sonnet 5.5 counted all blind (7
  disagreements, all absent 0 -> 1), the owner checked 59 (36/40 random agreed = 90%, bar 80%). Final: 192 look-alike
  absent, 118 present (59 ones, 59 twos), 8 dropped (VisionBench `build_round40.py`, `round40_blind*.py`).
- Gate `wave1_p2_gate.py` (rules committed `6f9db88` before any tool ran): look-alike absent counted 0 55.7 -> 72.9%
  (+17.2, CI 12.0 to 22.4; 33 fixed, 23 of them by the SAM 3 half); present exact 93.2 -> 92.4% (one tractor sent to
  0). All three rules pass. Trigger checked on 174 of 310 counts, fired on 51.
- Shipped on the user's decision, cost accepted (`analysis._agreeing_trigger`, `COUNT_P2_SCORE_TRIGGER`). Parity: 81/81
  cached rows replay, 71/71 live source vs gate; +14.8 s median where it does not fire (SAM 3), +12.4 s where it does.

**Wave 1, sprint 3 (`ocr`, 2026-12-04, Opus 5.5; VisionBench `b96d079`, `28abda1`, OCR-2 result after `c00972f`).**
- **`OCR-1a` fails** (`wave1_ocr1a_screen.py`, rules `b14a1c9`): A1 +1 net and one text-free page made non-empty;
  A2 (LFM2.5 on a zoomed text crop) -4 net. Neither reaches +4, so OCR-1b ran.
- **`OCR-1b` fails** (`wave1_ocr1b_screen.py`, rules `f7f857e`): +1 net (stray letters), median 9.98 s (cap 8.0),
  18.3% repeated lines (cap 10%). The medium models' October +8 is already covered by `lfm_read` and the sharpened pass.
- **`OCR-2` passes its screen** (`wave1_ocr2_screen.py`, rules `c00972f`): 0 of 165 text-free pages made non-empty; +3
  net (r22 +2, pool_tune +1) against +2. Caveats: SAM 3 "text" boxed only 2 empty text-free photos, so the two-model
  agreement was tested on 1 of them; reach is 9 of 146 r22 and 3 of 32 blur pages; SAM 3 adds ~6.7 s to every empty
  photo page. **Confirmed on fresh round 41 but not shipped, on the user's decision (2026-12-06; VisionBench
  `wave1_ocr2_confirm.py`, rules `c54fe12`):** 0 of 145 empty text-free photos made non-empty, +3 key phrases of 578
  (250 -> 253, on 2 photos), but SAM 3 boxed no text-free photo (the agreement rule was never exercised) and it adds
  6.75 s median to every empty photo page. **OCR-2 is closed**; see `docs/history.md`.

**Wave 1, sprint 4 (`caption`, 2026-12-04, Opus 5.5; VisionBench `8cd66dd`, CAP-2 result after `eab0206`, CAP-3 after
`f383ea5`).** Rules for each screen were committed before its run. Nothing ships yet.
- **`CAP-1` V, `verify_text` on PP-OCR, passes** (`wave1_cap1_screen.py`, rules `6e0c14c`; 60 phase 11 text images +
  banner + `sample.jpg`): banner read "FusionVisionMCP" exactly, 0 spans on `sample.jpg` (Florence-2: 1); key phrases in
  spans 54.9 -> 74.2%; correction precision level (7 right, 2 wrong each); key phrases in `caption_corrected` level
  (39.3%); reading 1.9 s vs Florence-2's 12.4 s. **Ready to build** (wrapper + parity), on the user's go.
- **`CAP-1` L, the `Visible text:` line:** LW (400 real words, " / " not counted) passes but is near nothing (+0.1,
  CI 0.0 to 0.3, 15 r20 lines changed). LS (sharpened reading) gains +1.2 (CI 0.6 to 2.0), CHAIR level, 0 new text-free
  lines, but **fails L5 on time** (median 16.8 -> 20.1 s, limit +1.5 s). LS+LW +1.3, same time. Shipping LS despite
  the time is the user's call.
- **`CAP-2` fails** (`wave1_cap2_screen.py`). Text-aware prompt ("Describe this image in detail." when the first reading
  has 10+ words): tune +1.1 (CI -0.7 to 2.9; bar +1.5, CI > 0), r20 -0.1, median +5.0 s (16.1 -> 21.1); CHAIR level,
  0 text-free pages fire. It writes ~50% more words without naming more key phrases; the llama-server +2.9 does not
  carry over to the ONNX path. CLIP floor under `Image type:`: no floor passes (0.4 hides 39.1% of kind-disagreeing
  lines, bar 40, and 8.6% of agreeing ones). Both closed.
- **`CAP-3` passes** (`wave1_cap3_screen.py`; coco_chair 300 cached shipped captions, 606 named COCO nouns, 71
  invented): nouns SAM 3 boxes nothing for at 0.125 are invented 81.2% of the time vs 7.8% for boxed ones (gap 73.4,
  CI 58.7 to 86.2; bar 15). It flags 32 nouns, catching 36.6% of inventions and 1.1% of present objects; counting only
  unflagged nouns, CHAIR-i would be 7.8% vs 11.7%. SAM 3 7.2 s median per caption. Round 21 report (no truth): flag
  rates are high on charts (3 of 4), signage (33%) and documents (32%), so a flag there is weaker. **Next:** a fresh
  confirm on `coco_chair3` (never captioned), then build `caption(verify_objects=true)`, on the user's go.
- **`CAP-4`:** CAP-0 closed A5 (LFM3 `deep`), so what remains is the `Image type:` line on `deep` (+0.9 on seen tune).
  Its fresh round needs new labelled generalist images (worker) or a reuse of round 21: the user's call.
- **Outcome (2026-12-04, the user's decisions; `docs/history.md`):** `CAP-1` V shipped as `caption(verify_text)` on
  the `ocr` engine's first-reading spans (`d19577a`). The sharpened `Visible text:` line did not ship: the user asked
  for it only on blurred pages, and that variant (LSB, `wave1_cap1b_blur_line.py`) failed (gain 0.0). `CAP-3` was
  confirmed on fresh `coco_chair3` (gap 86.0, CI 76.9 to 93.4) and shipped as `caption(verify_objects=true)`
  (`88eb1c3`). `CAP-4` passed on round 21, reused (+1.7, CI 0.9 to 2.7), and the `Image type:` line ships on `deep`
  (`88eb1c3`). `CAP-2` is closed. Sprint 4 is done.

**Wave 2 (user's go-ahead 2026-12-06, Opus 5.5).**
- **`OCR-3` (Restormer, OB3) stops at Stage 0** (VisionBench `wave2_ocr3_stage0.py`, rules `5976897`, result `d6855ac`).
  Official v1.0 weights (`motion_deblurring`, `single_image_defocus_deblurring`), exported to ONNX (max diff vs torch
  1.3e-6), onnxruntime CPU. S1 passes: 1.30-1.39 s median per 65,536-pixel crop (bar 1.5 s). **S2 fails:** peak 1.000 GB
  (motion) and 0.999 GB (defocus) over the process start, against < 1.0 GB. Measurement fix recorded: run 1 read the
  peak after the reported-only 768x192 crop (1.9 GB); the committed re-run reads it after the gated crops, as the rule
  states. Either way one text-band crop uses the whole 1.5 s budget, and a 768x192 band takes 3.3 s and 1.9 GB, so a
  blurred page with several bands would cost several seconds. Closed unless the user waives S2.

- **`VQA-4` fails Stage 0** (VisionBench `wave2_vqa4_stage0.py`, rules `e0a5dcd`, result `ffa92d8`; llama.cpp CPU,
  18 threads, Q4b's harness). Granite Vision 5.0-4B (IBM's 2026-12-01 release, added to the plan's 3.2-2B): Q4_K_M@768
  median 7.8 s (bar 8.0) but 2 of 20 yes/no answers start "There is no giraffe..." instead of "No" (bar 0); Q8_0@768
  format clean but 11.5 s; @1024 10.9 / 16.0 s; peak 5.6 GB (bar 8.5). Granite Vision 3.2-2B: 22.8 s median on the 4
  items run before a print-encoding crash (16-27 s in the memory run, peak 4.3 GB); its other arms were not run, as
  every one is slower. Phi-4-multimodal: only a CUDA ONNX build exists, not runnable on CPU. **No accuracy screen.**
  The nearest miss is Granite 5.0-4B Q4_K_M@768 on answer format only.

**Wave 2 screens on existing images (user's go-ahead 2026-12-06/07, Opus 5.5).** Rules committed before each run; a
pass would only have earned a fresh confirm round.
- **`VQA-4a` fails; `VQA-4` is closed** (`wave2_vqa4a_screen.py`, rules `49eea05`, result `d8a4237`). Granite 5.0-4B
  Q4_K_M@768 with "Begin with Yes or No if the question is a yes/no question." appended: 0 format failures (was 2),
  but median 9.15 s (bar 8.0, was 7.8) and it then answered 10 of 20 What-questions with a bare "Yes" or "No". Step b
  (240 r29 questions) not run.
- **`K3` (LFM3 for `measure_framing`) fails both parts** (`wave2_k3_lfm3_screen.py`, rules `66d1a78`, result `7698d7a`).
  Subject: IoU>=0.5 74.1% vs Moondream2's 84.3% on 185 subject photos (K1 confirm + box2), -10.3 (CI -16.2 to -4.9,
  bar > -5), 26 broken / 7 fixed; 2.5 s vs 9.4 s. Busy: 42.3% agreement on the 52 confirm photos (bar 69.2%), "no" on
  all 77. Moondream2 stays.
- **`VQA-5` (DINOv2-base defect probe) fails on existing results** (`wave2_vqa5_screen.py`, `ce83501`): round 10 had
  already trained the shipped recipe on base (`dinov2-base-clspmean__r7__std`). Unseen-94 AUC 0.737 vs large 0.810
  (bar >= 0.790); round 10 specificity 69.7% vs 84.1%. Nothing re-run. DINOv2-large stays.
- **`OCR-3` (Restormer defocus deblur on text bands) fails the screen** (`wave2_ocr3_screen.py`, rules `f4547db`,
  run order `8b3e290`, result `e172d13`). On the 342 deciding pages (pool_tune, ladder_g3, ladder_motion15), on top of
  the shipped first + sharpened reading: +0.8 (21.9 -> 22.7%, CI 0.3 to 1.4; bar +5.0); pool_tune heavy +0.0.
  ~41 s per page (median +14.5 s added, p90 +56 s). p11_blur and the controls not run. Heavy blur stays open.

**Needed the user's confirmation (answered above):**
- **Decision 3 vs the standing model-origin rule.** The standing rule (2026-10-08, amended 2026-10-21/23) allows
  PP-OCRv6 engine tuning once it is judged unreplaceable, but still bars Grounding DINO threshold sweeps and
  detector-specific heuristics. `OCR-1b` (PP-OCRv6 medium) fits the PP-OCR amendment; `CNT-2`'s
  "max Grounding DINO score `< 0.55`" trigger is a Grounding-DINO-specific heuristic. If Decision 3 is the user's
  own 2026-12-02 call it supersedes that; if it was drafted for them, confirm it, or drop the GD-score half of
  `CNT-2`'s trigger and keep the `SAM 3 == 0` half.
- **Model per step.** Per the standing rule, label each step when it starts: offline audits, gate design and result
  reading in Opus 5.5 (this kind of session); mechanical Wave 0A-i fixes with unit tests in Sonnet 5.5 (new session
  + handoff file); benchmark runs stay in whichever session starts them.
- **Pacing.** One wave (Wave 1: one tool) per sprint, with a stop for the user's go-ahead between sprints.

**Scope note.** Wave 1 holds ~13 screens. Recommended order by expected value per CPU-hour: `CNT-0`/`CAP-0`
(offline, minutes) → `CNT-2` (cached replay) → `VQA-3` → `OCR-1a` → `CAP-1` → the rest. Drop any screen whose
offline audit bucket is under the plan's own `>= 8` item bar rather than running it anyway.

---

## 1. Executive Synthesis: The 4 Lagging Tools Today

Across FusionVisionMCP's 13 MCP endpoints (12 vision tools + `server_status`), 8 vision tools sit at `⭐ beats` or `✅ par` against frontier vision (`detect_objects`, `dense_region_caption`, `classify_image`, `spatial_relations`, `score_aesthetics`, `measure_framing`, `process`, plus `batch_analyze_images` as fan-out).

The remaining gaps sit in **4 tools**, spanning all **4 `🔻` rows** on [frontier_capability_gaps.md](../frontier_capability_gaps.md) plus `caption`:

| Lagging Tool | Shipped Stack (`v0.8.2` + Nov/Dec Merges) | Current Measured Standing | Frontier Reference | Remaining Gap & Primary Bottlenecks | Prior Plan Status (`2026-12-01`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. `ocr`** *(holds **2** `🔻` rows)* | `PP-OCRv6` EN (`0.4` det / `0.75` rec) + `reading_blocks` + `UnsharpMask` pass + `LFM2.5-VL-3B-ONNX` (`lfm_read`, `OT0` word-run dedup) | **TextVQA photos:** `78.6%` (`r22` confirm)<br>**Real blur:** `62.2%` (`89` images)<br>*(Clean docs `97.3%` ✅; rotation `-5.7` ✅)* | **Sonnet 5.5:** `85.7%` (**M**, same `154` `r22` items)<br>**Blur:** Sonnet `84.4%`, Opus `96.2%` (**M**) | **🔻 `−7.1 pts` photos** (`256`-token `~512 px` limit on small brands/keys; `_sharpened_extra` still uses pre-OT0 substring dedup & skips layout/rotation; `PP-OCR == ""` skips `lfm_read`; `5.2%` LFM self-repeats)<br>**🔻 `−22 to −34 pts` blur** (heavy blur gets `+0` from classical filters) | `OT0` shipped; `OT1` TextVQA & `OT2` empty-gate stopped; **`OB3` (`Restormer` ONNX) still unrun** |
| **2. `count_objects`** | `Grounding DINO` (`0.425`) / `Florence-2` + `LFM2.5` `lfm_check` + **`C1` `LFM3-VL-2B-ONNX` boxes** (`512/1536`) + `count_agreement` + **`C3` `crop_check`** (photos `1–2` disagreed) | **Photos:** `55.4%` C1 (`~62.8%` C3 replay on `r33`; `r38` absent `0`-rate `63.0%`)<br>**Flat:** `78.0%` (`r35`), absent `88.0%` | **Sonnet 5.5:** Photos `72.3%` (**M**, `1–3`: `83.3%`, absent `70.1%`); Flat `95.7%` (**M**, `6+`: `88.9%`, charts `94.1%`) | **🔻 `−17.7 pts` flat:** **flat `6+` (`40.0%` vs `88.9%`, `−48.9`)** & **vector charts (`51.5%` vs `94.1%`, `−42.6`)**<br>**🔻 `−9.5` est. photos:** absent (`−14.9`), `6+` crowds (`47.6%`), `sample.jpg` flower zeroed by `C3`, `neg_spotted_ball = 19` *(photo `1–3` present is level at `81.2%` ✅)* | `C-M` & `C3` shipped; `C-Part` & `C-Crowd` stopped; **flat crowds & vector charts had 0 candidates in Plan 3** |
| **3. `query_image`** *(+ `structured_analysis`)* | `LFM2.5-VL-3B-ONNX` (`256` tokens) + OCR `NE` context (`sharpened=False, lfm_read=False`) + Wh `presence_check` + opt-in **`verify_presence`** (`Q2-F`) | **Overall:** `84.6%` (`grader v2`, `240` `r29`; `79.3%` on `r32` `n=916`)<br>`verify_presence`: false yes `17.6% → 6.9%` (`r39`)<br>Defect probe: `44.8% / 84.1%` (`r10`) | **Sonnet 5.5:** `91.3%` (**M**, `grader v2`, same `240` `r29` items) | **🔻 `−6.7 pts` overall:** `count` (`−20`), `object` (`−16`), false premise (`−15` default), `text` (`−11`, `55.6%` on empty-OCR photos); **bugs:** `check_consistency` drops OCR context on `_VQA_TEXT_LOOKUP` controls & lacks `C1`/`C3`/silhouette in `count_image`; `verify_presence` re-runs redundant `~7.3 s` `SAM 3` pass | `Q2-F` shipped opt-in `2026-12-01`; `Q1`, `Q3`, `Q4a`, `Q4b` failed/closed — **Plan 3 had 0 open steps left** |
| **4. `caption`** | Default: `LFM2.5-VL-3B-ONNX` (`256` tokens) + CLIP `Image type:` + `400`-word `Visible text:`<br>`deep`: `LFM2.5-VL-3B` bf16 (`4` tiles, `7.0 GB` peak)<br>`verify_text`: `Florence-2` `<OCR_WITH_REGION>` | **Default:** `73.2%` (`280` held-out; `~70.9%` est. `p11`), CHAIR-i `12.4%`, `~14.1 s`<br>**`deep`:** `75.0%`, CHAIR-i `16.5%`, `~34.7 s` | **Label ceiling:** `~77.1%` (**L**) | **`≈ −4 to −6 pts`:** AI images (`48%`), game UI (`54%`), charts (`62%`), docs (`66%`); `12.4–16.5%` CHAIR inventions; `Image type:` wrong `~31%` & omitted on `deep`; `verify_text` loads `2.9 GB` `Florence-2`; `deep` unseeded & holds separate `7.0 GB` model; `batch_analyze_images` calls `Florence-2` | [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md) live; **0 steps shipped in `src/`**, `A1/A1b/A2/A5` screen figures unrecorded in plan |

### Closed Paths Strictly Excluded ("Do Not Repeat" Guardrail)
Every falsified experiment in [docs/history.md](../../docs/history.md), [`archive/`](), and [Wave1_Peer_Review_Package.md](Wave1_Peer_Review_Package.md) remains closed:
- **`ocr`:** No point-OCR crop re-readers (`TrOCR`, `PARSeq`, `EasyOCR` rec, `WinOCR` crops — `+0` items on TextVQA), no global `< 0.75` floor drops (`B_floor = 0`), no `ocr(region=...)` (`58.2%` vs `65.1%`), no *unguarded* `PP-OCR` medium models on empty pages, no classical deconvolution (`CLAHE`/RL/Wiener — `+0` on heavy blur), no pixel Laplacian `degraded` flag (`36%` false sharp rate), no wholesale `LFM3` swap on sharp TextVQA (`OT1`, `-2.1 pts`), and no unvetted `LFM3("text")` box gate (`OT2`).
- **`count_objects`:** No whole-image VLM veto (`V2`), no `CountGD`/`SAM 3`/`OWLv2` primary counters, no tiling/exemplars/interior CIELAB, no post-hoc `C-Part v2`, and no 2-of-3 `crowd_range` banner gate (`C-Crowd`, `80.6%` tie).
- **`query_image`:** No wholesale `LFM3` swap, no `cap128` thinking on `count`/`position` (`ROUND34` truncation), no raw ungated `LFM3.box_reply` routing (`Q1`, `0%` on `truth=0`), no empty-OCR text-prefix-only tweaks (`Q3 v1/v2`), no context-stripping `< 15%` crops (`Q4a`), no *unconditional* 4-tile splitting across all text/object questions (`ocr_text_t4` `+0.4 pts @ 12.5 s`, `O_deep` `-1.2 pts @ 19.6 s`), no `VQA_TEXT_QUESTION` bare-noun expansion (`Gate V9` arm `R`, `+5 / -5`), no `lfm_read=True` inside `query_image` (`-1.1 pts`), and no `Gemma 4 E4B` / `Ministral-3-3B` / `MolmoE-1B`.
- **`caption`:** No unverified `Florence-2` `Also visible:` labels (`2B`), no fuzzy OCR prose rewriting (`Gate B`), no VLM-guessed image type, no `Theme:` prompt on everyday photos (`CHAIR-s +2.4`), and no `Florence-2-large-ft` / `SmolVLM2` / `PaliGemma` / `Gemma 3/4` caption swaps.

---

## 2. Architecture & Phased Execution Overview

```mermaid
flowchart TD
    subgraph W0A["Wave 0A: Approved Codebase Bug, Latency & Contract Fixes (Zero Model Gate)"]
        B1["Fix check_consistency control_question dropping _VQA_TEXT_LOOKUP OCR context & verify_presence conflict"]
        B2["Skip redundant ~7.3s SAM 3 @ 0.30 call in verify_presence & 4 wasted limb passes in inspection.py"]
        B3["Fix _lfm_extra self-repeats, crowd_range 85.9%->~80% string, geometry.py NaN solidity, & aesthetic.py bugs"]
        B4["Upgrade batch_analyze_images('caption'/'count'/'detect'), seed lfm.py deep, quarantine domain_router.py, & sync docs"]
    end

    subgraph W0B["Wave 0B: Shared Equivalence-Gated Speedups & Offline Audits"]
        S1["Port ORT IOBinding + pre-allocated KV cache to lfm_onnx.py (-15 to -30% CPU decode time)"]
        S2["Add single-encode vision feature cache to Sam3Detector (sam3.py)"]
        A0["Offline cache audits: flat_round35 6+/charts (CNT-0), r33/r38 absent (CNT-2), Caption A1-A5 log (CAP-0)"]
    end

    W0A --> W1
    W0B --> W1

    subgraph W1["Wave 1: Zero-New-Dependency VisionBench Screens"]
        OCR["ocr: OCR-1a (_sharpened_extra OT0 + LFM2.5 text-cluster ROI/2-tile), OCR-1b (non-empty-gated PP-OCRv6 medium fallback), OCR-2 (SAM 3 + LFM2.5 ∩ LFM3 empty rescue)"]
        CNT["count_objects: CNT-1 (flat 0-rescue + LFM3@1024 / point-boxes on charts & 6+) & CNT-2 (SAM 3==0 crop_check + rosette guard)"]
        VQA["query_image: VQA-1 (2D spatial OCR neighborhood + sharpened=True + 256 tok), VQA-2 (selective <10% 4-tile on empty-OCR photos), VQA-3 (boxable C1+C3 count adjudication)"]
        CAP["caption: CAP-1 (PP-OCR verify_text saving 2.9 GB), CAP-2 (text-aware prompt + Image type on deep), CAP-3 (SAM 3 verify_objects), CAP-4 (A5 LFM3 deep saving 7.0 GB)"]
    end

    W1 --> W2["Wave 2: Conditional Non-Chinese Models (OB3 Restormer MIT ONNX Blur; Phi-4-MM INT4 ONNX / Granite-Vision-3.2-2B Stage 0; DINOv2-base Probe; Gate K3 LFM3 Moondream Retirement)"]
    W1 --> W3["Wave 3: Shared Fresh Confirm Rounds (Rounds 40-44) + Same-Set Sonnet 5.5 M Baselines + User Blind Checks"]
    W2 --> W3
    W3 --> W4["Wave 4: Surgical src/ Merges, Replay Parity Suites & Cross-Tool Model Retirement"]
```

---

## 3. Wave 0A & 0B: Approved Codebase Fixes & Shared Runtime Multipliers

### 3.1 Approved Codebase Bug & Contract Fixes (`Wave 0A` — Unit-Tested, Zero New Model Gate)

1. **Fix `query_image(check_consistency=true)` dropping OCR context on `control_question` & conflicting with `verify_presence` ([`src/fusion_vision_mcp/tools/vqa.py`](../../src/fusion_vision_mcp/tools/vqa.py#L180-L264), [`src/fusion_vision_mcp/analysis.py`](../../src/fusion_vision_mcp/analysis.py#L1482-L1509)):**
   - `vqa.py:180` constructs `control_question = f"Looking carefully at this image, answer precisely: {question}"` and passes shared `readings` to `vqa_answers(..., control_question, ocr_readings=readings)`. Inside `vqa_answers` (`analysis.py:1496`), `_TEXT_QUESTION_RE.search(control_question)` fails on every `_VQA_TEXT_LOOKUP`-routed question (`brand`, `price`, `date`, `year`, `score`, `version`, `code`, `menu`, `button`, `header`, `warning`, etc.) because `_VQA_TEXT_LOOKUP` (`constants.py:344`) is anchored with `^\s*(?:what|which|who|where)\b`! Route `control_question` using the original `question`'s OCR routing decision when `ocr_readings` is supplied.
   - When `verify_presence=True` and `check_consistency=True` are both enabled and `verify_presence` flips `"Yes"` to `VERIFY_PRESENCE_NO`, compute `_vqa_consistency` and `answer_reliability` coherently (preserving `raw_model_consistent` in `presence` while ensuring `confidence` is not reported `"normal"` against a `"Yes"` `control_answer` when `answer` became `"No..."`).
2. **Eliminate redundant detector passes in `verify_presence` & `structured_analysis` ([`src/fusion_vision_mcp/analysis.py`](../../src/fusion_vision_mcp/analysis.py#L1651-L1692), [`src/fusion_vision_mcp/inspection.py`](../../src/fusion_vision_mcp/inspection.py#L258-L271)):**
   - In `verify_presence`, `finish_count` runs **only** when `detect_objects` already returned `0` boxes (`detect_found is False`). **When that detector was `sam3`** (not the Grounding DINO / Florence-2 fallbacks), skip `crowd_range`'s redundant `SAM 3 @ 0.30` call, saving `~7.3 s` CPU on the calls where `possibly_more.upper >= 3`; `crowd_range` never changes `count`, so `518/518` `tests/q2f_replay.json` parity holds by construction (§0.5 item 2).
   - In `inspection._check_anatomy`, query `"person"` and `"hand"` first and return `[], []` immediately when `person_boxes` is empty—saving `4` wasted Grounding DINO passes (`arm, leg, head, finger`, `~11 s` CPU) on person-free images while still caching `"hand"` for `_check_defect_probe`.
3. **(Demoted, §0.5 item 3: by-design `unmeasured`, cosmetic only.)** **Fix `geometry._radial_lobes` `NaN` `solidity` early-exit ([`src/fusion_vision_mcp/geometry.py`](../../src/fusion_vision_mcp/geometry.py#L518-L537)):**
   - Compute convex-hull `solidity` (`mask_area / hull_area`) independently of `_MAX_ROSETTE_ELONGATION (1.6)` so elongated masks (`> 1.6`, rods, ribbons, tall items) return real finite `solidity` instead of `NaN`.
4. **Fix `_lfm_extra` intra-reply duplicate lines & stale `crowd_range` `"85.9%"` string ([`src/fusion_vision_mcp/analysis.py`](../../src/fusion_vision_mcp/analysis.py#L1300-L1321), [`src/fusion_vision_mcp/analysis.py`](../../src/fusion_vision_mcp/analysis.py#L614-L638)):**
   - Extend `have` / track accepted normalized word-runs in `_lfm_extra` so exact intra-reply duplicate lines (`5.2%` of added lines, `constants.py:231`) are dropped (`0.0%` recall impact by construction).
   - Update `crowd_range`'s returned `reliability` string from `"85.9% of the time"` to the gated `~80%` (`80.4%` Gate K, `80.6%` fresh round 36), matching `tools/detection.py:276` and `manifest.json:73`.
5. **Seed `caption(deep=true)` & apply loop-stopper ([`src/fusion_vision_mcp/lfm.py`](../../src/fusion_vision_mcp/lfm.py#L23-L65), [`src/fusion_vision_mcp/lfm_onnx.py`](../../src/fusion_vision_mcp/lfm_onnx.py#L141)):**
   - Seed `LfmCaptioner` with `CAPTION_SEED = 0` for deterministic `deep=true` calls and apply `repetition.cut_loop` on both LFM captioners.
6. **Upgrade `batch_analyze_images` to match shipped default pipelines ([`src/fusion_vision_mcp/analysis.py`](../../src/fusion_vision_mcp/analysis.py#L1546-L1579)):**
   - `operation == "caption"`: Route through the default `caption` pipeline (`app.captioner` `LFM2.5-VL-3B-ONNX` + `Image type:` + `Visible text:`, with `Florence-2` fallback) instead of legacy `Florence-2` alone.
   - `operation == "count"`: Route through `execute_detection(..., backend_preference="auto", threshold=COUNT_BOX_THRESHOLD, adaptive_threshold=True, candidates_floor=COUNT_RANGE_FLOOR, drop_group_box=True)` + `finish_count(..., lfm_check=True, agreement=True, box_count=True)` (omitting `SAM2` silhouette & `consensus` for batch throughput as documented).
   - `operation == "detect"`: Attach `add_box_trust` so batch detections carry `trust` and `top_box_reliability`.
   - Sync `count_image` docstring (`analysis.py:1024`, `tools/vqa.py:172-174`) until `VQA-3` gates `box_count=True`.
7. **Fix `aesthetic.py` string/applicability bugs & remove dead `domain_router.py`:**
   - In [`src/fusion_vision_mcp/aesthetic.py`](../../src/fusion_vision_mcp/aesthetic.py#L240-L247), fix `p[2:]` slicing only 2 chars off `"an "` prompts (which emitted `" oil painting"` / `" anime drawing"` with a leading space), and in [`src/fusion_vision_mcp/analysis.py`](../../src/fusion_vision_mcp/analysis.py#L452-L456) accept `"digital photograph"` alongside `"photograph"` so `photographic_aesthetic_applicable` is not falsely `False` on photos.
   - Remove or quarantine unused [`src/fusion_vision_mcp/domain_router.py`](../../src/fusion_vision_mcp/domain_router.py) (dead `SigLIP2` cache outside `MemoryManager` and `MODEL_MEMORY_GB`, superseded by `routing.py`).
8. **Archive & documentation sync:**
   - `git mv` superseded [Counting_Improvement_Plan_2.md](Counting_Improvement_Plan_2.md), [Query_Image_Improvement_Plan_2.md](Query_Image_Improvement_Plan_2.md), and closed [Query_Image_Improvement_Plan_3.md](Query_Image_Improvement_Plan_3.md) into `Future_Ideas/archive/`, log `A1/A1b/A2/A5` screen figures in [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md), and update stale v0.6 sections in [README_DETAILED.md](../../README_DETAILED.md), [cli.py](../../src/fusion_vision_mcp/cli.py), and [`__init__.py`](../../src/fusion_vision_mcp/__init__.py#L1).

### 3.2 Shared Runtime Multipliers (`Wave 0B` — Equivalence-Gated)

| Step | Target Module | Change | Expected Impact & Equivalence Gate |
| :--- | :--- | :--- | :--- |
| **`S1`** | [`src/fusion_vision_mcp/lfm_onnx.py`](../../src/fusion_vision_mcp/lfm_onnx.py#L96-L142) | **Port ORT `IOBinding` + pre-allocated `OrtValue` KV cache** (matching `CachedDecoder` in [`lfm3_onnx.py`](../../src/fusion_vision_mcp/lfm3_onnx.py#L159-L207)) and `session.set_denormal_as_zero = "1"`. Eliminates per-token numpy KV allocation/copy overhead in `LfmOnnxCaptioner.generate`. | **Cuts CPU decode time by `~15–30%` across all 4 lagging tools** (`caption`, `query_image`, `ocr(lfm_read)`, `count_objects` `lfm_check`). **Gate:** `20/20` seeded captions token-identical + `20/20` seeded VQA replies verified on VisionBench `stratified_probe_items(20)`. |
| **`S2`** | [`src/fusion_vision_mcp/sam3.py`](../../src/fusion_vision_mcp/sam3.py#L45-L55) | **Cache image vision features / `_raw` outputs across multiple text prompts on the same `PIL.Image`** (1-item LRU keyed by image dimensions + pixel digest). `Sam3Model`'s 1008px ViT encode dominates its `~7.3 s` CPU cost. | Cuts `N`-noun verification on one image from `N × 7.3 s` to `~7.3 s + N × ~0.4 s`, enabling `caption(verify_objects=true)` and `CNT-1`/`CNT-2` checks. **Gate:** `20/20` byte-identical boxes and scores vs `Sam3Detector.detect_objects`. |

---

## 4. Detailed Improvement Plans for the 4 Lagging Tools

### Tool 1: `ocr` — Closing TextVQA Photos (`🔻 −7.1`) & Real Blur (`🔻 −22 to −34`)

**Root-cause diagnosis:**
1. **`_sharpened_extra` ([`analysis.py`](../../src/fusion_vision_mcp/analysis.py#L1282-L1294)) still uses pre-`OT0` logic:** Whole-page space-stripped `_alnum(text)` substring matching (`"art"` collides with `"department"`, `"91"` with `"1991"`), `OCR_SHARPEN_MIN_CHARS = 3` (dropping 2-digit tokens), and raw `readtext(sharp)` without `layout.reading_blocks` or `_read_upright`.
2. **`LFM2.5` (`82.2%` vs `LFM3` `80.1%` on `r22_tune`) is starved of pixels (`256` tokens ≈ `512 px`):** The `15` items Sonnet 5.5 (`85.7%`) read that `ocr` (`78.6%`) missed on `r22` confirm are small brand names, calculator keys, and storefront signs crushed by `do_image_splitting=False` (`lfm_onnx.py:82`). And under Decision 3 (`2026-12-02`), if non-Chinese `LFM2.5` zoom leaves a gap, **`PP-OCRv6` medium (`+8` net items on `r22_tune` in `Track 4`) gated strictly onto pages already non-empty under `PP-OCRv6_small`** is now an approved Tier-2 fallback!
3. **`PP-OCR == ""` skips `lfm_read` completely**, while `OT2` failed (`1/165` text-free regression) only because `LFM3("text")` boxed textures and `LFM2.5` ran uncorroborated.
4. **Heavy real blur (`62.2%` vs `84.4–96.2%`)** got `+0` from all 12 classical filters; Wave 2's **`OB3` (`swz30/Restormer` MIT ONNX)** remains unrun.

| Step | Wave | What Changes / Runs | Why It Avoids Past Failures | Pre-Registered VisionBench Gate |
| :--- | :---: | :--- | :--- | :--- |
| **`OCR-1a`** *(Non-Chinese photo high-res & `_sharpened_extra` parity)* | **1** | **Screen on `r22_tune` (`146`) + `b4` sets:**<br>1. **`_sharpened_extra` OT0 + upright/layout parity:** Apply contiguous word-run dedup (`_word_run_in`), 2-digit acceptance, and upright orientation to `_sharpened_extra`.<br>2. **High-res `LFM2.5` `_lfm_extra` (`text_cluster_zoom` vs `2-tile`):** Keep full-page `PP-OCRv6 + USM` untouched (never cropping before `PP-OCR`), and when `PP-OCR` spans cover `< 35%` of a `> 768 px` photo, pass the `25%`-padded union bounding box of `PP-OCR` spans (or `max_tiles=2` in `lfm_onnx.py`) to `LFM2.5`. | For sub-item 2, full-page `PP-OCRv6 >= 0.75` still gates non-emptiness, so text-free controls stay unchanged by construction while small labels/keys get `2–4×` resolution. **Sub-item 1 has no such guarantee** (`_sharpened_extra` runs on empty pages too): screen it as a separate arm against the same control bar (§0.5 item 5). | `r22_tune` (`146`) `>= +3` net items, `ge3` & `written` non-negative; clean `b4` `lines` (`49`), `rendered` (`60`), `rendered_jpeg` (`12`), `p11_text` (`160`), `rotate_90` (`25`) within `-0.5 pt`; `0` newly non-empty text-free images; median `<= 8.0 s` (with `S1`). |
| **`OCR-1b`** *(Approved existing-engine fallback if `OCR-1a` `< +4` items)* | **1** | **Non-empty-gated `PP-OCRv6` medium rescue:** Under Owner Decision 3 (`2026-12-02`), run `PP-OCRv6` medium recognizer/detector **only** on photo pages where `PP-OCRv6_small` already confirmed text (`text.strip() != ""`), keeping only ASCII/Latin spans `>= 0.85` corroborated by `LFM2.5` or `>= 3` chars. | Reclaims `Track 4`'s `+8` net TextVQA items while structurally preventing blank text-free strays (since empty pages never invoke medium). | Same `r22_tune` + control bars as `OCR-1a`, with **`0` newly non-empty text-free images** and `dup_exact_norm_line_pct <= 10%`. |
| **`OCR-2`** *(Empty-`PP-OCR` rescue)* | **1** | **Two-VLM verbatim intersection (`LFM2.5 ∩ LFM3`) on `PP-OCR == ""` photos:** Trigger **only** when `SAM 3("text")` `@ 0.125` boxes a region, run both `LFM2.5` and `LFM3@512` (`think=off`), and emit **only lines (`>= 3` alnum chars) whose normalized words appear verbatim in BOTH independent models' replies**. | Directly fixes `OT2`'s `s068dd84ed5` (`"allonul"`) failure: two distinct non-Chinese VLM families do not independently hallucinate the exact same multi-char token on a blank texture, while both read `"STOP"` or `"EXIT"`. | **Controls first:** `0` newly non-empty across all `165` sharp + `G2` + `G3` text-free controls (`s068dd84ed5` verified empty!), else stop immediately. Advance if `>= +2` items on `r22_tune + pool_tune`. |
| **`OCR-3`** *(Heavy real blur — `OB3`)* | **2** | **Execute pre-registered `OB3`: `swz30/Restormer` (MBZUAI UAE + Google Research, MIT, `26.1M` params) ONNX INT8/FP16 on text-band crops:** Run `Restormer` ONNX strictly on low-sharpness `PP-OCR` / `SAM 3("text")` band crops, feeding restored crops to `PP-OCRv6` + `lfm_read` (also re-testing `OB1`'s `lfm3_1024_off`, which gained `+4.0 pts` on `pool_tune`, against the clean `49`-item `b4` `lines` set). | Non-Chinese MIT learned restoration model; crop-only ONNX execution keeps CPU RAM `< 1.0 GB` and latency `<= 1.5 s` where 12 classical arms scored `+0` on heavy blur. | Stage 0 CPU smoke (`<= 1.5 s`, `< 1.0 GB` RAM) → `pool_tune` (`32`) + heavy-blur synthetic ladder (`>= +5.0 pts` on heavy blur) + **`0` newly non-empty** across all sharp & blurred text-free controls. |
| **`OCR-Gate`** | **3** | **Fresh TextVQA (`Round 40`, `~200` unseen val items) & Fresh Real-Blur (`Round 41`, `n >= 90` legibility-graded) Confirm + Blind Sonnet 5.5 `M` Runs:** (`r22` confirm & `pool_confirm` are now seen!) | Uncontaminated single-shot confirm + exact same-set frontier **M** delta. | Paired 95% CI `> 0` on primary metric, `0` newly non-empty text-free controls, all sharp/rotated controls held. |

---

### Tool 2: `count_objects` — Closing Flat Crowds/Charts (`🔻 −17.7`) & Photo Absent Look-Alikes (`🔻 −14.9`)

**Root-cause diagnosis from `C-M` (`2026-11-28`) and `analysis.py`:**
1. **Photo `1–3` present objects are already at par (`81.2%` vs `83.3%`)**—leave untouched.
2. **Why flat `6+` (`40.0%` vs `88.9%`, `−48.9`) and vector charts (`51.5%` vs `94.1%`, `−42.6`) lag severely:**
   - In [`analysis.py`](../../src/fusion_vision_mcp/analysis.py#L865) and [`analysis.py`](../../src/fusion_vision_mcp/analysis.py#L1014), `lfm3_box_count` **never runs when `shipped == 0`**, and `lfm_flat_check` has **no zero-rescue**! When `Florence-2` misses small chart bars/points/grid cells (`0` boxes, as on `dense_grid30`) or `256`-token `LFM2.5` falsely answers `"no"` on tiny markers, `LFM3` (`81.5` GUI / `83.9` chart score) is never called!
   - When `LFM3` *does* run on dense charts, `512` image tokens (`~724 px`) and `nested_indices(scores=None)` ([`lfm3_boxes.py`](../../src/fusion_vision_mcp/lfm3_boxes.py#L90-L93)) merge or drop stacked/concentric/adjacent chart elements.
3. **Why `~37–45%` of absent photo objects survive `C3` ([`analysis.py`](../../src/fusion_vision_mcp/analysis.py#L925)):**
   - `crop_check` only fires when `count in (1, 2) and agree is False`. Whenever `LFM2.5` and `LFM3` fall for the *same* look-alike (`agree is True`) or `LFM3` boxes `3+` look-alikes (`4` tumblers as `"wine glass"`), `crop_check` is skipped—even when `SAM 3` (`detect_objects`) sees **`0` boxes**!
   - Conversely, on `tests/sample.jpg` (`"petal"`), `crop_check` runs *before* `_add_silhouette` (`tools/detection.py:470`), zeroing the `1` collapsed flower box (`"color wheel"`) and wiping out `silhouette`, `separable: "no"`, and `estimates.outline: 8`.

| Step | Wave | What Changes / Runs | Why It Targets the Exact Gap | Pre-Registered VisionBench Gate |
| :--- | :---: | :--- | :--- | :--- |
| **`CNT-0`** *(0 model calls)* | **0B** | **Offline miss decomposition on cached `flat_round35` (`300`) & `count_round33`/`r38`:** Count exact items in:<br>1. Flat `vector charts` (`51.5%`) & `6+` (`40.0%`): (a) `Florence-2 == 0`, (b) `lfm_flat_check` false `"no"`, (c) `LFM3@512` raw undercount, vs (d) `envelope`/`nested` dropping valid bars/rings.<br>2. Photo `truth = 0` survivors: `count in (1, 2)` with `agree == True` vs `count >= 3`, plus Grounding DINO score distributions on surviving false positives. | Pinpoints exact item ceilings from existing JSONL caches in minutes before any CPU run. | Diagnostic gate: advance each sub-lever in `CNT-1` / `CNT-2` only if its failure bucket holds `>= 8` missed items. |
| **`CNT-1`** *(Flat charts & `6+`)* | **1** | **Targeted flat-path upgrades (screened on seen `r13, r26b, r28, f35` + all `18` C0 fixtures):**<br>1. **Guarded flat `0`-rescue:** When `detector == "florence2"` and `shipped == 0`, allow `C1` (`LFM3` boxes) to run **iff** `SAM 3 @ 0.125` finds `>= 1` box **AND** `LFM3` boxes `>= 1` region.<br>2. **High-res `1024` tokens on dense flat scenes:** Use `max_image_tokens = 1024` in `LFM3` on flat images when `Florence-2 >= 3` or `SAM 3 >= 3` (`0 ms` impact on `0–2` items).<br>3. **Point-grounded (`point_2d`) vs `bbox_2d` on `6+` flat items:** Test `LFM3` `point_2d` JSON coordinates converted to `8×8` marker boxes (preventing `nested_indices` from dropping stacked bars/concentric rings while preserving `count == len(bboxes)`). | Attacks the `−48.9 pt` flat crowd and `−42.6 pt` vector-chart gaps where Plan 3 had zero candidates. | **Controls first:** `8/8` fixture-name and `>= 7/8` literal-name C0 negatives (`neg_spotted_ball` first!). Screen pass: flat `6+` and `vector charts` each `>= +10 pts` on seen flat sets, `absent` `0`-rate `>= 88.0%`, median flat latency `<= 7.5 s`. |
| **`CNT-2`** *(Photo absent + rosette order fix)* | **1** | **1. Reorder `_add_silhouette` before `crop_check` & guard collapsed rosettes:** Run `_add_silhouette` when `count == 1` prior to `crop_check`, and skip `crop_check` when `_separability` is `"no"` (`by_radial > 1`), plus enforce a `>= 24 px` min-box guard before cropping.<br>**2. `SAM 3 == 0` / GD-score look-alike trigger:** On photos (`grounding_dino`), also run `crop_check` (capped at top `3` boxes, updating `count_basis: "crop_check"` when boxes drop) when `count in (1, 2)` with `agree is True` **and** (`SAM 3 @ 0.125 == 0` or max Grounding DINO box score `< 0.55`, per Decision 3), or `count in (3, 4)` with `agree is False` and `SAM 3 == 0` (reusing `S2` cached `SAM 3` features). | Restores `tests/sample.jpg` `"petal"` (`count: 1, separable: "no", estimates.outline: 8`) AND catches shared `LFM2.5`/`LFM3` look-alike hallucinations and `3–4` tumbler/mule cases. | Screen on cached `r33 + r38` (seen): `truth=0` zero-rate up `>= +5 pts`, `present -> 0 <= 1` item, `sample.jpg` `"petal"` restored to `1`, all `18` C0 controls held. |
| **`CNT-Gate`** | **3** | **Fresh Flat Chart/Crowd Round (`Round 42`, `n >= 200`) & Fresh Photo Look-Alike Slice (`Round 43`, `n >= 150`) + Blind Sonnet 5.5 `M` Check:** Score frozen `CNT-1` / `CNT-2` winners **once** after user blind spot-check (`>= 80%`). Refresh `COUNT_RELIABILITY_LFM3` & `COUNT_AGREEMENT_FUSED` if `count` moves. | Uncontaminated single-shot confirm (`r33, f35, r36–r38` are all seen). | Paired 95% CI `> 0` on target slices, `present -> 0 <= 2.0%` and `<= 15%` of `truth0 -> 0`, C0 controls held. |

*(Optional Wave 2 note: `MiDaS` 3D depth discontinuity or `C-Part` may be revisited **only** on a purpose-built patterned-singleton + container-tray dataset requiring strict `net > 0` on real data; `Falcon-Perception` `C5` stays parked until a Triton-free Windows ONNX/CPU runtime exists.)*

---

### Tool 3: `query_image` — Breaking the Post-Plan-3 Deadlock (`🔻 −6.7`)

**Why Plan 3 ended with 0 open steps—and the 4 unfalsified levers from our archive & code audit:**
1. **Unfalsified Archive Track 4A (`archive/Query_Image_Improvement_Plan.md` R.4 step 7) — 2D Spatial `text_regions` Neighborhood (`0 ms`!) + Selective `< 10%` 4-Tile Escalation:** Shipped `smart_ocr_excerpt` (`analysis.py:1420`) flattens OCR into a 1D string and takes `[-6, +18]` word windows, separating table column headers from cell values, chart labels from axis ticks, and UI labels from adjacent badges! Using `ocr_pages`'s `[x1, y1, x2, y2]` coordinates to append spatially adjacent spans (`0 ms` model cost!) was designed in Track 4A and never run. Likewise, while *unconditional* 4-tile splitting (`ocr_text_t4` / `O_deep`) was too slow/noisy, **selective 4-tile `LFM2.5` (`< 10%` fire rate) ONLY on high-res (`>= 1000 px`) empty-OCR photo text questions** (`n=81` in `Q0`, where `256`-token accuracy is `55.6%`!) keeps global context (unlike `Q4a`) with `0 ms` median latency change!
2. **`sharpened=True` `PP-OCRv6` + Unbundled `GUARDED_TEXT_SUFFIX` (`max_new_tokens = 256`):** `sharpened=True` (`lfm_read=False`) was never tested alone with the shipped `NE` prompt, and `ROUND34`'s non-thinking `GUARDED_TEXT_SUFFIX` gained `+4.5 pts` on `no_text` and `+6.6 pts` on routed `object` before being dragged down by `cap128` thinking on `count`/`position` and `128`-token answer cutoffs!
3. **Full `count_objects` (`0`-gated `C1 + C3`), NOT raw `LFM3.box_reply`, on physically boxable `"how many"` questions:** `Q1` failed (`-7.1 pts`, `truth=0` `66.7% -> 0.0%`) because it bypassed `count_objects`'s `0`-gate and `C3` crop check and routed non-boxable text/abstract nouns (`"how many chapters"`).

| Step | Wave | Target Slice | What Changes / Runs | Pre-Registered VisionBench Gate |
| :--- | :---: | :--- | :--- | :--- |
| **`VQA-1`** *(Text `-11` & `no_text` `-15`)* | **1** | `1,712` routed Qs (`all3789`) | **Three clean, orthogonal text-route screens on `all3789` (`r34` held untouched):**<br>1. **2D spatial `text_regions` excerpt (`0 ms`):** On pages `> 160` words with `question_anchors`, include `PP-OCR` regions spatially adjacent (`2D` box proximity / shared row or column band) to anchor boxes alongside 1D windows.<br>2. **`sharpened=True` (`lfm_read=False`)** in `text_question_readings` with the exact frozen `NE` prompt.<br>3. **`VQA_MAX_NEW_TOKENS = 256` + unbundled `GUARDED_TEXT_SUFFIX`** (no `LFM3` `cap128` thinking!). | Pooled `all3789` routed `text + no_text` paired 95% CI `> 0` (`grader v2`), `no_text >= -0.5 pt`, `no_object >= 0.0 pt`, routed median `<= 7.0 s` (with `S1`). |
| **`VQA-2`** *(Selective high-res on empty-OCR photos)* | **1** | `photo\|ocr_empty` (`55.6%`) & high-res detail | **Selective `LFM2.5-VL-3B-ONNX` multi-tile (`do_image_splitting=True, max_tiles=4`, `< 10%` fire rate):** Trigger **only** on `>= 1000 px` photos routed by `VQA_TEXT_QUESTION` where `clean_ocr_page == ""` (preserving both full-scene thumbnail and 4 high-res tiles, unlike `Q4a` and `ocr_text_t4`). | Screen on `all3789`: `photo\|ocr_empty` paired CI `> 0`, `no_text >= -0.5 pt`, overall median latency unchanged (`0 ms` median delta since `< 10%` fire rate). |
| **`VQA-3`** *(Count `-20` & `count_image` sync)* | **1** | `count` (`−20`) & `check_consistency` | **1. Upgrade `analysis.count_image`:** Enable `agreement=True, box_count=True` + `_add_silhouette` on `count == 1` so `check_consistency`'s `cross_check` matches `count_objects` and computes real `separable` flags.<br>**2. Boxable physical `"how many"` adjudication:** When `question_kind == "count"` and `count_target_full(q)` passes a pre-registered physical-noun filter (excluding `word, line, digit, number, letter, row, column, bar, color, type, section, step, page, chapter`), route through **full `count_objects`** (`0`-gated `C1 + C3`, preserving `truth=0`!). | Replay on `all3789` `count` (`n=311`), scored by **exact number + blind frontier grader** (never substring `v2_auto`). Pass: `count >= +5.0 pts` (CI `> 0`), `truth=0 >= 66.7%` (`0` collapse), blended median `<= 8.0 s`. |
| **`VQA-4`** *(Conditional Wave 2 VLM)* | **2** | `object` (`−16`) & overall (if gap `> ~4 pts`) | **Stage 0 CPU screen of untried non-Chinese VLMs:**<br>• **`microsoft/Phi-4-multimodal-instruct-onnx`** (Microsoft, US, **MIT**, official `int4` ONNX, dynamic high-res vision).<br>• **`ibm-granite/granite-vision-3.2-2b`** (IBM, US, **Apache-2.0**, `2B` dense, quantized ONNX/GGUF).<br>**Mandatory `Q4b` safeguard:** Run a `20`-item answer-format & polarity check (`yes/no` leading word + `_ABSENT` phrasing) *before* freezing prompts for `all3789`. | Stage 0 (`20` items, `18` threads, `0` GPU layers): median `<= 8.0 s`, peak `<= 8.5 GB`, `0` polarity-format bugs. Then must beat `LFM2.5` across `all3789` (`CI > 0` on `grader v2`) with no kind `< -2.0 pts`. |
| **`VQA-5`** *(Defect probe)* | **2** | `structured_analysis` | **1. `DINOv2-base` swap gate ([Open_Ideas_By_Tool.md](../Open_Ideas_By_Tool.md) #11)** on a fresh reviewed AI-defect slice (`AUC >= large - 0.02`, saving `~1.0 GB` RAM & `4×` crop speed).<br>**2. Test retraining linear probe on `SAM 3` hand/face crops** (keeping existing `Grounding DINO` crops under Decision 3 if `SAM 3` crops lose `> 0.02` AUC). | Unseen Round 10 + fresh slice `AUC` non-inferiority (`>= -0.02`), specificity `>= 84.1%`. |
| **`VQA-Gate`** | **3** | All kinds | **Single-shot fresh confirm (`Round 44`, `~900` fresh questions; `r31, r32, r34` are all seen!) + Stratified `240`-item Sonnet 5.5 Head-to-Head:** Scored by **both** `grader v2` **and** blind A/B second frontier grader. Refresh `QUERY_KIND_RELIABILITY` & `QUERY_NONE_ANSWER_*`. | **Both** `grader v2` and blind A/B frontier grader `95% CI > 0`, no kind `< -2.0 pts`, false-premise `>= baseline`, blended median `<= 8.0 s`. |

---

### Tool 4: `caption` — Closing the Ceiling Gap (`≈ −4 to −6`), Cutting Inventions, & Retiring the `7.0 GB` `deep` Copy

**Root-cause diagnosis from [`tools/text.py`](../../src/fusion_vision_mcp/tools/text.py#L277-L338), archive audit, and [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md):**
1. **`caption(verify_text=true)` wastes `2.9 GB` RAM and `~4–6 s` on `Florence-2` `<OCR_WITH_REGION>`** (`tools/text.py:325`) even though `ocr_pages` (`PP-OCRv6`) already computed verbatim `text_regions` (`{text, confidence, box}`) 40 lines earlier at `tools/text.py:285` and discarded them!
2. **Two unfalsified recall levers sit ready:** (a) **Text-aware caption prompting** (`base` prompt when `ocr` has `>= 10` words + `cautious` prompt elsewhere, which gained **`+2.9 pts` on tune** in `caption_overnight_workplan` and only awaited a 100-item precision check on text-heavy images, plus `sharpened=True` on `Visible text:` and not counting `"/"` separators against the `400`-word cap in `visible_text_line`), and (b) **`Image type:` on `deep=true`** (`+2.4 pts` on round 21, omitted on `deep` only because unmeasured) + CLIP probability floor check.
3. **`caption` has no object-hallucination flag (`A3` `verify_objects`)**, and **`deep=true` holds a separate `7.0 GB` peak / `6.6 GB` resident bf16 PyTorch copy (`lfm.py`)** when `LFM3-VL-2B-ONNX` (`5.0 GB` peak) is already resident.

| Step | Wave | What Changes / Runs | Expected Gain & Resource Saving | Pre-Registered VisionBench Gate |
| :--- | :---: | :--- | :--- | :--- |
| **`CAP-0`** *(Audit & log)* | **0A** | **Record existing `A1/A1b/A2/A5` VisionBench screen results verbatim in [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md)** (referenced in [README.md](../README.md#L14)) + offline `A0` miss sort on the `120` tune images. | Prevents repeating any already-run `LFM3` caption screen and locks surviving vs closed arms transparently. | Pure documentation & cache audit (`0` model calls). |
| **`CAP-1`** *(Free `2.9 GB` on `verify_text` + `Visible text` polish)* | **1** | **1. Migrate `caption(verify_text=true)` from `Florence-2` `<OCR_WITH_REGION>` to `ocr_pages`'s already-computed `PP-OCRv6` `text_regions`** ([`tools/text.py`](../../src/fusion_vision_mcp/tools/text.py#L285-L336), [`ocr_fusion.py`](../../src/fusion_vision_mcp/ocr_fusion.py#L49)).<br>**2. Test `sharpened=True` on `caption`'s `ocr_pages`** (paired with `S1` `IOBinding`) and count only real words (`word != "/"`) against `CAPTION_TEXT_WORDS = 400`. | Expected (to be measured, not assumed): saves `~4–6 s` and the `Florence-2` load on `verify_text=true` when `read_text` is on (with `read_text=false` it must run `ocr_pages` itself); `0` regions on `sample.jpg`; the banner read as `"FusionVisionMCP"`; more real words on dense pages. | Verify `FusionVisionMCP-Dark.jpg` banner, `sample.jpg` (`0` regions), `60` Phase 11 text images (`fuse_caption_ocr` precision `>= Florence-2`), and Round 20 key-phrase recall (`CI >= 0`, median `<= 15.0 s`). |
| **`CAP-2`** *(Text-aware prompt + calibrated `Image type:` + `deep`)* | **1** | **1. Complete the parked text-aware prompt gate** (`>= 10` OCR words -> fuller prompt; `< 10` words -> `CAPTION_PROMPT`, `0%` fire rate on textless COCO photos so CHAIR holds!).<br>**2. Offline CLIP `Image type:` probability floor check** on round 21 (`194`) + `280` cached embeddings, and measure **`Image type:` on `deep=true`**. | Targets game UI (`54%`), app/web (`68%`), charts (`62%`), and docs (`66%`) at `0 ms` extra model cost, while bringing `Image type:`'s `+2.4 pt` boost to `deep=true`. | Tune (`120`) + 100-item blind precision check (`>= 90%` right on text-heavy additions) → fresh caption confirm (`raw` & `matched-length` `CI > 0`, COCO CHAIR-i/s `<= +1.0 pt`, median `<= 15.0 s`). |
| **`CAP-3`** *(Plan 2 `A3` — `verify_objects`)* | **1** | **Opt-in `caption(verify_objects=true)` via `S2` (`Sam3Detector` single-encode cache):** Deterministic boxable-noun extractor checks named nouns against `SAM 3 @ 0.125`, returning `{caption, unverified_objects, verified_objects}` (`~8–9 s` total via `S2`; graceful `"unavailable"` note if gated `SAM 3` cannot load—never Grounding DINO). | Surfaces the `12.4–16.5%` CHAIR object inventions without rewriting prose, matching `verify_text` and `verify_presence`. | COCO CHAIR (`300`): flagged nouns are invented **`>= 15 pts` more often** than unflagged (`n >= 20` each); report false-flag rate on generalist UI/screenshots. |
| **`CAP-4`** *(Plan 2 `A4/A5` — `deep` consolidation)* | **1 → 3** | **Consolidate `caption(deep=true)` onto `LFM3-VL-2B-ONNX` (`1024` tokens + thinking, `A5`) OR `SAM 3`-verified second-pass additions (`A4`):** Advance any surviving arm from `CAP-0`'s `A1/A5` audit to the fresh confirm round. | If `A5` passes, **retires the separate `7.0 GB` peak / `6.6 GB` resident bf16 `LfmCaptioner` ([`lfm.py`](../../src/fusion_vision_mcp/lfm.py))** in favor of already-resident `LFM3-VL-2B-ONNX`! *(Bonus Wave 2 follow-up: Gate K3 with `LFM3` on `measure_framing` can also retire `5.0 GB` `Moondream2` + `pyvips`.)* | Fresh caption confirm (`n >= 200` generalist + `300` fresh Open Images / COCO CHAIR): key-fact recall `>= 75.0%`, CHAIR-i `<= 16.5%`, `0` 8-gram loops, median `<= 35.0 s`. |

---

## 5. Dataset Hygiene, Memory Budgets & Verification Matrix

### 5.1 Strict Anti-Contamination Ledger (Seen vs Unseen Sets)

Multiple historical confirm sets were consumed during Waves 0–2 and **must be treated as SEEN (tuning/screening only, never final ship gates)**:
- **Now SEEN:** `round 22` confirm (`154` TextVQA, used by `OT-Gate`), `pool_confirm` (`89` real blur, used to pick `OT0`), `mixed_round31` / `mixed_round32` / `mixed_round34` (`query_image`), `count_round33` / `flat_round35` / `rounds 36–38` (`count_objects`), `presence_round39` (`verify_presence`), and `coco_chair` / `coco_chair2`.
- **Wave 3 Ship Gates:** Source **one coordinated fresh VisionBench batch (`Rounds 40–44`)** with dHash dedup (`Hamming <= 4` against all `7,170+` existing images), dual-model question phrasing (`slice a` + `slice b`), owner blind spot-checks (`>= 80–90%` agreement) *before* tool runs, and blind Sonnet 5.5 **M** runs on the identical manifests.

### 5.2 Memory & Latency Impact Summary (`31.5 GB` System RAM, `18` CPU Threads)

| Change | New Weights? | Peak / Resident RAM Delta | Latency Delta (CPU Median) |
| :--- | :---: | :--- | :--- |
| **Wave 0A (`verify_presence` SAM 3 skip + `inspection.py` early exit)** | None | `0.0 GB` | **`−7.3 s`** on `verify_presence` (`SAM 3 == 0, upper >= 3`); **`−11 s`** on person-free `structured_analysis` |
| **`S1` (`lfm_onnx.py` `IOBinding` + `CachedDecoder`)** | None | `0.0 GB` (`8.7 / 7.7 GB` unchanged) | **`−1.5 to −3.0 s`** across `caption`, `query_image`, `ocr`, `count_objects` |
| **`S2` (`sam3.py` single-encode vision cache)** | None | `+0.1 GB` transient (`7.1 GB` peak holds) | **`−45 s`** on 8-noun `verify_objects` (`~9 s` vs `~56 s`) |
| **`OCR-1a / OCR-1b / OCR-2`** | None (or optional RapidOCR medium) | `0.0 to +0.3 GB` | `+0 to +1.5 s` on text photos (offset by `S1`); `0 ms` on `lfm_read=false` |
| **`OCR-3` (`Restormer` MIT ONNX, Wave 2)** | Optional (`~55–105 MB` ONNX) | **`< 1.0 GB` peak** (add `"Restormer"` to `MODEL_MEMORY_GB`) | `<= +1.5 s` on triggered low-sharpness text crops only; `0 ms` on sharp pages |
| **`CNT-1 / CNT-2`** | None | `0.0 GB` | `0 ms` on `1–3` agreed photo counts; `+2–4 s` only on flat `0`-rescue / `1024`-tok charts or `SAM 3 == 0` look-alikes |
| **`VQA-1 / VQA-2 / VQA-3`** | None | `0.0 GB` | `0 ms` on 2D spatial OCR excerpt & `< 10%` selective 4-tile; blended median **`<= 8.0 s`** |
| **`VQA-5` (`DINOv2-base` probe)** | Smaller checkpoint | **`−1.0 GB` saved** (`1.4 GB → ~0.4 GB`) | `~3–4×` faster hand/face crop embedding |
| **`CAP-1` + `CAP-4` (`PP-OCR` `verify_text` + `LFM3` `deep`)** | None | One fewer `Florence-2` load on `verify_text` (it stays resident for its other consumers, §0.5 item 4) & **`−7.0 GB` peak / `−6.6 GB` res** (`lfm.py` retired if `A5` ships) | `−4 to −6 s` on `verify_text=true`; `deep` held `<= 35 s` |

### 5.3 Mandatory Execution Order & `src/` Merge Checklist

1. **Execution sequence (one wave/tool per branch):**
   - **Step 1 — Wave 0A:** Land the 8 approved codebase bug/contract/batch-routing fixes (§3.1) + unit tests + `Future_Ideas/` archive cleanup.
   - **Step 2 — Wave 0B:** Port `S1` (`lfm_onnx.py` `IOBinding`), `S2` (`sam3.py` vision cache), and run offline cache audits `CNT-0` & `CAP-0`.
   - **Step 3 — Wave 1 (VisionBench CPU screens):** `count_objects` (`CNT-1`/`CNT-2`) → `ocr` (`OCR-1a` [then `OCR-1b` if needed] + `OCR-2`) → `query_image` (`VQA-1..3`) → `caption` (`CAP-1..4`).
   - **Step 4 — Wave 2 (Conditional models):** `OCR-3` (`Restormer` MIT ONNX for heavy blur), `VQA-4` (`Phi-4-multimodal-onnx` / `Granite-Vision-3.2-2B` Stage 0 if gap `> ~4 pts`), `VQA-5` (`DINOv2-base`), and `Gate K3` (`LFM3` for `measure_framing`).
   - **Step 5 — Wave 3 & 4:** Single-shot fresh confirm rounds (`Rounds 40–44`) + Sonnet 5.5 **M** baselines → surgical `src/` merges.
2. **Server merge verification on every `src/` commit:**
   - `100%` offline replay parity on cached gate rows (fixture in `tests/`) + `>= 8` live determinism checks + live C0/text-free control replay.
   - Torch-free startup invariant: `.\.venv\Scripts\python.exe -c "import sys, fusion_vision_mcp; assert 'torch' not in sys.modules"`.
   - Static & test gates (with no benchmark holding models): `uvx ruff@0.16.1 check src tests`, `uvx ruff@0.16.1 format --check src tests`, `uv run --with mypy --with types-requests --with scipy-stubs mypy src`, `.\.venv\Scripts\python.exe -m pytest tests -q --ignore=tests/test_server.py`, and targeted `tests/test_server.py`.
   - `MemoryManager` check (`MODEL_MEMORY_GB`, `MODEL_RESIDENT_GB` in [`constants.py`](../../src/fusion_vision_mcp/constants.py#L474-L506)) + shared HTTP server (`127.0.0.1:8765`) `server_status`.
   - Synchronized assertion-first metadata across `src/fusion_vision_mcp/tools/`, [`manifest.json`](../../manifest.json), [`server.json`](../../server.json), [`README.md`](../../README.md), [`README_DETAILED.md`](../../README_DETAILED.md), [`CLAUDE.md`](../../CLAUDE.md), [`docs/history.md`](../../docs/history.md), and [frontier_capability_gaps.md](../frontier_capability_gaps.md), staged explicitly by path (`git add <paths>`).
