# Improvement plan: the 2026-12-18 scoreboard review

Status (2026-12-22): **DONE and archived 2026-12-22.** Approved 2026-12-18 (decisions in section 12); every step run or closed: steps 1-8 and 11 run, step 9 moot (its fresh rounds depended on gates that failed), Track M closed for now (Gemma 4 worse than LFM2.5; Ferret-UI research-only; Surya probed and closed: no clean blur router, half its added lines invented). See "Progress" below. This is
the plan after
[Handoff_And_Specialists_Plan.md](../Handoff_And_Specialists_Plan.md), which is approved and mostly executed: Wave A
re-measured, both table rungs shipped (`ocr(tables=true)` 2026-12-17 and `ocr(tables="aggressive")` 2026-12-18),
RapidOCR's 180-degree line classifier turned off (fresh confirm passed), the DePlot chart screen failed round 46, the
TableReadLab port closed (no better than shipped), and X1's `query_image` calibrator shipped as `answer_confidence`
(2026-12-18, `confirmed: false`; its confirm on round 34 has rules committed, VisionBench `d0d988f`, and has not run).
Where that plan has open steps, this one carries them forward; where its steps closed, they are not repeated.

**Review, 2026-12-18 (same day, before any build).** The draft was checked against `src/`, VisionBench's log and
reports, and the project memory. What changed, so the reasons stay visible:

- **C4 corrected:** the `answer_confidence` confirm is not a new Gemini round. It runs on round 34 (never used to fit,
  the user's preference for existing images), rules already committed (`d0d988f`). It moves to the front: it is the
  cheapest decisive step in the plan.
- **C1's fit/test pairing replaced:** rounds 26/27 predate C1 (no LFM3 boxes, no fused `count_agreement`), and
  `COUNT_AGREEMENT_FUSED`'s figures were themselves derived on r33/r35, so testing there would score a calibrator on
  data one of its inputs was fitted to. LFM3 also has no `answer_with_probs` yet, and a count's "answer" is a box list,
  so its separation screen is genuinely open.
- **C2 kept on one domain:** fitting on photos and testing on flat images measures domain shift, not the calibrator.
- **C3 made concrete:** sub-floor spans are dropped inside `ppocr_engine.spans`, so they never reach `ocr_pages`; and
  `readtext` is shared by the caption text line, VQA context and table cells, which must stay byte-identical.
  `degraded_text` got a bar.
- **S2's first skip removed: it was circular.** The LFM2.5 count check *is* `count_agreement` (`_early_count_reply`),
  and agreement would be an input to the count calibrator that gates the skip.
- **S3 trimmed to what is new:** IO binding shipped on both LFM decoders (Wave 0B S1, no speed gain), LFM3's memory
  patterns are off (M2), arena changes were declined (`no_arena`), and both decoders are already q8. What remains is
  LFM2.5's fp32 vision encoder, which is an output-changing screen, not an equivalence one.
- **S4 (OpenVINO) gets a tolerance bar:** a different runtime will not give byte-identical text, so it is gated like Q3
  (SAM 3 bf16), not by equivalence.
- **The `crowd_range` "regression" is probably explained:** the line-classifier change and tables do not touch
  counting. Between the
  2026-10-21 and 2026-12-16 runs the SAM 3 run gate (`CROWD_RANGE_RUN_UPPER`, 2026-10-27), SAM 3 bf16 (Q3) and P2
  shipped; shown also fell 16.1% -> 12.6%, so the in-range share is over a different, small set of rows. The replay
  stays (zero compute), reframed.
- **Track T gets a seen-data go/no-go before a fresh round,** so the user's image budget is spent only on a method
  that has shown a chance; section 10's "no pixel heuristics for structure" is reworded so it does not contradict it.
- **Track M:** ShowUI and UGround-V1 are built on Qwen2-VL, a Chinese base, so they leave the default list; Gemma
  successors are restored from X3's watchlist.
- **Track N:** each item got a test set and bar; masks split so the smallest useful piece ships first.
- **Every step is labelled with the model/session to run it in,** and the order now pauses for the user between
  steps (section 9). Decisions for the user are collected in a new section 12.

**Progress (to 2026-12-21).** What each numbered step of section 9 came to; details in the VisionBench scripts named.

- **Step 1, `answer_confidence` confirm on round 34: PASS**, `status` shipped on the user's OK (2026-12-18).
- **Step 2, `crowd_range` replay and error mining: explained, no regression** (`plan1218_step2_mining.py`, `c8e99e8`).
  91 counts showed the range in both runs (in range 46 -> 47); 28 of the 29 shown only in October lost it to the SAM 3
  run gate (`possibly_more.upper` < 3). Run #5's count misses: 675 of 747 truths are 1; 109 single objects overcounted,
  66 sent to 0; agree 82.6% exact vs disagree 43.5%. `ocr` on artwork 17.9%: 19 of its misses are empty pages
  (signatures and dates).
- **Step 3, profile** (`plan1218_step3_profile.py`, `d740fc5`, `f09dfed`): `ocr` 11.5 s median, `lfm_read` 66% of it
  (decode 56%); `caption` 14.4 s, LFM2.5 decode 75%; `count_objects` 15.8 s (re-run with RAM-only eviction off),
  LFM3 decode 23.8%, LFM2.5 decode 19.5%, SAM 3 encode 18.0%. The LFM2.5 image encoder is under 20% everywhere, so
  section 5 item 3 (a quantised encoder) is **not justified on time**. Side finding: with ~10 GB RAM free, the memory
  manager reloaded LFM2.5 on about every other count (~45 s a count); reloads, not any stage, are then the cost.
- **Section 5 item 2, `lfm_read` skip screen: FAIL** (`ocr_lfm_skip_screen.py`, `9b35b14` / `c929593`). Only one rule
  kept recall within the bar, and it skipped 0.5% of pages on confirm (needed >= 25%). `lfm_read` stays on every page
  with text.
- **Step 4 (Track C items 2-3): `unread_regions` and `degraded_text` FAILED** (2026-12-19, VisionBench `9f86044`).
- **Step 5 (Track C item 1): count calibrator FAILED** (2026-12-19, `18ad856`): no cut reached 96% on fit (test AUROC
  0.762). The user closed confidence work there (no count probability field).
- **Step 6, Track T go/no-go:** rules and harness committed (`tables_grid_gonogo.py`, `104a0a2`; bars against shipped
  measured in the same run: right +10 points, right tables >= shipped, partly ruled right > shipped, negatives with a
  table <= shipped). The shipped `aggressive` baseline with the line classifier off is 15/29 (51.7%), not the 48.3%
  quoted in section 6. **NO-GO, Track T closed (2026-12-22, the user's decision).** The module was built by Gemini
  (Antigravity) from the Sonnet handoff, within every rule, frozen at VisionBench `9c005a3`. On round 44, the set it was
  tuned on, it lost to shipped: 20 of 32 real tables right vs 25 (paired -5, CI -9 to -1), partly ruled 16 vs 18,
  fully ruled 4 vs 7; geometry alone -6. It was right 20 of 23 where it matched Table Transformer's rows x columns and
  0 of 9 where it did not, so the words added no right table. Round 45's `test` was not run (no run without a
  decision); `aggressive` stays as shipped. Real-world table structure stays an open gap with no untried direction
  in this plan.
- **Step 7, OpenVINO (section 5 item 4):** pilot rules `speed_openvino_pilot.py` (`7d802e5`), Intel's
  `onnxruntime-ep-openvino` 1.9.0 plugin beside ORT 1.32 (the old `onnxruntime-openvino` wheel stopped at 1.23).
  **Result: FAIL** (`bf06ae7`): median per caption OV / CPU x1.002 (bar <= 0.90), 8 of 20 replies identical. The
  decoder's `GroupQueryAttention` nodes (8 in LFM2.5; LFM3's export has them too) are not taken by the OpenVINO EP and
  stay on the CPU EP, splitting the decoder into 9 islands. The EP route is closed for both LFMs; full IR conversion
  was tied to an EP gain and is not taken. Track S has no open item left that the profile justifies.
- **Step 8, Track N: done** (masks, cutouts, `segment`, `estimate_depth` shipped; image diff failed; anatomy stopped).
  `estimate_depth` moved to DPT-Hybrid after depth round 47 (`e5580e8`).
- **Frontier ceiling for photo counts is overstated:** on round 33 items whose truth the user checked (38), Gemini
  scores 73.7% and Sonnet 76.3% (VisionBench-labels `d9852c3`); the 86.6% in section 2 rests on keys a model wrote.
- **Track M:** Gemma 4 E2B/E4B (Google, Apache-2.0) now has an onnx-community ONNX export. Earlier Gemma 4 tries failed
  on time/memory (E2B in torch, `caption_track4.py`) or quality (E4B at IQ2 in llama.cpp); the ONNX build at q4/q8 is
  untried and is the next `query_image` Stage 0 candidate (it needs an ONNX runner first). Ferret-UI Lite (Apple) has
  no public weights found. **Runner written 2026-12-22** (VisionBench `benchmarks/gemma4_onnx.py`, `95d1dbe`; the model
  card's ORT loop with IO binding, greedy, `enable_thinking=False`). Smoke on three fixtures, q4: E2B 1.4-4.7 s an
  answer, 6.4 GB peak; E4B 3.1-7.5 s, 7.6 GB; both read the banner exactly. **Stage 0 PASS 2026-12-22** (VisionBench `gemma4_onnx_stage0.py`, rules `b971726`, result `8114527`): E2B-q4 carried forward, 5.38 s median, 3.4 GB peak (shipped LFM2.5 on the same 20: 5.12 s); E4B-q4 8.20 s, just over the 8.0 bar; both int8 builds fail (E4B 10.2 GB, E2B 74 s). Accuracy screen rules `f2b9b35` (Q4b's bars, all3789, plus an E4B screen on a fixed 400 at the user's request). **E4B screen 2026-12-22** (result `15391fb`): on the 400, shipped LFM2.5 v2* 88.5, E4B-q4 83.0, E2B-q4 73.25; E4B - E2B +9.75 (CI 5.5 to 14.0), over the +5.0 margin, so the rule proposes a full E4B run (needs a waiver of the 8.0 s bar; E4B median 7.80 s here). Both trail shipped: E4B -5.5 (CI -9.25 to -1.75; count -21, object -24, yes/no -13), E2B -15.25 (CI -19.75 to -10.75). **Gemma 4 closed 2026-12-22 by the user**: E4B is worse than shipped LFM2.5, so neither the full E2B run nor a full E4B run goes ahead; `query_image` stays on LFM2.5.
- **Track M, UI interim step (zero compute, `plan1218_ui_detect_mining.py`, `b82d643`):** on run #5's screenshot and
  game-UI rows, SAM 3 found 50.0% of 110 UI-element boxes (app/web 44.1%, game UI 59.5%), first box right 43.8%; other
  objects on the same images 45.1%. Screenshots are weak as a whole; windows, panels and generic names ("button",
  "menu") are the misses. That is the number a UI detector must beat.
- **Track M, Ferret-UI licence and base check (2026-12-22, desk check, no compute): excluded from shipping.** Apple's only public weights are Ferret-UI 1 (`apple/ml-ferret/ferretui`, released 2024-10-08): FerretUI-Gemma2b and FerretUI-Llama8B, zips on Apple's CDN, on Gemma-2B and Llama-3-8B (both non-Chinese) with a CLIP vision tower. The notice: "intended and licensed for research use only", bound by the Gemma and Llama licences, training data CC BY-NC 4.0, "models trained using the dataset should not be used outside of research purposes"; the repo code is Apple's sample-code licence. Ferret-UI 2 and Ferret-UI Lite have no public weights. The Hugging Face copies (`jadechoghari/Ferret-UI-*`) are a third party's repackaging with no stated weight licence. A research-only model cannot ship in a public MIT tool, so a Stage 0 could not change a decision and is not run. It would also be torch-only (LLaVA-style code, no ONNX), unlikely to meet 8 s on CPU. UI detection has no licensable candidate in hand; the 50.0% SAM 3 baseline stands.
- **Track M, error mining of run #6 (2026-12-22, zero model calls; VisionBench `plan1218_run6_mining.py`, `c41c1e4`):** `query_image` 178 of 1,200 wrong, text 100 of 341. About 34 of the 178 (19%) are grader or label wording, not model errors: 18 text answers right but for accents, spacing or punctuation (Frères/FRERES, E32915/E 32915), 8 partial ("123" for "EXIT 123"), about 8 colour/position synonyms (grey/gray, "upper right"/"top right"). Of 65 truly wrong text answers, 33 had the answer in the same image's `ocr` reply (dense screenshots: the wrong element quoted) and 32 were never read by `ocr` (painting signatures and years, faint handwriting). `answer_confidence` holds: confident 315 answers, 98.4% right. Caption key-phrase misses are OCR-limited (40 of 316 in the `ocr` reply). Detect misses on app/web and game UI are UI parts and generic names (button, logo, photo, minimap, panels). Possible follow-ups, each the user's call: a VQA scorer audit (accent/space-insensitive text match, colour and position synonyms) with a blind review of the flips first, as Track 6 did; and the wrong-element text answers as the target for any future `query_image` candidate. **Does the strict grader hurt the tool more than the frontier models?** Checked the same day on round 29's 240 questions, the only set all three answered: grader v2 (user-reviewed flips) moved the tool 198 -> 203, Sonnet 5.5 218 -> 219, Gemini 226 -> 226; a looser unreviewed rule (accent-, space- and punctuation-free containment plus grey/gray, upper/top, lower/bottom) adds tool +4 (one of them a misread), Sonnet +2, Gemini +2. The strictness costs the tool about 2 points more than the frontier models, against gaps of 6.7 (Sonnet) and about 9.6 (Gemini) points under v2. The user decided not to pursue the scorer audit: it would move the reported number a little and change no decision. On the user's second look (2 points are hard to come by), grader v3 rules were written and its flips counted (VisionBench `vqa_grade_v3.py` / `vqa_rescore_v3.py`, `92272a2`, `2285d2d`): 73 flips, 56 cards, up to +1.6 on run #6, but on the frontier 240 the tool +3, Sonnet +2, Gemini +2, so the gap moves at most 0.4 points (the 2 points were mostly v2, already counted). **The user stopped there; the cards were not reviewed and no figure changed.**
- **Track M, Surya probes (2026-12-22, zero model calls; VisionBench `surya_router_probe.py`, `surya_noise_probe.py`):** two questions the 2026-12-19 screen left open, on its saved texts. Router: a Laplacian sharpness test separates the blur pool from sharp pages only at AUC 0.80; routing 80% of blurred pages keeps 6.1 of the 6.7 points but also routes 101 of 154 ordinary r22 photos. Noise: of 429 lines Surya added on r22 pages, 52.5% are in Gemini's blind transcription against 71.3% of the shipped lines, with 49 repeats, 19 raw model tokens and invented book titles on a bookshelf page. It invents text, which `ocr` is built not to do.
- **Step 11, phase-11 run #6: level with run #5** (VisionBench `reports/visionbench_report_20261221_225314`, 400
  images, CPU, 10 h 25 m, 0 errors, no replies reused). OCR key phrases 81.1 -> 80.8%, caption keywords 72.0 -> 71.9%,
  key phrases 79.8 -> 79.9%; detect, count (72.6% exact), VQA (85.2%) and the defect probe unchanged to the decimal;
  server peak 14.7 -> 10.9 GB. Every count and detect reply and all caption prose are byte-identical to run #5, so on
  Windows onnxruntime 1.32 left both LFM decoders' output unchanged here. The 126 changed captions differ only in
  the `Visible text` line, and 17 of 1,240 VQA answers changed, both downstream of the line classifier going off
  (2026-12-18). `estimate_depth`, masks, cutouts and `segment` are not in phase 11.

Sources: the phase-11 run #5 report (VisionBench `reports/visionbench_report_20261216_223939.json`, 400 images, CPU,
10 h 11 m, 0 errors) and its saved replies (`.replies.jsonl`); [frontier_capability_gaps.md](../frontier_capability_gaps.md)
("Wave A re-measure"); [Open_Ideas_By_Tool.md](../Open_Ideas_By_Tool.md); [docs/history.md](../../docs/history.md);
[archive/Speed_And_Memory_Plan.md](Speed_And_Memory_Plan.md); a code review of `src/` and `tests/` (2026-12-18);
the git log to 2026-12-18.

## 1. Bottom line

Four moves, in the order they pay off:

1. **Finish the confidence work** (Track C). It is the only lever that works on the gaps no local CPU model can close
   (flat 6+ counts, heavy blur, VQA text questions): make each answer say how sure it is. It does not close those gaps; it
   tells the caller which answers to trust. `query_image` has a probability, and its `status` waits on the round 34
   confirm (rules committed); counts and detection have neither yet.
2. **Profile before optimising** (Track S). `count_objects` (15.4 s median) and `caption` (14.9 s) are 3-10x slower
   than the rest of the tools. The last speed plan taught that concurrency is not the answer (S5, x0.96), so this track
   starts with a profile, prefers skip-work over parallel-work, and gates each change: equivalence for code that only
   moves work, an accuracy bar for anything that skips a step or changes numerics.
3. **Re-attack real-world table structure with the one untried direction** (Track T): a grid built from OCR word
   geometry inside Heron's box, checked against Table Transformer, screened first on rounds 44/45 and confirmed on a fresh round only if
   that screen shows a real margin. Detection is no longer the weak
   part; rows and columns on partly ruled tables are (23.5% right).
4. **Run the standing model intake and the already-sized new capabilities** (Tracks M and N). Every large gain in the
   record came from a model swap or a specialist; none came from asking the same model to try harder.

## 2. The scoreboard this starts from

Phase-11 run #5 (2026-12-16) unless noted; frontier figures are Wave A's Gemini run on the same items.

| Row | Figure | Frontier / ceiling | State |
| --- | --- | --- | --- |
| `spatial_relations`, `dense_region_caption`, `classify_image`, `measure_framing`, `score_aesthetics` | contact 92%, dense recall 74%, 98.5% at p>=0.5, subject box 84.4%, rho 0.49 | ahead or par | at or ahead |
| `detect_objects` overall | recall 65.3%, absent boxed 9.5%, first box 67.6% | par | par; screenshots 40.2% / game UI 55.0% recall lag by kind, and no UI-element detector exists |
| `ocr`, clean screens and documents | ~97% of lines exact | ~97-99% | par |
| `caption` | keywords 72.0% / word forms 73.0% | label ceiling 77.1% | about -4 |
| `count_objects` exact | 72.6% (MAE 0.71) | — | improved overall; the split rows below lag |
| `query_image` | 85.2% contained (text questions 71.0%, worst kind); 81.2% strict on r29 | Gemini 94.2% strict | weaker, -13.0 |
| `ocr`, photos | 78.6% answers read (r22 confirm) | Gemini 87.0% | weaker, -8.4 |
| `ocr`, heavy blur | 62.2% key phrases | Gemini ~97% (upper bound) | weaker, about -35 |
| `count_objects`, flat 6+ | 40.0% (r35) | Gemini 95.6% | weaker, -55.6; the largest measured gap |
| `count_objects`, vector charts | 51.5% (r35) | Gemini 98.5% | weaker, -47.0 |
| `count_objects`, photos | 64.5% (r33 replay with C1/C3/P2) | Gemini 86.6% | weaker, -22.1; absent objects 63.2 vs 93.1 |
| Defect probe | sensitivity 41.7% / specificity 87.5% (phase 11) | mixed | sensitivity lags |
| `ocr` by kind | artwork 17.9% / illustrations 51.3% key-phrase recall | — | weakest kinds; miss patterns never mined |
| Real-world tables | `aggressive` right 48.3%; `tables=true` finds ~1 in 8; partly ruled structure 23.5% | frontier reads most | weaker; the user asked to circle back 2026-12-18 |
| Latency (run #5, median / p90) | `count_objects` 15.4 / 24.6 s; `caption` 14.9 / 23.3 s; `ocr` 9.9 / 21.2 s; `query_image` 4.7 / 8.9 s; `detect_objects` 1.6 / 9.1 s | — | count and caption are the slow tools |

Two anomalies to chase cheaply, before any budget is spent:

- **`crowd_range` in-range fell 60.0% -> 52.1%** between the 2026-10-21 and 2026-12-16 runs, while the share of
  counts showing it fell 16.1% -> 12.6%. Neither December change (line classifier, tables) touches counting. What did
  change in between: the SAM 3 run gate (2026-10-27, documented at 80.4% vs 85.9% always-on on crowds, and on
  generalist images the range mostly marks 1-3-object overcounts, holding the truth ~55-60%), SAM 3 bf16 (Q3), C1 and
  P2. Join the two runs' cached count rows by image (DuckDB over the `.replies.jsonl` files, zero model calls): if the
  drop sits on rows where the range is no longer shown, or on the documented generalist-overcount pattern, record it
  as explained; only a drop on rows shown in both runs is a lead, and then the Q3 bf16 SAM 3 count is the first
  suspect (its gate re-checked detection, not `crowd_range`).
- **Run #5 is a seen set** (tuned against since 2026-10). Its figures read as the server's level, not fresh gains;
  phase-11 run #6 waits until this plan ships something.

## 3. What works and what fails (the record, unchanged)

Worked: a better model in the slot (LFM2.5 caption +6.2, SAM 3 absent boxed 70 -> 9%, LFM3 count boxes +10.8/+16.0); an
independent second check (`verify_objects`, C3/P2 crop checks, `verify_presence`, `answer_confidence`); routing to a
specialist (`classify_image`, `region=`); verbatim tool output (`Visible text`, `lfm_read`, OT0); stated per-output
reliability; the targeted speed wins (encode cache, SAM 3 bf16, 12 threads).

Failed (~20 recorded on 2026-12-07, plus the December screens): every same-model prompt, tile, token and threshold
screen on LFM2.5/LFM3; pixel heuristics where a model is needed (zoning, chart colours, pixel diff); restorers
(Restormer); small quantised general VLMs; one tool's output in another model's prompt; caption stages in threads (S5);
cost-aware eviction (M1); DePlot on real charts (round 46); TableFormer and Granite-Docling as table structure readers;
the TableReadLab port.

Implication: every step below uses a new model via Stage 0, an independent signal, a specialist, or honest confidence.
Rules carried over: bars fixed before each run; fit and test on different sets; negative controls first; equivalence and
<= 2% speed gates for code-only changes; fresh-round confirms (D3: Gemini-proposed, as few images as will pass); no GPU
(I/O MMU bugcheck); no Chinese-developed models; no heavy tuning of Grounding DINO or PP-OCRv6; fine-tunes wait for the
"good" bar; measurement runs through VisionBench, never an ad-hoc harness in this repo.

## 4. Track C — finish confidence and honesty fields (code only; highest certainty)

The `query_image` calibrator passed its screen (95.3% right at 18.8% coverage on round 32) and shipped as
`answer_confidence`. Extend the same pattern — ONNX token signals (mean log-prob, first-token probability, length) plus
the signals the tools already compute, one small logistic calibrator per tool, fit and test on different fixed sets,
the 95%/CI-floor-90 bar of the 2026-12-17 decision, answers byte-identical, <= 2% extra time:

0. **Run the `answer_confidence` confirm on round 34 first** (rules VisionBench `d0d988f`, v1 grade primary, already
   committed). It is the cheapest decisive step here: a pass sets `confirmed: true` and turns on `status` (the user's OK),
   and it tells items 1-2 whether the X1 recipe (token signals + kind + route, cut fixed out of fold) transfers to a
   round it never saw. A fail stops items 1-2 until the reason is understood (cut drift was the fragile part last time).
   *(Opus 5.5, this session: runs the script and reads it.)*
1. **`count_objects` confidence — separation screen before any calibrator.**
   - **Signals first.** `Lfm3OnnxBoxCounter` has no `answer_with_probs`; add the same read-off-the-logits recorder
     `lfm_onnx` got (equivalence: the box reply byte-identical, <= 2% time). A count's answer is a list of boxes, so the
     screen tries mean log-prob over the whole reply and over the coordinate tokens; LFM2.5's `COUNT_CHECK_COUNT`
     reply is the second token source (its `answer` already runs through `answer_with_probs` and discards the
     probabilities, so keeping them costs nothing).
   - **Fit/test pairing, fixed in the rules commit:** fit on r33 (photos) + r35 (flat), the C1-era sets whose LFM3 and
     LFM2.5 replies are cached (re-asked once to get the probabilities; the replies must replay identically). Test on
     sets never used to fit `COUNT_AGREEMENT_FUSED` or this calibrator: r40 (P2's photo look-alikes and present 1-2,
     310 rows) for photos. **There is no unused flat count set**, so flat counts get a probability only, no `status`
     (decision 2); a fresh flat round is not budgeted until the photo result is in. r26/r27 cannot be used: they predate C1.
   - Inputs beyond tokens: `count_basis`, `count_agreement.agree`, `crop_check.trigger` and outcome, `possibly_more`
     upper > count, crowd range shown, the reported count itself (exactness falls with count). Bar: the 95% /
     Wilson-floor-90 rule; coverage reported, not gated.
   - The screen runs on photos and flat separately; one passing does not carry the other.
   *(Opus 5.5 to write the rules; the recorder and replay code to spec: Sonnet 5.5, new session + handoff.)*
2. **`detect_objects` top-box confidence.** Inputs: SAM 3's top score, the gap to the second score, the box's area
   share, the router's photo/flat decision. (`trust` is rank-derived, so it adds nothing beyond "is the top box".)
   Fit and test **within one domain**: photos fit on sprint R's held-out generalist boxes, test on phase-11 run #5's
   detect rows (cached, SAM 3 bf16, never used to fit anything); flat images fit on half of gate F's 88 and test on
   the other half by a split fixed before the run, and with only ~44 test boxes the Wilson floor will likely fail —
   that is an acceptable "no status" outcome, not a reason to pool. This may collapse to a single score cut (as
   `classify_image` >= 0.5 did); if one signal is enough, ship the rule, not a model. *(Opus 5.5.)*
3. **`ocr` honesty fields** (the approved plan section 5, never run). Both are additive fields; `text`, spans, the
   caption text line, the VQA OCR context and table cells stay byte-identical (replay on the r22 and blur pools).
   - **`unread_regions`:** today the sub-floor spans are dropped inside `ppocr_engine.spans` and never reach
     `ocr_pages`. Keep `readtext`'s output unchanged and return the dropped boxes on a separate path that only `ocr`
     reads (coordinates and the recognizer's score, no text; EasyOCR languages get none). Drop a box that overlaps a
     kept span or a sharpened-pass span (IoU >= 0.5). LFM lines have no boxes, so a band LFM did read can still be
     listed; say so in the field's note rather than guess. Bar, fixed before the run: on text-free images (the pinned
     empty-output set) it lists at most 1 region on <= 10% of images — otherwise it is a noise list and does not ship.
   - **`degraded_text: true`:** define it exactly in the rules before scoring: the sharpened pass added >= N lines, or
     >= K% of kept spans sit in [0.75, 0.85), or `unread_regions` is non-empty (N, K picked on the blur pool's tune
     half only). Score on the other half and the ladders: among images flagged, the share truly blurred (precision)
     and the share of blurred images flagged (recall), against the failed Laplacian flag's 36% false "sharp". Bar:
     precision >= 80% and false "sharp" below 36% on the test half; else it does not ship.
   *(Opus 5.5 for the rules; the code to spec can go to Sonnet 5.5, new session + handoff.)*
4. **Module shape (only once a second calibrator passes):** then, not before, grow `vqa_confidence.py` into a shared
   `confidence.py`, coefficients as JSON beside `data/vqa_calibrator.json`, so a calibrator swap is a data-file change.
   Replay fixtures in `tests/` pin every shipped gate, as the `query_image` one already does. Building the shared
   module for one calibrator would be speculative.
5. **Deliberately not here yet:** caption prose objects and presence answers (X1's other scope). They already carry
   independent checks (`verify_objects`, `verify_presence`) with stated figures, and each has only one cached round
   (coco_chair3, round 39), so a calibrator there needs a fresh round for its test set. Revisit after items 0-2.

## 5. Track S — latency and performance (profile first; every change gated)

`count_objects` (15.4 s median / 24.6 s p90) and `caption` (14.9 s / 23.3 s) are the slow tools; `ocr` (9.9 s / 21.2 s)
is third. The 2026-12-16 speed plan closed with real wins but also real failures (S5 threads x0.96, M1 eviction) and
declined items (S4, `no_arena`), so every item here starts with a profile. Two kinds of change, two gates:
**equivalence** (answers byte-identical, no other tool more than 2% slower) for code that only moves work, and an
**accuracy bar fixed before the run** for anything that skips a step or changes numerics (a skip changes output on the
rows it skips; a new runtime changes floating point).

Already done and not repeated: IO binding and denormal flushing on both LFM decoders (Wave 0B S1, speed level),
LFM2.5's image-encode cache (S3), SAM 3's encode cache and bf16 (S2, Q3), LFM3's memory patterns off (M2), 12 threads
(Q4); both LFM decoders are already q8.

1. **Profile before anything else** (pyinstrument through the real server, one warm process, ~30 phase-11 images per
   tool, run while no benchmark holds a model). Expected shape from the record, for the profile to confirm or refute:
   `count_objects` on an agreeing 1-2 count pays P2's SAM 3 half (+12 to +15 s median at its gate) on top of
   Grounding DINO, LFM2.5's check and LFM3's boxes; `caption` is ~11 s of LFM decode plus the OCR text line; `ocr`'s
   tail is `lfm_read` (~5 s on pages with text) plus the sharpened pass (~1.4 s). Report time per stage and how often
   each stage runs. No optimisation is chosen before this says what does. *(Opus 5.5, this session.)*
2. **Skip-work candidates, each an output-changing screen** (allowed, decision 4; if no stage is above ~20% of a
   tool's time, Track S stops after step 1). Which ones go to a screen depends on step 1; candidates
   the record already suggests:
   - **P2's SAM 3 half** is already asked only when the score half does not fire, and repeat SAM 3 calls on one image
     hit the encode cache, so there is no free skip left there; it is a candidate only if the profile shows its first
     encode dominates agreeing 1-2 counts, and then the lever is a cheaper trigger, which is a fresh P2 round (P2 was
     shipped with this cost accepted by the user).
   - **`lfm_read` when the first reading is already "complete"** by a rule fixed before the run (e.g. high mean span
     confidence and no `unread_regions`): bar, key-phrase recall on the r22/blur/TextVQA pools no more than 0.5 points
     below shipped with the time saved reported, the OT0 style of bar.
   - *Not* skipping the LFM2.5 count check: it is `count_agreement` (`_early_count_reply`), and agreement is an input
     to the Track C count calibrator, so gating it on that calibrator is circular.
   *(Opus 5.5 for the rules; code to spec: Sonnet 5.5, new session + handoff.)*
3. **LFM2.5's vision encoder is the remaining fp32 piece** (`LFM_ONNX_FILES`: fp32 encoder and embeddings, q8
   decoder). If the transformers.js export at the pinned revision ships a q8/q4 encoder, screen it as an
   output-changing change on round 31/32's cached answers (accuracy no more than 0.5 points down, the
   `answer_confidence` calibrator re-checked, since it was fitted on fp32-encoder logits). Only worth it if step 1
   shows the encode is a real share of time; after S3 the encode runs once per image.
4. **OpenVINO screen** (the "maybe" the approved plan section 7 already lists): LFM2.5 and LFM3 through
   ONNX Runtime's OpenVINO execution provider first (a pip add, no IR conversion), full IR conversion only if the EP
   shows a gain. Intel, Apache-2.0. Bar: faster on median *and* not higher peak memory, and answers on the same cached
   sets within 0.5 points of shipped (text will not be byte-identical across runtimes). Adopt only if all three hold;
   otherwise drop without regret. PP-OCR stays on RapidOCR's own runtime (no heavy work on a model slated for
   replacement).
5. **`crowd_range` replay** (section 2): cached count rows joined by image, zero model calls.

Implementation would land in `lfm_onnx.py` / `lfm3_onnx.py`, the count cascade in `analysis.py`, and `ocr`'s second
readings in `analysis.py`; latency is measured by VisionBench, which already records median and p90 per tool.

## 6. Track T — real-world tables circle-back (the user's standing request of 2026-12-18)

Where the tables work stands: rendered screens and PDFs are in good shape (`tables=true` right 89.8%, `aggressive` 85.4%
on round 45), detection on real images is no longer the weak part (Heron finds 63%), but **rows and columns on real
tables are** — `aggressive` right 48.3%, partly ruled 23.5%, and two same-kind structure readers (TableFormer,
Granite-Docling) already failed. The one untried direction, which [Open_Ideas_By_Tool.md](../Open_Ideas_By_Tool.md) names:

1. **New module `tables_grid.py`:** inside Heron's table box, build the row/column grid from PP-OCR word and line
   *geometry* (projection profiles, gutter snapping), then check the reconstructed grid against Table Transformer's
   structure; agreement becomes the per-table `confidence` signal — the round-44 arm-C pattern that shipped. Adopt
   TableReadLab's confirmed-safe clean-ups (1-D NMS, empty-column drop, gutter snapping, edge-row recovery, guarded
   spanning cells, overlap-aware cell text); its failed ideas (heuristic row splitting, span splitting, unconditional
   snapping, low rescue floors) stay on its "did not work" list and are not repeated. Expectation, stated honestly:
   TableReadLab's clean-ups alone tied shipped (15 vs 15 on r45), so any gain has to come from the new part — the
   grid built from the words the OCR actually read, with Table Transformer as the independent check. This is geometry
   over OCR output, not pixel zoning; section 10's ban is on the latter.
2. **Go/no-go screen on seen data first (cheapest decisive check, zero new images).** Run the arm on rounds 44 and 45's
   real tables (seen, so it decides only whether to spend a fresh round): it must beat shipped `aggressive` on round 45
   by >= +10 points right (>= 58% vs 48.3%), partly ruled better than 23.5%, and no more false tables on r45's 108
   negatives (decision 3). A miss stops Track T with a documented reason and the user's
   images are not spent. *(Opus 5.5 for the rules and reading; the module to spec can be Sonnet 5.5, new session +
   handoff.)*
3. **Fresh round only if step 2 passes** (rounds 43-45 are consumed): a Gemini-proposed, blind-labelled set of real
   tables, partly ruled ones included, per D3. Bars (decision 3): real tables right >= 70% (vs 48.3% shipped), partly
   ruled right >= 50%, negatives with a table <= 5%, rendered tables within 5 points of shipped, with ship-if-better
   beneath them as on round 45.
4. **Sibling idea, cheap, born-digital PDFs only:** when a PDF page has a text layer, take word boxes from it instead
   of OCR (exact text and geometry). It changes nothing for photos, the weak case, so it is a follow-on, not the lead.
5. **Still the user's, when step 3 is reached:** the image budget for the round; whether a pass ships as a new
   `tables=` mode or as an upgrade inside `aggressive`.

## 7. Track N — new capabilities already sized and licensed

From the approved plan section 6 and the user's own ideas, in value-per-cost order, each behind its stated Stage 0:

1. **Masks / cutouts / SVG** (code only; the user's 2026-12-15 idea), in three pieces that each ship on their own:
   - **1a. Mask export** (smallest, most reusable): a `masks=true` option on `detect_objects` / `spatial_relations`
     returning the masks already computed, as COCO RLE in the JSON and optionally a PNG written to disk (the
     Output_And_Ingestion conventions). Gate: mask IoU against COCO's own masks on the existing COCO fixtures, reported
     per detector, with SAM 3's masks and SAM2's masks scored separately; a negative control (an absent name) returns
     no mask. No new model.
     **Result (2026-12-19): shipped with SAM2 for both, M5 waived.** VisionBench `masks_export_gate.py` (rules
     `c2df303`, result `7f9fbc9`, 281 COCO photos): mask quality passed (top box: SAM 3's own 0.822, SAM2 0.808, box
     filled 0.609; spatial SAM2 0.803 vs 0.599), but M5 failed (88.4% of masks >= 90% inside their box, bar 95%): SAM 3's
     masks on candidate boxes spilled out (84%), SAM2's did not (98%; spatial 99.6%). The user chose SAM2 masks for
     `detect_objects` too.
   - **1b. Prompted segmentation and cutouts:** box- and point-prompt segmentation on SAM2 with no text label; RGBA
     cutouts refined with `pymatting` (MIT) from an eroded/dilated trimap. Gate: edge quality against a matting set
     with true alpha (licence-check first, e.g. a public alpha-matting benchmark), vs the raw mask.
     **Result (2026-12-20): ViTMatte passes, pymatting fails R1.** VisionBench `cutout_matting_gate.py` (rules
     `df902d6`, result `b828c82`). Sets on the user's choice: AIM-500 + alphamatting.com's 27 (non-commercial terms,
     internal only, kept in `Workbench\downloads\matting`); ViTMatte (hustvl, Apache-2.0) added as a second arm on the
     user's go under the 2026-12-20 preference rule. SAM2 mask on the truth's box, trimap +/-10 px at 1024. AIM-500 mean
     SAD: raw 26.8, feather 30.0, pymatting 26.0 (-3.2%, bar -10%), ViTMatte 23.7 (-11.8%, CI above 0; better than the
     raw mask on the hard-edge tercile too, -21.8%; alphamatting 50.5 -> 36.7; 0.45 s, 1.81 GB peak). Half the error is
     SAM2's mask outside the band, which no matting touches; inside the band ViTMatte -26%, pymatting -7%. pymatting
     refused 9 of 527 trimaps (no background or no foreground), so a ship needs a raw-mask fallback. **Shipped 2026-12-20**
     on the user's decision as `detect_objects(cutouts=true)` (`69862d8`), ViTMatte with the raw-mask fallback; parity
     `cutout_ship_parity.py` 39/40 identical, the 40th the designed fallback.
   - **1c. Segment everything, colour layers, SVG:** regions named by CLIP over crops or Florence-2's dense regions;
     flat-image colour layers; SVG via `vtracer` (MIT, not potrace: GPL). Lowest value per cost; after 1a-1b and only
     on the user's go. New module `masks.py` holds all three.
2. **Image diff** (`diff.py`): ORB/ECC alignment, then DINOv2 patch-feature distance — the model the probe already
   uses (loaded on demand), and deep features ignore the compression noise that killed the pixel-diff screen — then a
   caption of the changed regions (`caption(region=...)`). Test set before code: pairs with known edits (object added,
   removed, moved, recoloured, text changed) and **negative pairs that differ only by JPEG re-compression, resize,
   slight crop and brightness**, the failure that killed the pixel diff. Bar fixed before the run: changed-region
   recall and a false-change rate on the negative pairs (proposed <= 5%). Synthetic edits are fine for a screen; a
   real-edit set is the confirm.
   **Result (2026-12-19): FAIL.** VisionBench `diff_dinov2_screen.py` (rules `f9932f4`, result `2fd4501`; 120 new
   bases, 1,320 pairs): no arm met 5% false alarms on tune. The closest (distance > 0.60, 4+ patches) flagged 8-37% of
   unchanged pairs (crop worst at 36.5%; flat images 26.5%, photos 9.1%) and found 44-87% of edits; the pixel diff on the
   same pairs flagged 32-100%. Re-saves move a few patches as far as real edits do (median largest distance 0.79 vs
   0.84), the artifact-token behaviour of DINOv2 without registers. A retry would be a new screen, e.g.
   `dinov2-with-registers`. **Registers arm (same day, user's go): FAIL too** (`diff_dinov2reg_screen.py`, rules
   `a7cc422`, result `6fc7149`): closest arm 8-33% false alarms (crop 33%, flat images 25%), found 40-77%; registers
   lowered negatives' largest patch distance (0.79 -> 0.71) but positives' as well (0.84 -> 0.80). Deep whole-image
   patch features at a fixed grid do not separate re-saves, crops and re-samples from small edits here. Two feature
   models failed the same way: a further diff attempt needs a different kind of method, not a third backbone.
3. **Anatomy tool Stage 0** (the user's 2026-12-14 idea): whole-body MediaPipe pose — not hand crops, which landmarked
   only 17% of crops — on round 10's user-graded images, scored against the shipped defect probe. Defect-probe
   sensitivity (41.7%) may lift as a side effect; no probe retraining without a fresh set. MediaPipe sits in `.venv`
   outside `uv.lock`: sync with `--inexact` or it is deleted; shipping it means adding it to `pyproject.toml` with its
   licence (Apache-2.0) and a `MODEL_MEMORY_GB` entry.
   **Result (2026-12-19): STOP.** VisionBench `anatomy_pose_stage0.py` (rules `fc351cd`, result `939ba07`): MediaPipe
   pose (heavy) and hand landmarks on the whole image, features as robust z against 150 COCO person photos. The
   reference check half was flagged 9.1% (bar 10), and AUC on round 10 was 0.606 (CI 0.543 to 0.668), which passed
   narrowly. The probe-OR-pose test failed: sensitivity went 44.8 -> 49.4% (+4.5, CI 1.9 to 7.8; bar +8) and
   specificity 84.1 -> 81.4%. Pose was found on 84% of defective and clean images alike. Only forearm asymmetry stood out
   (0.713 on its 92 images); the finger ratios sat at 0.44-0.54. Out of fold, probe + pose scored 0.646 against the probe
   alone's 0.662. Whole-body landmarks miss the hand and face defects that make up 130 of round 10's 154.
4. **Depth** (MiDaS/DPT, Intel, MIT) after 1-3; needs a labelled set (iBims-1, NYU Depth v2 — licence-check each).
   **Result (2026-12-20): shipped as `estimate_depth` on Depth Anything V2 Small (`83da005`).** Stage 0 VisionBench
   `depth_stage0.py` (rules `51eea02`, result `46ca9c9`) on DIODE val (771, MIT; NYU and iBims state no licence): both
   models passed; pixel pairs ordered right DPT-Hybrid 89.7%, Depth Anything V2 Small 90.3% (+0.66, under the 3-point
   tie-break margin, so the rule chose DPT); the user switched to Depth Anything. Same 1.2 GB peak commit, 0.14 vs 0.53 GB
   held. **Round 47 (2026-12-21, result VisionBench `0e92702`): PASS.** Box ranking on 183 clear photo pairs (Gemini's
   blind labels, SAM 3 box check, the user's review): Depth Anything 96.2% (indoor 98.9, outdoor 93.2); DPT-Hybrid,
   added as a comparison arm, 97.3% (paired -1.1, CI -4.4 to +1.6). Two ties, so the user switched `estimate_depth` to
   DPT-Hybrid (parity 40/40, VisionBench `e87a077`); its figures are now the tool's reliability.
   Also shipped that day from 1b: `segment` (box 0.796 IoU, three clicks 0.718; one click failed; `defcc8e`).
5. Handwriting (TrOCR) and multilingual OCR stay blocked on test images and language tags, as already documented.

## 8. Track M — standing model intake on the accuracy gaps

For the rows with **no candidate in hand** (flat 6+ and charts, photo counts, VQA -13.0, OCR photos -8.4, artwork 17.9%),
the only lever that has ever worked is a better model in the slot. Standing process, monthly:

- **Stage 0 harness** (one VisionBench script, per approved X3): CPU speed, peak memory, answer format, the C0 literal
  controls, under an hour per candidate. Bars per slot as the approved plan sets them (VQA <= 8 s, <= 8.5 GB).
- **Watchlist, non-Chinese, licence checked first** (decision 6 for UI detectors): new LFM-VL releases (Liquid AI); Gemma successors (Google);
  Phi multimodal **with a CPU ONNX build**; Moondream with a CPU runtime; Molmo 2 on the OLMo base (Ai2, not its Qwen
  variants); SmolVLM (HF). Each candidate's base model is checked, not only its maker. For the PP-OCRv6 replacement:
  a docTR fine-tune (waits for the "good" bar) and Surya (heavy llama-server runtime, modified-OpenRAIL weights —
  benchmarking is fine as personal research; shipping is the user's call, D4).
- **UI-element detection** (screenshots 40.2% recall; a missing capability): a dedicated detector needs a model.
  Candidate to licence-check before any Stage 0: Ferret-UI (Apple; check which base LLM each release uses). ShowUI
  (NUS) and UGround-V1 (OSU) are fine-tunes of Qwen2-VL, a Chinese base, so they are out by default under the
  2026-10-21 rule (allowed only if every non-Chinese option fails the gate); verify the base of any newer release before
  listing it. OmniParser stays barred (AGPL). **Do the interim code-only step first:** measure
  `detect_objects("button" / "icon" / "text field")` with SAM 3 on the existing game-UI and app/web fixtures, to see
  how far the current stack goes and give a candidate a number to beat. A UI capability may also be better served by
  OCR boxes plus `classify_image` over crops than by a new detector; the measurement decides.
- **Error mining before any screen budget:** the 2026-12-16 run saved every reply (6.9 MB `.replies.jsonl`). Mine the
  misses per kind with DuckDB over the JSONL (not by reading it) — what `ocr` misses on artwork, what `query_image`
  misses on text questions — before spending a candidate's screen. Zero new compute; it tells intake what a candidate
  must beat, and may show that some misses are label or grader problems rather than model ones.

## 9. Order of work

Cheapest decisive step first; **stop for the user's go after each numbered step** (the sprint-pacing rule), and stop a
later step the moment an earlier result makes it moot. Model labels follow the standing split: running scripts and
reading results in this session; judgement (rules, interpreting) on Opus 5.5; mechanical code to a written spec on
Sonnet 5.5 in a new session with a handoff file, never a mid-session switch. Long or timed runs start only when the
user says they are away.

| # | Step | Model / session | Cost | Decides / ships |
| --- | --- | --- | --- | --- |
| 1 | `answer_confidence` confirm on round 34 (rules `d0d988f`) | Opus 5.5, this session | ~1-2 h CPU, existing images | `confirmed: true` + `status` (user's OK), and whether the recipe transfers to counts/detect |
| 2 | `crowd_range` row join + error mining of the run #5 replies (DuckDB) | Opus 5.5 | hours; zero model calls | regression or explained; what each gap's misses are |
| 3 | Track S step 1: profile `count_objects`, `caption`, `ocr` | Opus 5.5 | ~1 h CPU | which (if any) speed change is worth a screen |
| 4 | Track C items 2-3: detect top-box rule, `unread_regions`, `degraded_text` (rules, then code) | rules Opus 5.5; code Sonnet 5.5 + handoff | days; cached data | honesty fields and a detect status, or documented no-status |
| 5 | Track C item 1: LFM3 recorder, count separation screen, then calibrator on r33+r35 / test r40 | rules Opus 5.5; recorder Sonnet 5.5 + handoff | a CPU night for the re-asks | photo count status; flat waits on a fresh round |
| 6 | Track T step 2: `tables_grid.py` go/no-go on r44/r45 | rules Opus 5.5; module Sonnet 5.5 + handoff | days | spend a fresh table round, or stop |
| 7 | Track S steps 2-4 that the profile justified (skips, LFM2.5 encoder, OpenVINO EP) | Opus 5.5 rules; Sonnet 5.5 code | days | latency, each behind its bar |
| 8 | Track N 1a (mask export), then 2 (image diff) screen, then 3 (anatomy Stage 0) | Sonnet 5.5 + handoff for 1a; Opus 5.5 for test-set design | days each | new capabilities |
| 9 | Fresh rounds (D3, user's image budget): tables (if 6 passed), flat counts (for 5), real-edit diff (if 8 passed) | Opus 5.5 to build and score | the user's budget | what ships |
| 10 | Track M continuously (monthly intake; UI-detector baseline then licence checks; Surya user call) | Opus 5.5 | ~1 h per candidate | the next model swap |
| 11 | Phase-11 run #6 after the first ship from this plan | this session, overnight, when the user is away | overnight CPU | the new scoreboard |

## 10. Explicitly not in this plan

No prompt, tile, token or threshold screens on LFM2.5 or LFM3 (reading their token probabilities is not a prompt
change and is in scope); no restorers; no pixel-geometry zoning or chart-colour heuristics (geometry over OCR word
boxes, Track T, is a different thing and is gated); no small quantised general VLM swaps without Stage 0; no GPU; no
new Chinese-developed model families (continuing to use and tune shipped PP-OCRv6 and Grounding DINO is allowed, per
the user's 2026-12-02 decision); no fine-tunes or LoRAs until the suite is "good"; no image or crop handed back to the
caller (2026-12-16).

## 11. Verification rules

- Every measurement runs through VisionBench; nothing is scored by an ad-hoc script in this repo.
- Changes that only add a field or move work (Track C's recorders and fields, Track S's equivalence items, Track N's
  mask export) ship under the equivalence gate — existing answers byte-identical, <= 2% time elsewhere — with a replay
  fixture in `tests/` pinning the shipped result. Skips and runtime/numeric changes are output-changing and go through
  an accuracy bar fixed before the run (section 5).
- Accuracy changes confirm on a fresh round (D3) before "shipped" is claimed; a confidence `status` ships only after
  its test set passes the 95% / Wilson-floor-90 bar.
- `pytest tests -q` plus the touched tools' replay tests after every change, run only while no benchmark holds a model.
- A changed measured figure updates the tool description's opening, `manifest.json` and the README tiers (CLAUDE.md).
- Phase-11 run #6 only after the first ship from this plan, since run #5 is a seen set.

## 12. Decisions (the user, 2026-12-18)

All six answered as recommended:

1. **Start with the round 34 `answer_confidence` confirm.** Existing images, rules committed (`d0d988f`); a pass sets
   `confirmed: true` and turns on `status` (on the user's OK); a fail holds Track C items 1-2 until the cause is known.
2. **Flat-image counts get a probability only, no `status`, and no fresh flat round is budgeted yet.** Revisit after
   step 5: if the photo calibrator passes and flat counts separate on r35, a small fresh flat round becomes a confirm.
3. **Track T bars:** go/no-go on r45 at >= +10 points over shipped `aggressive` (>= 58% vs 48.3% right), partly ruled
   above 23.5%, no more false tables on r45's 108 negatives. Fresh-round bar: real tables right >= 70%, partly ruled
   >= 50%, negatives with a table <= 5%, rendered within 5 points of shipped, **with ship-if-better beneath it** (as
   round 45): a reader better than shipped but under the bar may ship as opt-in with its figures stated.
4. **Track S may make output-changing changes**, each behind an accuracy bar fixed before the run (no more than 0.5
   points down on the named cached sets, time saved reported), and only where the profile shows the stage is worth it.
   P2's cost stays as accepted. If no stage is above ~20% of a tool's time, Track S stops after the profile.
5. **Track N: mask export (1a) first**, then the image-diff test set and screen, then the anatomy Stage 0.
6. **UI-element detection: ShowUI and UGround-V1 stay excluded (Qwen2-VL base).** The current-stack baseline runs
   first; Ferret-UI is licence- and base-checked after it.
