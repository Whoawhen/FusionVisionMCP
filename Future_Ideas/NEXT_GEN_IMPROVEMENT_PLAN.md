# NEXT GEN improvement plan: the 2026-12-22 next-generation optimization audit

Status: **in progress: step 1 (R2) done 2026-12-22 (LFM2.5 and LFM3 shipped); step 2 (R4) rules approved; overnight batch 2026-12-22 run: R4 q8 FAILED, R3 Stage 0 STOP, R5 DROPPED, M-N6 GO and shipped 2026-12-23; R3 int4 memory screen rules drafted (0.6).** Section 0 is the review and
**supersedes everything below it** where they disagree. Sections 1-4 are the audit as written, kept for its reasoning;
factual errors in them are corrected in place and marked *(review)*.

## 0. Review and execution order (2026-12-22, Opus 5.5)

Every claim the plan rests on was checked against source, the B0 timing log, the Hugging Face repo at the pinned
revision, and CLAUDE.md. Three zero-compute checks were run during the review, so their steps begin from a known result.

### 0.1 Done during the review

- **R4 desk check: opens.** `LiquidAI/LFM2.5-VL-3B-ONNX` at `020f931` ships `vision_encoder.onnx` (fp32, 1.71 GB of
  data, the one shipped), `_fp16` (0.85 GB), `_q8` (0.50 GB) and `_q4` (0.27 GB). fp16 is 0.85 GB smaller and q8 1.2 GB
  smaller on disk, so R4 can clear the 0.5 GB memory bar on its own if resident memory follows the file size.
- **R6 token audit: material.** `tools/list` measured in-process (`register_all` on a bare `MCPServer`, no model loaded,
  torch not imported): **15 tools, 90,224 bytes, about 22,600 tokens** (chars / 4). Largest: `count_objects` 18.5 KB
  (about 4,600 tokens, 12.5 KB of it description), `query_image` 12.6 KB, `caption` 11.7 KB, `detect_objects` 8.4 KB,
  `ocr` 6.7 KB. Clients that defer tool schemas (Claude Code's tool search) pay less; clients that load every schema on
  connect (Cline) pay all of it.
- **R2's target is real.** B0 (`speed_b0_timing.jsonl`): LFM2.5-VL ONNX loaded **62 times, median 12.24 s, 745.6 s in
  all**; LFM3-VL ONNX 23 times, median 6.67 s, 154.7 s; SAM 3 45 times, 185.3 s. LFM2.5 reloads are the largest
  single time cost in the log. The S4 split (vision 1.4 + embeddings 1.3 + decoder 5.0 + processor 1.2 = 8.9 s) leaves
  about 3.3 s of the 12.2 s median unexplained. The Stage 0 probe should time that part too.
- **R3 support unknown.** No source found that confirms onnxruntime-genai's model builder supports LFM2
  (`Lfm2ForCausalLM`, with short-convolution layers) or that its multimodal processor supports LFM2-VL. Liquid's own
  ONNX exports come from Liquid's tooling, not the GenAI builder. R3 therefore starts with a desk check, not an export.

### 0.2 Errors in the audit (corrected below where they appear)

- **Moondream2 is not fallback-only.** `measure_framing` uses it by default for all three questions it asks
  (`MAIN_SUBJECT_QUESTION`, `BUSY_BACKGROUND_QUESTION`, the critique; `analysis.py:1220-1318`). Gate K3 swapped all
  three to LFM2.5-VL and every swap failed, and Chinese gate G6 (busy) also failed. **M-N2 is dropped.**
- **Grounding DINO has two more default consumers** than the audit lists: `spatial_relations`' locating step
  (`analysis.locate_related`, `backend_preference="grounding_dino"`) and the defect probe's hand and face crops
  (`inspection.py:277,395`). SAM 3 as a counter is a closed approach (CLAUDE.md: it "returns 0 for 'ball', 'rod'").
  **M-N4 is dropped.**
- **SAM 3 masks for `spatial_relations` were already tried and reverted** (2026-10-13: 54 of 106 pairs vs 88 for
  Grounding DINO + SAM2). The mask-export gate also chose SAM2 over SAM 3's own masks (84% vs 98% inside the box), and the
  user took that decision on 2026-12-19. The "92% contact / 84% containment" bars in M-N1 come from no record found. SAM2
  holds only 0.3 GB. **M-N1 is dropped.**
- **Florence-2's region-label consensus is opt-in** (`consensus=false`), not part of the default count. Florence-2's
  default consumers are flat-image detection and counting (`detection_policy.py:86`), `measure_framing`'s subject box,
  `dense_region_caption` and `process`. Moving `--caption-model florence2` into an extra saves nothing while those
  remain. **M-N5 is dropped.**
- **`caption(deep=true)` is already opt-in**, and B0 loaded LFM2.5-VL bf16 once. M-N3 option (a) is therefore moot;
  only (b) remains.
- **M-N7 misreads the table.** `MODEL_RESIDENT_GB` is what a model holds *between* calls, so the peak minus resident
  gap is already handed back after each call. M-N7 is re-framed below as a drift check on existing data.
- **ImageQuality** has no `check_image_quality` tool. It is `score_aesthetics`' `technical_quality` (MUSIQ,
  `analysis.py:501`).
- **R5's "0.5-2 s per call" is not measured.** B0 records only model-level events, with no decode span, and a PIL
  decode of an ordinary photo is usually well under 0.2 s. `MemoryManager.relieve_pressure` releases models only, so a
  pixel cache would need a hook of its own.
- **R1 needs more than the audit says.** (1) This is an editable install, so the fingerprint must include the
  package version, git HEAD and a dirty flag, not just model ids. Otherwise a source edit replays stale results.
  (2) Results that point at temp files (annotated images, `cutout_*.png`, `depth_*.png`, pruned at 24 h) must not be
  cached. (3) Results from a fallback path, or carrying a memory refusal or `skipped` note, must not be cached either:
  under memory pressure the same arguments can take a different path. (4) It must never be on for VisionBench, because
  it would silently replay results into gates and timing runs. (5) Its gain depends on how often a *byte-identical*
  `(image, tool, params)` call repeats in real use, and that rate has never been measured. "Chain 3-5 tools over one
  image" means different tools on the same image, which a result cache does not serve. R5 or the existing encode
  caches serve that.
- **Constraint line:** Chinese-developed models are a preference since 2026-12-20, not a bar (licence bars stay).
  "No heavy tuning of Grounding DINO / PP-OCRv6 (replacement-slated)" appears in neither CLAUDE.md nor memory. It is
  harmless, but unsourced.
- **Section 3's single harness (`nextgen_score.py`) is not needed.** Each step below uses the scripts the record
  already relies on: `model_memory.py`, `speed_b0_baseline.py`, the S1 40-reply parity check and B1's load parser.

### 0.3 Execution order

Pause for the user's go after each step (sprint pacing). Each step's rules are committed to VisionBench before its run.
The ship bar is unchanged: 5% faster or 0.5 GB smaller, and anything under it goes to the user.

1. **R2, build the ONNX sessions in parallel.** *(Opus 5.5, this session, or Sonnet 5.5 in a new session with a handoff;
   the change is small and well specified.)*
   - Stage 0 probe (about 15 min, no source edit): build the three LFM2.5 sessions and the processor serially and then
     on 4 threads, 5 times each in fresh processes. Report wall time, peak private bytes, and whether the threaded
     build actually overlaps (i.e. whether ORT releases the GIL during session init). Also time the unexplained 3.3 s.
   - Rule fixed before the run: go if the threaded load median is <= x0.85 of serial and the load peak is no higher
     than `MODEL_MEMORY_GB["LFM2.5-VL ONNX"]`. Otherwise stop.
   - On a go: implement it in `lfm_onnx.py`, then in `lfm3_onnx.py`. Run S1-style parity (40 replies byte-identical) and
     `model_memory.py`, and check that load errors still surface as the same exception types, which the fallback relies
     on: `OSError`, `ImportError`, `MemoryError`.
2. **R4, vision-encoder screen.** *(Opus 5.5 designs the rules and runs the screen in this session.)*
   - Arms: shipped fp32, fp16, q8 (and q4 only if q8 passes).
   - Measures: encode time, peak and resident memory (`model_memory.py`), caption key facts on the set the 2026-10-23
     LFM switch was gated on, VQA rounds 31+32.
   - `answer_confidence`: the calibrator was fitted on fp32-encoder features, so re-score round 34's confident-share
     accuracy too.
   - Bar fixed before the run: at most 0.5 points down on each accuracy measure (decision 4), resident at least
     0.5 GB lower, and the confident share still right at round 34's Wilson lower bound (91.4%) or better. Speed is
     reported, not gated: the encode runs once per image, about 1.35 s of an 11 s caption.
3. **R6: trim DROPPED by the user 2026-12-22 (usability over marginal speed); history cleanup only.** The reliability
   statements are what make the descriptions long, and they change what a caller does with an answer. Claude Code also
   defers MCP tool schemas (a session pays only for the tools it fetches), so the 22.6k is not a per-session cost
   there; Cline may load them all. Done instead: 7 changelog phrases ("since <date>", "before <date> it was ...")
   removed from `count_objects`, `ocr` and `query_image` parameter and tool descriptions; every measured figure and the
   date or round it was measured on kept.
4. **R3 desk check.** *(Opus 5.5, this session, about 30 min, no compute.)* Read onnxruntime-genai's
   `src/python/py/models/builder.py` architecture list and its multimodal processor list at the latest release. If
   LFM2 or LFM2-VL is missing, **close R3**: a hand port of the decode loop is not day-scale. If both are present, run
   the screen as written in R3, with its bar.
5. **R1 decision: DROPPED by the user 2026-12-22** on the repeat count in 0.4 (4 byte-identical repeats in 84 calls,
   3 of them deliberate re-checks after a code change, which a cache must not answer). *(Was: count repeats first,
   then build only if common, under the five conditions in 0.2.)*
6. **R5 Stage 0.** *(Opus 5.5, this session, about 20 min.)* Time `get_images` (decode and convert) on B0's image set
   and PDF pages. Drop R5 if the median is under 0.1 s or under 2% of the fastest tool's B0 median. If it survives:
   hand out copies of cached images (tools crop and convert, and `Image.info` carries PDF page numbers), and add a
   `relieve_pressure` hook for the cache.
7. **Memory track leftovers.**
   - **M-N3 (b): DROPPED by the user 2026-12-22.** A short idle timeout on `deep_captioner` would hand 6.6 GB back
     about 8 minutes sooner (the shared server runs `standard`, 10 min), at an 11.6 s reload per `deep` call more than
     the timeout apart. The memory watcher already releases idle models when memory is short (idle 2 min+ under 25%
     free RAM, 30 s+ under 4 GB, and on paging bursts), so the timer would act only when memory is plentiful.
   - **M-N6 desk check** *(Opus, 15 min)*: does rapidocr ship PP-OCRv6 recognisers for the non-English languages, and
     does VisionBench already have a non-English OCR set? With no set, stop: the no-new-images rule applies.
   - **M-N7 as a drift check** *(Opus, 30 min, existing data only)*: in B1's `speed_b1_loads.csv` and
     releases log, does a model's held private memory climb above `MODEL_RESIDENT_GB` across many calls? If not, close
     it.

### 0.4 Progress

- **Step 1, R2 Stage 0: GO** (2026-12-22, VisionBench `speed_r2_parallel_load.py`; rules `eabe398`, result `7bdf4fb`).
  - Load time: median 8.72 s serial vs 5.16 s threaded, **x0.59** (bar x0.85). The 5 runs per arm were tight
    (8.59-8.82 s and 5.13-5.24 s).
  - Overlap: 2.09. ORT does release the GIL during session init, and threaded wall time is now almost exactly the
    decoder's 5.1 s. Each task runs a little slower side by side (vision 1.3 -> 1.8 s, processor 1.2 -> 1.8 s).
  - Peak x1.1: 8.57 GB vs 8.50 serial, under the 8.7 limit but close to it.
  - The ~3.3 s left unexplained by the S4 split: `snapshot_download` costs 0.01 s, so it is not the hub. Imports
    cost 4.6 s, but only on the first load in a process. The serial warm-up, the first read of the files, took
    12.32 s, which is B0's 12.24 s median. So B0's reloads are mostly **cold file-cache reads**, and every timed
    run here read warm files.
  - Not measured: the threaded build on cold files. Its parallel reads should help there too, but that is not yet a
    number.
  - Next: implement in `lfm_onnx.py`, run the 40-reply parity, then `model_memory.py`, then LFM3.
- **Step 1, R2 for LFM2.5: SHIPPED** (2026-12-22).
  - Source: `LfmOnnxCaptioner(parallel_load=True)` is the default, and `parallel_load=False` keeps the serial build.
  - Parity (VisionBench `speed_r2_parity.py`, rules `4aa8fd8`): **40/40 replies byte-identical** against the shipped
    file at `8354e5a`. Load in that run: 12.23 s (old, first in its process) vs 5.83 s (new). Reply medians were 6.53
    and 6.24 s (not gated).
  - Memory (`model_memory.py --one`, load + one call): threaded +7.95 GiB peak working set vs +7.90 serial, commit
    +7.71 for both. By the table's x1.1 rule that is 8.8 vs 8.7, so `MODEL_MEMORY_GB["LFM2.5-VL ONNX"]` is now 8.8.
    The Stage 0 load-only figure (8.57) was under 8.7; the measurement with a call crosses a rounding step by 62 MB.
  - Tests: both paths build the same sessions, each with its own options, and a failed build raises
    `MemoryError` / `OSError` unwrapped.
  - Next: LFM3 (`lfm3_onnx.py`, two sessions, load median 6.67 s), the same probe and parity. Waits on the user's go.
- **Step 1, R2 for LFM3: SHIPPED** (2026-12-22). Step 1 is done.
  - Stage 0 (`speed_r2_lfm3_parallel_load.py`, rules `757aa2f`, result `148c429`): load **7.02 -> 3.64 s
    (x0.52)**, overlap 2.70.
  - The long pole is the tokenizer (3.5 s), not the decoder (2.3 s). The image processor slows from 0.29 to 2.75 s
    side by side, most likely import contention, but it finishes inside the tokenizer's time.
  - Load-only peak x1.1: 3.39 -> 4.18 GB (limit 4.5), commit +0.97 GB at load: the two session builds' temporary
    buffers now overlap.
  - Parity (`speed_r2_lfm3_parity.py`, rules `148c429`): run 1 scored **0/20 on a scoring bug.** `box_reply`
    returns its own wall-clock `seconds`, and the rule compared the whole reply. **Amendment, recorded after the run
    and before shipping** (`2679517`): compare every field except `seconds` (`answer`, `hit_token_cap`,
    `leaked_think`), as C1's parity compared `answer`. Re-scored from the saved replies with no new calls:
    **20/20 identical.**
  - Memory with a call (`model_memory.py --one`): threaded +4.15 GB peak working set vs serial +4.13. Both are 4.3 by
    the table's rule, so `MODEL_MEMORY_GB` stays 4.5 (M2's 20-call figure).
  - Tests: `tests/test_lfm3_onnx_load.py` (5 tests: same sessions with their own options and memory patterns off;
    `MemoryError` / `OSError` unwrapped on both paths).
  - Still not measured for either model: load from cold files, which is where B0's 12.2 s reloads come from.

- **Desk checks (2026-12-22, no compute).**
  - **R3 (step 4): OPENS for LFM2.5.**
    - onnxruntime-genai **v0.20.0** (2026-11-14; MIT; requires `onnxruntime>=1.32`, which we have; cp313
      win_amd64 wheel on PyPI) has `builders/lfm2_vl.py` and a C++ `lfm2_vl_image_processor`. Its tutorial covers
      LFM2.5-VL-3B by name.
    - The builder works from the Hugging Face checkpoint (our pinned bf16 `deep` revision). It writes vision +
      embeddings + decoder, with decoder precision `int4`/`int8`/`fp16`/`fp32`/`bf16`; the vision and embeddings stay
      unquantized.
    - No tiling, which matches our single 256-token image. Aspect ratios over 200:1 are rejected.
    - Not exact to shipped, so the screen is accuracy-gated, not a parity check:
      - Its sampler has no `min_p`, and ours uses temperature 0.1 / min_p 0.15 / repetition penalty 1.05.
      - Its resize can differ from Hugging Face's by one 32-px step. The tutorial says this was in 0.18; fixed later
        is unconfirmed.
      - Its int8 is not the export's q8.
    - The screen needs two arms: GenAI's own sampler, and GenAI's decoder step with our `pick_token` on its logits.
      The second keeps our decoding and gives `answer_confidence` its token probabilities.
    - LFM3-VL (`lfm3_vl.py`) is on `main` only, not in v0.20.0, so LFM3 waits for the next release.
  - **M-N7 (step 7): CLOSE.** Memory held after many calls stays under `MODEL_RESIDENT_GB`:
    - LFM2.5 ONNX 7.45 GB after M2's 40 varied calls (load 6.61; table 7.7), the same on the repeat arm.
    - LFM3 3.96 GB after 20 calls (table 4.0).
    - The server's release lines do not record a size, so longer-session drift cannot be read from existing logs. A
      one-line "released N GB" in `memory.py` would make it readable later. Not needed now.
  - **M-N6 (step 7): the premise was wrong, and the check is now worth a screen.**
    - rapidocr 3.9.2's PP-OCRv6 recognisers are all `multi_PP-OCRv6_rec_*`: **one multilingual model (18,708-
      character dictionary) for 52 languages**. That covers English, most Latin-script European languages (de, fr,
      es, it, nl, pt, pl, cs, sv, tr, vi, ...), Chinese (simplified and traditional) and Japanese.
    - `LangRec.EN` just routes to it. **So the shipped `ocr` is already reading with a multilingual model.** The
      "English-only" wording in `cli.py`'s `--ocr-languages` help and the `__init__` comment is wrong for v6. (The
      spaces rule in CLAUDE.md came from RapidOCR's older Chinese default.)
    - Not covered by v6: Korean, Arabic, Cyrillic, Greek, Devanagari, Thai, Tamil, Telugu. Those would still need
      EasyOCR, or v5's per-language models.
    - Test set: VisionBench `datasets/sourced_languages.json` labels 121 non-English images. 37 of them have line
      truth in `sourced_text_lines.json` (30 Latin, 3 Japanese, 1 each Cyrillic, Greek, Hangul).
    - A screen of PP-OCRv6 against EasyOCR on the 30 Latin + 3 Japanese items would decide whether `--ocr-languages`
      for v6-covered languages can stay on PP-OCRv6. That is small (33 images) but uses no new images.
    - Separate question: re-calibrating `structured_analysis`' gibberish check (0.20, EasyOCR's scores) to PP-OCRv6,
      which is EasyOCR's last default consumer.

- **R1 repeat count (2026-12-22, no compute): R1 DROPPED by the user.** The shared server's log records no tool
  arguments, but Claude Code's session transcripts record every call's input. All `mcp__fusionvision__*` calls in
  `~/.claude/projects/**/*.jsonl` (30 days kept, 2026-11-23 to 12-23; subagents included; Cline not covered), counted
  with duckdb: 84 tool calls (plus 12 `server_status`) in 14 sessions, 4 projects.
  - Byte-identical `(tool, input)` repeats: **4 of 84 (4.8%)**, all inside one session each. Three were re-checks
    after a code change (`count_objects` sample.jpg "petal" x3 after the ORT 1.32 move, `estimate_depth` after the
    depth switch, likely `count_objects` "house" on 11-27), exactly what a cache must not replay; one was a real
    re-send (OpenAdventure `detect_objects`, 6 min apart).
  - Same image, a different call: 14 of 84 (17%), served by the shipped encode caches (S2, S3) and by R5 if it survives,
    not by a result cache.
  - Reopen only on evidence of repetitive real use (an agent loop re-asking the same thing), or a Cline count.
- **Overnight batch 2026-12-22** (VisionBench `benchmarks/overnight_20261222.sh`, `193e782`; one job after another, each
  with its own log, a failure does not stop the next):
  1. M-N6 screen, `ocr_mn6_multilingual.py` (rules `e786e66`): PP-OCRv6 vs EasyOCR on 49 non-English images, GO / CLOSE
     within 2 points (the user's call) / FAIL.
  2. R3 Stage 0, `speed_r3_genai.py stage0` (rules `2402d59`): GenAI int8 (our sampler, its own) and int4 vs shipped;
     PASS at paired median <= x0.85 and peak not higher. Speed and memory only; accuracy rules come to the user first.
  3. R5 Stage 0, `speed_r5_decode_stage0.py` (rules `193e782`): `get_images` + RGB convert, B0's 20 images and the 31
     round-42 PDFs; DROP R5 if the B0 median repeat decode is under 0.1 s or under 2% of the fastest tool's B0 warm
     median (classify_image 0.29 s). A 2-image smoke run read 0.012 s, so a drop is likely.
  4. R4, `speed_r4_vision_encoder.py all` (rules `4e8e372`), about 9 h.

- **Overnight results (2026-12-23; VisionBench `8f2e0dc`).** M-N6 and R3 first lost their runs to cp1252 log files
  (EasyOCR's progress bar; a caption's "Ł"), with every call made; both re-ran unchanged at 05:31 with `PYTHONUTF8=1`
  in the driver (first runs kept in `results/overnight_20261222_run1/`).
  - **M-N6: GO.** On 44 covered images (1,573 truth lines), PP-OCRv6 reads 83.7% strict vs EasyOCR's 61.2%
    (**+22.5, CI +16.4 to +29.4**), accent-folded 85.1 vs 63.3, at 2.1 s vs 4.0 s median. Latin +20.9 (41 images),
    Japanese +43.8 (3 images, CI 0 to 66), sourced +27.5, rendered +12.6. Uncovered (Cyrillic, Greek, Hangul, report
    only): EasyOCR ahead, 56.3 vs 37.3, so those stay on EasyOCR. Next is the user's decision: route `--ocr-languages`
    sets PP-OCRv6 covers to it (EasyOCR kept for the rest and for `structured_analysis`' gibberish check).
  - **R3 Stage 0: STOP on every arm** (bar: paired median <= x0.85 and peak not higher). Shipped 6.58 s median per
    call, peak x1.1 8.74 GB. int8 with our sampler x1.061, 6.91 GB, 27/40 replies equal to shipped; int8 with GenAI's
    sampler x1.117, 6.90 GB, 9/40; **int4 with ours x0.874 (just over the bar), 5.52 GB (-3.2 GB)**, 5/40. GenAI is not
    faster here; its memory saving (int4 -3.2 GB peak) is real but was not this screen's question, and int4 changes
    most replies, so a memory-framed screen would need accuracy rules first (the user's call).
  - **R5 Stage 0: DROP R5.** Repeat decode + RGB convert, B0's 20 images: median 0.010 s (p90 0.021; 2.0 MP median),
    against a 0.1 s bar. PDFs (31, 694 pages): 0.055 s a call, 0.006 s a page.
  - **R4: q8 FAILED** (not CLOSE, so the override clause does not apply). Stage A: fp16 saved nothing (+0.04 GB held;
    ORT widens it back on CPU), q8 1.12 GB, q4 1.31 GB; encode 1.09 s fp32, 1.71 q8, 1.72 q4. Stage B, q8 vs fp32:
    key facts 71.4 vs 71.4 (matched -0.1), VQA 82.4 vs 82.8 (-0.3), confident answers 95.4% right (Wilson 91.5) all
    passed; **CHAIR-i +1.1 (13.2 vs 12.1%) and CHAIR-s +2.0 (24.7 vs 22.7%)** missed the +0.5 bar and its +1.0 CLOSE
    margin (91 vs 81 invented objects on 300 images; the rules set no CI there). q4 not run (needs q8 PASS or CLOSE).
    q8 would also have cost ~0.6 s per caption. fp32 stays.

- **M-N6 shipped 2026-12-23 on the user's decision.** A server whose `--ocr-languages` all fall in
  `constants.PPOCR_V6_LANGUAGES` (43 EasyOCR codes) reads `ocr` with `PPOCREngine(english_pipeline=False)`: PP-OCRv6's
  reading without the English-only passes (sharpened, LFM, CJK filter, tables). Ship parity VisionBench
  `ocr_mn6_ship_parity.py` (rules `63e4363`, result `fa84d4e`): shipped path 83.7% strict, the gate's own figure (6 images
  differ by a line from the column split, netting 0), all 44 routed right. Open follow-up: the gibberish check's
  EasyOCR threshold (not part of M-N6).
- **R3 int4 as a memory option: the user asked to pursue it (2026-12-23).** Rules in 0.6, for the user's review.

### 0.5 Step 2 (R4) rules: APPROVED 2026-12-22 (with the user's override clause), committed as VisionBench `speed_r4_vision_encoder.py` `4e8e372`

Script: VisionBench `speed_r4_vision_encoder.py`. These rules are copied into its docstring and committed before any
run.

**Arms.** The vision encoder is the only thing that changes. The decoder, embeddings, processor, prompts and seeds
stay as shipped.
- `fp32`: the shipped `onnx/vision_encoder.onnx`, re-run in the same script so every comparison is paired and current.
- `fp16`: `vision_encoder_fp16.onnx`.
- `q8`: `vision_encoder_q8.onnx`.
- `q4` runs only if `q8` passes stage B.

The harness swaps only `sessions["vision"]`, casting the pixels to the session's input type and the image tokens
back to float32 before the embed merge. The encode cache keeps keying on the float32 processor tensors (the Q3
rule). The swap's input and output types are checked at build time: an arm that cannot run as a drop-in is reported
and dropped.

**Stage A: memory and speed** (about 20 min, no accuracy). For each arm, a fresh process measured as
`model_memory.py` does: load plus one call. Report the peak (the table's x1.1 rule), resident memory after a gc, and
the median encode seconds over S1's 20 images.
- An arm goes on to stage B only if its **resident memory is at least 0.5 GB lower than `fp32`'s** (the ship bar).
- If no arm clears that, R4 closes after stage A.
- The disk sizes promise 0.85 GB (fp16) and 1.2 GB (q8), but resident memory is what counts.

**Stage B: accuracy** (overnight; about 2 h per arm, the fp32 arm included).
- *Captions.* The shipped caption on the 280 confirm images (`caption_default_lfm` confirm set, Step S scorer,
  cached OCR line), plus `coco_chair2`.
- *VQA and confidence.* Round 34, 916 questions, through `x1_vqa_confirm_r34.py`'s shipped `vqa_answers` path,
  graded strict v1.
  - Round 34 replaces 0.3's "rounds 31+32", because the calibrator was fitted on 31+32 and has never seen 34. That
    makes 34 the fair set for both the answers and their `answer_confidence`.

**Bar for each arm against `fp32`**, all of these, fixed before the run:
1. Caption key facts, raw and matched: at most 0.5 points lower (decision 4).
2. CHAIR-i and CHAIR-s on `coco_chair2`: at most 0.5 points higher.
3. VQA accuracy (strict v1, 916): at most 0.5 points lower.
4. `answer_confidence` at the shipped cut 0.933: confident answers right >= 95% with Wilson lower bound >= 90% (the
   X2 bar). Without that, the calibrator would need refitting, which is a fresh round.
5. Stage A's resident saving still at least 0.5 GB.

Paired bootstrap CIs are reported beside each difference. A 0.5-point bar on 916 questions sits inside the noise
(standard error about 1.2 points), so a pass means "no measurable loss", not "proven equal". Encode seconds are
reported, not gated: the encode runs once per image, about 1.35 s of an 11 s caption.

**Ship.** If more than one arm passes, the smallest resident memory ships. That decision is the user's. A ship also
needs a source parity run: the shipped wrapper with the chosen encoder must reproduce stage B's replies on 40 items.

**Cost.** Stage A about 20 min. Stage B about 6 h for fp32, fp16 and q8 (fewer arms if stage A drops some), so it is
an overnight run started only when the user is away.

**As approved, with additions:**
- *Override clause (the user's).* A result is **CLOSE** rather than FAIL when every missed bar misses by at most its
  margin: points bars at most 1.0, confidence right >= 94% with Wilson >= 89%, saving >= 0.4 GB. CLOSE goes to the
  user to decide.
- *Run order.* q4's stage B runs if q8 is PASS or CLOSE.
- *Data.* `coco_chair_images` was copied back from D: (600 files) for `coco_chair2`.

**Smoke test (2026-12-22, not a measurement).** All four encoders take float32 pixels and return float32
224x2048 image tokens, so each is a drop-in. Cosine similarity of the image tokens to fp32 on the banner:
- fp16 1.00000. ORT may be converting fp16 weights back to fp32 at load; if so it saves nothing, and stage A will
  show it.
- q8 0.99621.
- q4 0.93842, which may well fail on accuracy.

**Dropped:** M-N1, M-N2, M-N4, M-N5 (reasons in 0.2). Section 3's single harness is replaced by the per-step scripts.

### 0.6 R3 int4 as a low-memory option: DRAFT rules for the user's review (2026-12-23), nothing run

**Why.** R3 Stage 0 (`8f2e0dc`) found GenAI no faster, but its int4 decoder cut LFM2.5-VL's peak from 8.74 to 5.52 GB
(-3.2 GB) at x0.874 the time, and the user's machine is sometimes short of memory with a lot running. int4 changed 35 of
40 replies, so accuracy decides. **Ship shape if it passes:** an opt-in `--caption-runtime genai-int4` (the default
stays the shipped q8 export), since `caption`'s key-facts figure, `query_image`'s accuracy and the confidence
calibrator were all measured on the shipped runtime.

**Arms.**
- `int4`: the R3 int4 build (decoder int4, vision and embeddings fp32, from the checkpoint `deep` pins, `35a118d`),
  each token chosen by the shipped `pick_token` on GenAI's logits (R3's `int4_ours`), behind a VisionBench adapter
  with the shipped captioner's methods (`caption`, `answer`, `answer_with_probs`), so the shipped `caption` and
  `vqa_answers` code runs on it unchanged (prompts, OCR context, routing, seeds, token budgets).
- `int8`: the same on the R3 int8 build (peak 6.91 GB, -1.8 GB, 27/40 replies equal), **run only if `int4` fails**.
- Baseline: R4's `fp32` rows (`speed_r4_fp32_captions.jsonl`, `speed_r4_fp32_vqa.jsonl`, 2026-12-23), which are the
  shipped runtime on these exact items (R4's fp32 arm is the shipped vision encoder). Reused, not re-run; a 20-item
  re-run of shipped first checks they still reproduce (all 20 byte-identical, or the baseline is re-run in full).

**Stage A, memory and speed (one child process per arm, B0's 20 images, caption + first question each):** peak x1.1
(the table's rule) and resident after 40 calls. **Continue** only if peak is at least 1.5 GB and resident at least 1.0
GB below shipped's (8.74 / 7.63 GB). Paired median seconds reported; **stop** if slower than x1.15 shipped.

**Stage B, accuracy (R4's sets and scorers, verbatim):**
1. Caption key facts on the 280-image confirm set (`caption_default_lfm`), raw and at equal length: arm - shipped
   >= -0.5 points.
2. CHAIR-i and CHAIR-s on the 300 `coco_chair2` images: arm - shipped <= +0.5 points.
3. `query_image` accuracy on round 34's 916 questions: arm - shipped >= -0.5 points.
4. `answer_confidence` (the shipped calibrator, unchanged, on the arm's token probabilities): the confident share
   right >= 95% with Wilson lower bound >= 90%.
- **PASS:** all four. **CLOSE:** none missed by more than R4's margins (bars 1 and 3 >= -1.0, bar 2 <= +1.0, bar 4
  >= 94% / Wilson >= 89%); **CLOSE goes to the user** (the R4 override clause). **FAIL:** otherwise.
- Paired bootstrap CIs (5,000, seed 1) for bars 1 and 3, and **this time for bar 2 as well** (R4's CHAIR miss had none).

**Cost.** Adapter + script: about half a day (Opus 5.5, this session). Stage A ~15 min; stage B ~3.5 h per arm, so an
overnight run (int8 only if int4 fails, ~7 h then). A pass then needs the shipping work (a `GenAiCaptioner` beside
`LfmOnnxCaptioner`, the flag, `MODEL_MEMORY_GB` entries, `onnxruntime-genai` as an optional extra, its own parity on
40 replies) and, as a new dependency, the user's word on adding it.

Sources for the R3 check: [onnxruntime-genai model builder](https://www.mintlify.com/microsoft/onnxruntime-genai/guides/model-builder),
[Liquid AI ONNX docs](https://docs.liquid.ai/docs/inference/onnx).

---

*(Original audit follows.)* A read-only performance audit of the repo, written to find levers the
2026-12-16 speed plan and the 2026-12-18 plan's Track S did *not* already try, fail or decline. No source
code was modified. Every figure below comes from the files this audit read (B0/B1 results in
[archive/Speed_And_Memory_Plan.md](archive/Speed_And_Memory_Plan.md), Track S records in
[Improvement_Plan_2026-12-18.md](archive/Improvement_Plan_2026-12-18.md), `pyproject.toml`, `src/`).

## 1. Scoreboard delta: what is already done, failed or declined — and is NOT re-proposed here

The codebase is unusually well optimised already. From the record, verified in source this session:

**Already shipped (do not re-suggest):**
- Lazy, per-model imports and loading; torch kept off the connect path (`__init__.py` factory pattern; was 4.5 s warm / 14.1 s cold before).
- MCP Python SDK **v2.0.0** `MCPServer` (not FastMCP 3) — Streamable HTTP transport already built (`cli.py:188-212`), with the shared-server model.
- Per-model idle release + one shared `MemoryManager` with LRU eviction, paging monitor, budget/reserve caps (`memory.py`, `idle.py`).
- SAM 3 encode cache (S2) + bf16 (Q3: peak 6.4->3.3 GB), LFM2.5 encode cache (S3: repeat asks x0.59), LFM3 memory patterns off (M2: peak 5.4->4.5 GB), 12 threads (Q4), q8 decoders, IO binding + denormal flushing (S1), Moondream2 seeded.
- `pyvips[binary]` already a direct dependency; image input is file paths/URLs (no base64 round-trip in the tool schemas).
- `crowd_range` replay from cached rows is already Track S item 5.

**Failed or declined (do not re-run without something genuinely new):**
- OpenVINO EP: **failed** 2026-12-22 — `GroupQueryAttention` nodes stay on the CPU EP, 9 islands, x1.002. Full IR conversion was tied to an EP gain and not taken.
- S5 thread-overlap of inference stages: x0.96 (needs 0.90). M1 cost-aware eviction: no policy cut reloads 20%. Q2 Moondream bf16: no gain. Q1 `deep` on the current ONNX export: lost 2.5-3.8 key-facts points in every variant.
- Declined by the user: S4 saved-graph load (<=1.9 s of a 12 s reload for ~4 GB on C:), `no_arena`, LFM2.5 at 12 threads shipped but 12-vs-18 was level.
- **GPU inference is out by hardware** (RTX 5060 I/O MMU bugcheck); the server is CPU-by-default for every downstream user. Everything below is CPU-only.
- Gemma 4 E2B/E4B, Ferret-UI: closed on accuracy/licence. Ferret-UI is research-only and cannot ship in a public MIT tool.

**Verified-OK this session (listed suspicions that turned out NOT to be bottlenecks):**
- All tool handlers are plain sync `def`, but SDK v2 runs them via `anyio.to_thread.run_sync` inside `func_metadata.call_fn_with_arg_validation` (`mcp/server/mcpserver/tools/base.py:123-166`, `to_thread` present in `utilities/func_metadata.py`) — the event loop is not starved. No async refactor needed.
- No repeated base64 image traffic: `get_images` streams from paths/URLs (`images.py:134-159`).

**Why the proposals below are new:** every large lever in the record came from a model swap, a specialist, a cache, or a runtime change — and Track S closed 2026-12-22 saying "no open item left that the profile justifies" *within its own scope* (skip-work inside `count_objects`/`caption`/`ocr`). The proposals below sit outside that scope: cross-call result caching (never tried anywhere in the record), parallel *loading* (S5 tested inference overlap, not load; S4 tested a cached graph, not concurrent construction), a decoder runtime the OpenVINO failure does not cover (onnxruntime-genai), the fp16/q8 encoder availability check Track S item 3 left explicitly unchecked, a decode/preprocess LRU across tools (the record caches *encodes*, never decoded pixels), and the first-ever measurement of the protocol schema's token weight.

Standing constraints respected: CPU only; ship bar 5% faster or 0.5 GB smaller (or a user decision); equivalence vs accuracy-gated bar per change; no new images — VisionBench sets only; measurement goes through VisionBench at `C:\AI\Projects\VisionBench`, not a new harness in this repo; Chinese-developed models a preference, not a bar, since 2026-12-20 *(review)*; no heavy tuning of Grounding DINO / PP-OCRv6 (replacement-slated).

## 2. Proposals, ranked

### R1 — Cross-call, content-addressed tool-result cache (highest expected warm-latency win) — DROPPED 2026-12-22 (see 0.4)

- **Target bottleneck.** Every tool call re-runs the full pipeline even for an identical `(image, tool, params)` triple. B0's warm medians: `caption` 15.1 s, `count_objects` 38.6 s, `query_image(verify_presence)` 27.9 s. Agent sessions characteristically chain 3-5 tools over one image and repeat questions; the record caches *encodes* (S2/S3) but never *results*.
- **Technique.** A small disk-backed cache under `%LOCALAPPDATA%\FusionVisionMCP\results\` (SQLite, ~200 MB LRU cap), keyed `blake2b(image bytes) | tool | normalised params`. Only cache deterministic outputs: `caption`, `query_image`, `ocr`, `classify_image`, `score_aesthetics`, `detect_objects`, `count_objects` — every one is seeded/deterministic today (CAPTION_SEED, MOONDREAM_SEED, greedy decoders), which is what makes byte-exact replay valid. Store the JSON-safe result plus a model-config fingerprint (model ids + revisions + fallback state; on mismatch, don't serve). Add an `out_of_cache` note in the reply's timing metadata so callers can see a served hit.
- **Estimated gain.** Repeat call: model time -> ~0 (single-digit ms disk read). In a benchmark-style session (B0: 588 calls, many repeats of one image per tool variant) this is minutes vs hours; in agent use it removes the second ask of the same question entirely. No gain on first-seen images; no accuracy risk by construction on the deterministic set.
- **Complexity / risk / licence.** Half-day code + gate. stdlib only (`hashlib`, `sqlite3`). Risks: params must be normalised exactly (key on the validated args); disk growth (LRU cap, documented); stale answers on a model-revision change (the fingerprint covers this); nondeterministic paths excluded.
- **PoC wiring** (in the `finite` tool decorator, `tools/__init__.py:21-44`, so it applies to every tool with no per-tool edits):

```python
def finite(*a, **kw):
    key = result_cache.key(fn, *a, **kw)          # blake2b over image bytes + args + model fingerprint
    if (hit := result_cache.get(key)) is not None:
        return hit
    out = finite_json(fn(*a, **kw))
    result_cache.put(key, out)
    return out
```

  with `result_cache.py` owning the SQLite LRU, an off-by-default `--result-cache` flag for the first ship, and a `tests/test_result_cache.py` replay gate (hit, miss on changed bytes, miss on changed params, fingerprint-miss on changed revision).

### R2 — Build the ONNX sessions in parallel (cold/reload time, equivalence-safe)

- **Target bottleneck.** LFM2.5-VL ONNX reloads 12-16.7 s (median 12.2 s in B0; 89 loads in the shared server's log), LFM3 6.7 s. The S4 probe measured the serial parts: vision 1.4 s + embeddings 1.3 s + decoder 5.0 s + processor 1.2 s — I/O- and init-bound. S5's failure was *inference* overlap (CPU already saturated); S4's declined item was a *saved optimised graph*. Concurrent session construction has never been tried.
- **Technique.** In `lfm_onnx.py` / `lfm3_onnx.py`, create the three `InferenceSession`s and the processor in a 3-4 worker `ThreadPoolExecutor` (ORT session creation releases the GIL during file reads; the decoder is the long pole, so it starts first). Only construction overlaps; inference stays exactly as is.
- **Estimated gain.** Reload ~12 s -> ~6-7 s (decoder's 5 s plus the largest non-overlapped remainder). With B1's 421 s of reload time over seven weeks plus every memory-pressure reload, this halves the single largest hidden cost in the shared-server log. Outputs byte-identical; gates via the S1-style 40-reply equivalence check.
- **Complexity / risk / licence.** ~2-3 hours + gate. No new deps. Risk: construct per-session `SessionOptions` (not shared); the memory manager observes the same peak (M2 measured peak as model-level).
- **PoC:**

```python
with ThreadPoolExecutor(max_workers=4) as ex:
    decoder = ex.submit(_session, files["decoder"], threads)      # long pole first
    vision = ex.submit(_session, files["vision"], threads)
    embed = ex.submit(_session, files["embed"], threads)
    processor = ex.submit(_processor)
    # join in the order the code uses them; load errors surface as before
```

### R3 — onnxruntime-genai screen for the two LFM decoders (the one untested runtime)

- **Target bottleneck.** `caption`'s ~11 s is LFM2.5 ONNX decode, bound by memory bandwidth on the q8 decoder (Q4 found threads flat 12-24 — a runtime-kernel problem, not a thread-count problem). The per-token `session.run` loop in `lfm_onnx.py`/`lfm3_onnx.py` is hand-rolled; ORT-GenAI's decode loop is a C++ fused loop with GQA kernels and int4/q4+q8 support — precisely the kernel class the OpenVINO EP could not take. OpenVINO's failure does not cover this: it was the *EP route* (same graph, islands split); GenAI is a *different runner + export format* (its exporter emits fused GQA).
- **Technique.** Screen only, VisionBench `speed_r3_ortgenai.py`: export LFM2.5-VL-3B with `onnxruntime-genai`'s `model_builder` (q4+q8 and q8 decoder variants, fp16 encoder), time 20 S1-set captions + answers, peak via `model_memory.py`, answers scored on round 31/32 cached sets. Bar fixed before the run, per decision 4 of the 2026-12-18 plan: median x0.85 or better, peak not higher, accuracy within 0.5 points. Drop without regret if the export or the speed fails.
- **Estimated gain.** Unknown until the screen; if the fused loop lands near its published CPU numbers, `caption` 12 s -> 5-7 s and `query_image` 4.9 s -> ~2.5 s, compounding into `check_consistency`, `lfm_read`, `lfm_check` and `verify_presence`. The largest single-model lever left, and the only untried one on the most-used model.
- **Complexity / risk / licence.** Day-scale (export + decode-loop rewrite in `lfm_onnx.py` only if the screen passes; LFM3 second). MIT (onnxruntime-genai, Microsoft, Western supply chain). Risks: Liquid's export is transformers.js-shaped, so GenAI's builder may need the HF checkpoint rather than the ONNX repo (fine — the bf16 checkpoint at the pinned revision already backs the `deep` path); `answer_confidence` was fitted on fp32-encoder logits, so the encoder must stay fp32 or the calibrator re-check runs (Track S item 3's rule).
- **PoC screen harness sketch** (VisionBench side, not this repo):

```python
# speed_r3_ortgenai.py — arms: shipped ORT sessions vs GenAI OgaModel, same images, interleaved
for img in s1_images:
    t0 = perf(); out_genai = genai.generate(img, prompt, seed=CAPTION_SEED); t1 = perf()
    out_ort = shipped_captioner.caption(img)                    # frozen arm
    rows.append(arm="genai", secs=t1-t0, reply=out_genai, peak=peak_private_bytes())
# report: median paired ratio, peak GB, key-facts diff on round 31/32 labels — no bar moved after
```

### R4 — LFM2.5 fp16/q8 vision-encoder availability check, then screen (Track S item 3, still open)

- **Target bottleneck.** The LFM2.5 vision encoder is the last fp32 piece (`constants.py:307-311`, `CAPTION_ONNX_FILES`: `vision_encoder.onnx` fp32). Track S item 3 conditioned any screen on "if the transformers.js export at the pinned revision ships a q8/q4 encoder" and explicitly left the repo's file list unchecked.
- **Technique.** Desk check first (zero compute): `HfApi().list_repo_files("LiquidAI/LFM2.5-VL-3B-ONNX", revision="020f9311…")`. If an fp16/q8 encoder exists, screen it on the S1 set (encode-cache key taken from the fp32 pixels, the Q3 fix), accuracy bar <= 0.5 points on round 31/32 cached answers, `answer_confidence` calibrator re-checked. If only fp32 ships, close the item for good.
- **Estimated gain.** B0/S3: the encoder is ~1.35 s per image, run once per image (S3); fp16 could halve that and shave resident memory (the encoder weights sit inside the 8.7 GB peak). Modest speed, real memory — possibly the 0.5 GB that lets LFM2.5 and SAM 3 coexist more comfortably.
- **Complexity / risk / licence.** Desk check minutes; screen half a day. Same licence/pin as today.
- **PoC:**

```python
from huggingface_hub import HfApi
files = HfApi().list_repo_files("LiquidAI/LFM2.5-VL-3B-ONNX", revision="020f9311343b8f3c6d9789b4dd300e749ec52cd1")
print([f for f in files if "vision" in f.lower() or "encoder" in f.lower()])
```

### R5 — Decoded-image LRU shared across tools (decode + preprocess once per image)

- **Target bottleneck.** A single agent turn calls 3-5 tools on the same image; each `get_images` re-opens and re-decodes it (`images.py:134-159`), and each model preprocesses independently. The record caches *model encodes* (S2/S3) but never the decoded pixels. Small per call on small fixtures, but on multi-MB photos and PDF pages (72 dpi renders of A3 pages) it is 0.5-2 s a call.
- **Technique.** A process-wide LRU (e.g. 4 entries, ~500 MB admission budget checked against `MemoryManager.status`) keyed `(resolved path | URL, size, mtime)` holding the decoded RGB NumPy array; `get_images` consults it first. Size-bounded and disabled under memory pressure — the manager's existing `relieve_pressure` hook can evict it.
- **Estimated gain.** ~0.3-2 s off every tool call after the first on the same image in a session; nothing on first calls. Equivalence change if the decode is byte-identical (PIL from the same bytes is); gate with the 40-reply check.
- **Complexity / risk / licence.** ~2 hours + gate. Risk: memory budget — it must participate in the manager's accounting so it cannot push a model out; PDFs render per-call and stay uncached initially.
- **PoC:**

```python
class ImageLRU:
    def __init__(self): self._d = OrderedDict(); self._size = 0; self.budget = 500_000_000
    def get(self, key):
        if (a := self._d.get(key)) is not None: self._d.move_to_end(key)
        return a
    def put(self, key, arr):
        if memory.free_gb() < RESERVE: return                 # never admit under pressure
        while self._size + arr.nbytes > self.budget and self._d:
            self._size -= self._d.popitem(last=False)[1].nbytes
        self._d[key] = arr; self._size += arr.nbytes
```

### R6 — MCP schema token audit: measure first, trim only with the user's word — trim DROPPED 2026-12-22, history cleanup done (see 0.3)

- **Target bottleneck.** Twelve tool docstrings are assertion-first by design (Tool_Assertions; the record says descriptions drive caller accuracy), but nobody has ever measured what `tools/list` costs a client's context window. `tools/*.py` is ~128 KB of source, docstrings included.
- **Technique.** A VisionBench-side script: start the server over stdio, call `tools/list`, serialise the JSON, count tokens (chars/4 as the floor, `tiktoken` if added) per tool and per parameter. Report the table. Only then, if material (>5 k tokens), propose moving the longest *worked examples* out of descriptions into a resource — the reliability statements stay. That is the user's call; the descriptions are load-bearing.
- **Estimated gain.** Measurement now; potential context savings per client connect, and a baseline number for every future schema change. Low risk: nothing changes until the audit is read.
- **PoC:**

```python
async with stdio_client(server_params) as (r, w):
    async with Client(r, w) as c:
        tools = (await c.list_tools()).tools
        for t in tools:
            n = len(json.dumps(t.model_dump(), separators=(",", ":")))
            print(f"{t.name:24s} {n:7d} bytes  ~{n//4} tokens")
```

### R7 — Not proposed (and why), so the next audit does not re-litigate them

orjson/msgspec result serialisation (results are small; not on any hot path), sync-to-async handler rewrite (SDK already thread-pools), Rust/C++ preprocessing extensions (pyvips already native; PIL ops are <5% of any B0 median), speculative tiered pre-filter routing (the routing regex already failed Gate V9, and every screen in the record says the small models are the answer-quality bottleneck, not a speed lever), `multiprocessing.shared_memory` sidecar daemons (streamable HTTP already gives one shared process; a second IPC layer adds failure modes the memory manager would have to own), content-hash caching *inside* the encode caches (already digest-keyed, S2/S3), and any GPU/OpenVINO/NPU route (hardware- or kernel-ruled out above).

## 2b. Memory & model-count reduction track (added 2026-12-22, same audit)

Eighteen model slots (plus the shared `MemoryManager`) live in `AppContext` (`protocols.py:258-306`), every one commented with its consumers — the mapping below was checked against those comments this session. Every figure below is from
`constants.py:597-641` (`MODEL_MEMORY_GB` peak / `MODEL_RESIDENT_GB` held), read this session. The point of
this track: the fastest way to manage memory is to not load the model at all — every candidate here is
either a **removal candidate** (its consumers are covered by another loaded model, gated on accuracy) or a
**resident-shrink** (memory handed back without changing outputs). All accuracy-gated screens go through
VisionBench; none touches Grounding DINO tuning (it is replacement-slated, so *replacing* it is in scope,
*retuning it* is not).

### Current model inventory (peak GB / resident GB after load, and its consumers)

| Model | Peak/held | Consumers (from `tools/` + `__init__.py` factories) | Status |
| --- | --- | --- | --- |
| LFM2.5-VL ONNX | 8.7 / 7.7 | `caption`, `query_image` (one shared proxy) | default, keep |
| LFM2.5-VL (HF bf16) | 7.0 / 6.6 | `caption(deep=true)` only | **removal candidate M-N3** |
| Moondream2 | 5.0 / 4.1 | `measure_framing` by default (subject, busy, critique) *(review)*; `--vqa-model moondream` and LFM fallbacks | keep (M-N2 dropped) |
| LFM3-VL ONNX | 4.5 / 4.0 | `count_objects` box count | keep (C1) |
| SAM 3 | 3.8 / 2.4 | `detect_objects` photos, `batch "detect"` | keep |
| Florence-2 | 2.9 / 2.3 | flat-image detect and count, `measure_framing` subject box, `dense_region_caption`, `process`, caption fallback; opt-in `consensus` *(review)* | keep (M-N5 dropped) |
| Aesthetic (CLIP) | 2.0 / 1.9 | `score_aesthetics`, `measure_framing`, `classify_image`, caption's `Image type:` line, defect-probe fallback | keep (five consumers) |
| Grounding DINO | 2.1 / 0.8 | `count_objects` photo boxes, `spatial_relations` locating, defect-probe hand/face crops, SAM 3 fallback *(review)* | keep (M-N4 dropped) |
| EasyOCR | 1.7 / held | `structured_analysis` gibberish check; `ocr` when non-English | **replacement candidate M-N6** |
| SAM2 | 1.5 / 0.3 | `spatial_relations` masks, `masks=true`, cutouts, `segment` | keep (M-N1 dropped) |
| DINOv2 | 1.4 / 1.3 | defect probe backbone | keep |
| DPT-Hybrid | 1.4 / 0.6 | `estimate_depth` | keep (lazy, idle-released) |
| Table Transformer | 1.2 / (held) | `ocr(tables=true)` | keep (lazy) |
| ViTMatte | 1.0 / 0.2 | `detect_objects(cutouts=true)` | keep (lazy) |
| Heron | 0.9 / 0.4 | `ocr(tables="aggressive")` | keep (lazy) |
| PP-OCRv6 | 0.5 / held | `ocr` default | keep |
| ImageQuality | 0.2 / held | `score_aesthetics`' `technical_quality` (MUSIQ) *(review)* | keep |

Worst-case if a session touches everything: **~44 GB of peaks**. Realistic shared-server sessions sit far
lower because of lazy loading and eviction, but the removal candidates below cut the *ceiling* and the
*install footprint* without touching the default hot path.

### M-N1 — Merge SAM2's consumers into SAM 3 — **DROPPED in review** (tried and reverted 2026-10-13; SAM2 chosen at the mask gate 2026-12-19)

- **Target.** `spatial_relations` masks and `detect_objects(cutouts)` masks come from SAM2 (`sam2.py`,
  1.5 GB peak) while `detect_objects` on photos already runs SAM 3 (3.8 GB peak, bf16). A session that
  detects then measures relations loads two mask models.
- **Technique.** Screen (VisionBench, accuracy-gated): run `spatial_relations`' contact/gap/containment
  suite with SAM 3 masks instead of SAM2 masks. Bar fixed before the run: contact accuracy within 1
  point of the 92% figure, containment within 1 point of 84%, else drop. SAM 3 masks for cutouts feed
  ViTMatte unchanged — same mask shape.
- **Gain.** −1.5 GB peak / −0.3 GB resident in detect-then-measure sessions, one fewer weights download,
  one fewer wrapper to maintain. Speed: unchanged or better (SAM 3's encode cache S2 already helps).
- **Risk.** SAM 2 may simply segment better for measurement — that is exactly what the gate decides.
  Licence: both Meta, MIT/Apache, no supply-chain change.

### M-N2 — Retire Moondream2 — **DROPPED in review** (`measure_framing`'s default model; K3 and G6 swaps failed)

- **Target.** Moondream is now a *fallback only*: `--vqa-model moondream` and the old caption path
  (`vqa.py:174,185`). Default `query_image` and `caption` answers come from the LFM ONNX proxy. Lazy
  loading means default users never pay it — but every code path, pin (`DEFAULT_MOONDREAM_REVISION`,
  transformers-5 workaround), and 5 GB download stays alive for an option the record says nobody uses.
- **Technique.** Two-stage: (1) move Moondream behind an opt-in extra
  (`pip install fusion-vision-mcp[moondream]`), so the default install and `--help` no longer advertise
  it; (2) after a release with no usage reports, delete `moondream.py`, the `vqa` slot's factory, and the
  revision pin. The `measure_framing` critique path and any other consumer must be re-pointed or
  re-gated first — grep for `Moondream` consumers in `tools/` before stage 2.
- **Gain.** −5 GB download, one wrapper + its transformers-version workaround deleted, `AppContext`
  loses a slot. Zero speed change for default users (it never loaded).
- **Risk.** Behaviour change for anyone who explicitly passes `--vqa-model moondream`; that is the
  user's decision to make, and stage 1 keeps them working.


### M-N3 — `caption(deep=true)`: second copy of the same weights, one user decision — DROPPED 2026-12-22 (see 0.3)

- **Target.** `deep_captioner` is LFM2.5-VL-3B **as a HF bf16 checkpoint** (7.0 GB peak, 6.6 resident) while `captioner`/`answerer` already hold the same model as ONNX (8.7 peak, 7.7 resident). A `deep` call in a default session holds *two copies* of LFM2.5-VL: ~14.3 GB combined peak. Q1 already tried `deep` on the current ONNX export and lost 2.5-3.8 key-facts points in every variant — so sharing the ONNX model is closed on accuracy, and that is respected.
- **Technique (options, not a decision):** (a) default `deep` to *off*, documented as a heavy option that loads its own copy; (b) auto-release the HF copy immediately after the deep caption (idle timeout of minutes, not never) so it never lingers with a later LFM ONNX reload; (c) drop `deep` entirely if usage shows nobody calls it. The MemoryManager already supports (b) — one default-value change in `app_lifespan` for the `deep_captioner` proxy only.
- **Gain.** (b) alone hands back 6.6 GB resident seconds after a deep caption instead of holding it to the idle timer — the biggest single resident win available with no accuracy change at all.
- **Risk.** (a)/(c) change behaviour; (b) changes nothing observable except faster memory recovery. All three are the user's call.

### M-N4 — Replace Grounding DINO — **DROPPED in review** (four consumers, not two; SAM 3 as a counter is closed)

- **Target.** Grounding DINO (2.1 peak / 0.8 resident) backs `count_objects` boxes and `detect_objects`'s non-photo fallback. It is the only remaining torch-native open-vocab detector, and the standing rule says it is replacement-slated — so the screen is legitimate: can SAM 3 (already loaded, 3.8 peak, shared with detect) provide the boxes for counts, with the LFM3 box counter (already loaded, C1) doing the check it already does?
- **Technique.** VisionBench accuracy-gated screen on the count sets: `count_objects` with SAM 3 boxes vs Grounding DINO boxes, exact-count rate for 1/2/3 plus crowd ranges, bar fixed before the run (within 1 point of the current exact rates, else drop). The `detect_objects` non-photo fallback keeps Grounding DINO unless the same screen passes there too.
- **Gain.** −2.1 GB peak / −0.8 GB resident in count-heavy sessions, and the transformers `<5.23` pin's hardest consumer (its `generate_masks_with_special_tokens…` monkeypatch, per `pyproject.toml`) moves one step closer to deletable.
- **Risk.** SAM 3 grounding by name may be weaker on the flat/count classes — the gate decides. If it fails, Grounding DINO stays and the pin comment stays.

### M-N5 — Florence-2 role shrink — **DROPPED in review** (consensus is opt-in; the default consumers remain)

- **Target.** Florence-2 (2.9 / 2.3) is still load-bearing: the `--caption-model florence2` option, `count_objects`' region-label consensus (`detection.py:614`), and `dense_region_caption`'s region work. Unlike Moondream it is a *default-path* model in detection, so it cannot be dropped wholesale — but each consumer is individually screenable against models already loaded.
- **Technique.** In order of confidence: (1) the `--caption-model florence2` option goes behind the same opt-in extra as Moondream (M-N2) — pure packaging, no accuracy question; (2) screen `_region_label_consensus` against CLIP zero-shot (already loaded, five consumers) — Gate V9-style, bar fixed before the run; (3) `dense_region_caption` stays on Florence-2 unless a later screen says otherwise. If (2) passes, Florence-2 leaves the *default* count path entirely.
- **Gain.** Packaging first, then up to −2.9 GB peak for sessions that only counted; no forced removal.
- **Risk.** (2) is accuracy-gated and drops without regret if the bar is missed.

### M-N6 — EasyOCR → PP-OCRv6 multilingual screen (drop 1.7 GB and the easyocr dependency)

- **Target.** EasyOCR (1.7 peak) survives only as `structured_analysis`' gibberish-check scorer (threshold calibrated to its scores) and as `ocr` for non-English languages. PP-OCRv6 via rapidocr is the `ocr` engine at 0.5 GB — a 3.4x lighter model already loaded.
- **Technique.** Desk check first: does rapidocr >= 3.9 expose PP-OCRv6 recognisers for the languages `--ocr-languages` accepts (the shipped one is English-only per `ppocr_engine.py`)? If yes, screen non-English `ocr` on the existing language sets, bar fixed before the run. Separately, re-calibrate the gibberish threshold against PP-OCRv6 scores and check the 0.20-calibrated check still separates gibberish from real text — if it does, EasyOCR's last always-English consumer goes.
- **Gain.** −1.7 GB peak whenever `structured_analysis` or non-English `ocr` runs, plus the easyocr dependency (and its opencv pin pressure) out of `pyproject.toml`.
- **Risk.** Non-English accuracy and the gibberish calibration are the two gates; both drop without regret on a miss. Licence: PaddleOCR/Apache-2.0 — already the `ocr` engine, no supply-chain change.

### M-N7 — Post-call buffer release — **re-framed in review** as a drift check (resident is already the between-calls figure; see 0.3 step 7)

- **Target.** The gap between peak and resident in `constants.py:597-641` is memory a call allocates and then keeps until eviction: LFM ONNX 1.0 GB, SAM 3 1.4 GB, Florence-2 0.6 GB. M2 already turned LFM3's ORT memory patterns off to stop resident growth (5.4 → 4.5); the same discipline has never been applied to the other ORT models' *call* buffers (IOBinding outputs, decoder KV scratch) or the torch wrappers' cached activations.
- **Technique.** A `release_call_buffers()` protocol method on the model wrappers, invoked by the memory manager after each call returns (where `record` already runs): drop IOBinding output references, `del` the KV scratch arrays, free per-call activation caches. Measure with `model_memory.py` before/after on 10-call runs; ship only the models where resident measurably drops with byte-identical outputs (the 40-reply equivalence check).
- **Gain.** Order of 0.5-1.5 GB resident per heavy model in long sessions — the difference between LFM ONNX + SAM 3 coexisting (7.7 + 2.4 today) and the watcher evicting one of them.
- **Risk.** If ORT reuses those buffers, releasing them just reallocates next call — the measurement decides per model; a model with no measured drop ships nothing.

### How this track fits the rest of the plan

- **Order of operations.** M-N7 (no accuracy risk, pure measurement) and M-N2 stage 1 (packaging) can go
  first; M-N1/M-N4/M-N6 are one VisionBench screen each; M-N3 needs the user's decision; M-N5 is staged.
- **Interaction with R1/R5.** R1's result cache makes fewer *calls*, which also means fewer call-buffer
  peaks — M-N7 and R1 compound. R5's decoded-image LRU adds memory (~0.1-0.2 GB at 20 VGA images) and
  should be sized after M-N7's resident figures are re-measured, not before.
- **Ship bar unchanged.** Any memory-track change still ships only with a VisionBench speed+accuracy run
  (≥5% or ≥0.5 GB for the memory items, measured with `model_memory.py`) and the 40-reply equivalence
  check where outputs could shift.
- **Explicitly not proposed in this track:** lowering `MEMORY_WATCH_CRITICAL_GB` (the current 4/6 GB
  thresholds are calibrated, and eviction already exists); swapping any keep-listed model for a smaller
  quant of itself (R4's desk check already covers the one candidate, the LFM encoder); a model server /
  sidecar process (already ruled out, `Shared server` note); trimming the four specialists (Table
  Transformer, ViTMatte, DPT, Heron) — all lazy and idle-released, they cost nothing until used and
  each has exactly one consumer.

## 3. Benchmark harness spec (extends VisionBench — no new harness in this repo)

Per the standing rule, this lands as a VisionBench script at `C:\AI\Projects\VisionBench`, shaped on the B0 harness (fresh stdio server per tool, real MCP wire, interleaved arms, `--force` only with the timing-hygiene rule). One command:

```
uv run python benchmarks/nextgen_score.py --set stratified_probe_items --arms old,new --report results/nextgen_<date>.json
```



Recording, per tool variant x image:
1. **Cold start** — process spawn to first reply, plus the S4-style split (session create / processor / first inference), on a fresh server per arm.
2. **Warm latency** — p50 and p95 wall time over >=20 calls (B0's set), plus per-stage spans from the existing `timed(stage)` hook; cache hits reported separately (R1 makes the hit/miss split a first-class column).
3. **Peak RSS / private bytes** — per call and per model, `model_memory.py`'s method; working set after `trim_working_set`, resident between calls.
4. **Reload seconds** — total model reload time over the run (B1's parser), the number the shared server's log says matters most.
5. **MCP schema token count** — R6's `tools/list` measurement, appended to the same report so schema bloat is scored with everything else.
6. **Correctness columns** — byte-identical count vs the frozen old arm (equivalence changes), or the pre-fixed accuracy bars (output-changing changes). The 5%/0.5 GB ship bar and the "under the bar goes to the user" rule apply unchanged.

## 4. Execution roadmap

**Quick wins (<1 hour, no model calls):**
1. R4 desk check — list the ONNX repo's encoder files (closes or opens Track S item 3 honestly).
2. R6 token audit — measure and report `tools/list` cost; no changes.
3. Decide R1's cache-on-by-default question (the only behavioural choice in this plan).

**High-leverage refactors (half-day each, all gated):**
4. R2 parallel session construction — equivalence gate, biggest reload-time cut.
5. R1 result cache behind an off-by-default flag — replay gate, then the user decides the default.
6. R5 decoded-image LRU — equivalence gate, wired into the memory manager's pressure hooks.

**Moonshots (screen first, drop without regret):**
7. R3 onnxruntime-genai runner for LFM2.5 (then LFM3) — accuracy bar fixed before the run; the one untried runtime for the most-used model, and the only path left that could move `caption` from ~12 s to ~5 s on CPU.
8. R4's encoder screen, only if the desk check finds an fp16/q8 encoder at the pinned revision.

**Memory & model-count track (section 2b):**
9. M-N7 post-call buffer release + M-N2 stage 1 (Moondream behind an opt-in extra) — no accuracy risk, measure-only.
10. M-N1 (SAM 3 replaces SAM 2 masks), M-N4 (SAM 3 replaces Grounding DINO boxes), M-N6 (PP-OCRv6 multilingual replaces EasyOCR) — one accuracy-gated VisionBench screen each, bar fixed before the run.
11. M-N3 deep-caption release policy and M-N5 Florence-2 role shrink — the user's decisions, staged.

Nothing here touches Grounding DINO or PP-OCRv6 beyond their existing roles, adds no dependency with a non-permissive licence, and every measurement route goes through VisionBench on existing sets. The memory-track items keep the same ship bar: ≥0.5 GB measured with `model_memory.py`, or they do not ship.
