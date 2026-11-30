# Frontier Capability Gaps — Master Orchestration Plan

> **Status:** Live orchestration plan (created 2026-11-27; zero `src/` edits until VisionBench gates pass).
> **Targets:** The four remaining `🔻` rows on [frontier_capability_gaps.md](frontier_capability_gaps.md).
> **Child plans:**
> - [`query_image`](Query_Image_Improvement_Plan_3.md) — [Query_Image_Improvement_Plan_3.md](Query_Image_Improvement_Plan_3.md)
> - [`ocr`, TextVQA photos](OCR_TextVQA_Improvement_Plan_2.md) — [OCR_TextVQA_Improvement_Plan_2.md](OCR_TextVQA_Improvement_Plan_2.md)
> - [`ocr`, real blur](OCR_Blur_Improvement_Plan_2.md) — [OCR_Blur_Improvement_Plan_2.md](OCR_Blur_Improvement_Plan_2.md)
> - [`count_objects`](Counting_Improvement_Plan_3.md) — [Counting_Improvement_Plan_3.md](Counting_Improvement_Plan_3.md)
> **Evaluation repo:** `C:\AI\Projects\VisionBench` (per [10-visionbench-testing.md](../.clinerules/10-visionbench-testing.md) — zero benchmark scripts in this repo)

---

## 1. The Four Confirmed `🔻` Targets

Every other active row on [frontier_capability_gaps.md](frontier_capability_gaps.md) is at `⭐ beats`, `✅ par`, or `≈ near par`. These four rows are the scope of this program:

| Row | Shipped Stack Today | Now | Frontier Reference | Basis | Gap | Child Plan |
| --- | --- | --- | --- | --- | --- | --- |
| `query_image` | `LFM2.5-VL-3B-ONNX` (256 img tokens) + OCR prefix/excerpts (`VQA_TEXT_QUESTION`) + yes/no `presence_check` | **84.6%** (grader v2, 240 round 29 questions; round 32 `79.3%`, round 34 `83.3%`) | **Sonnet 5.5: 91.3%** | **M** | **🔻 −6.7** | [Query_Image_Improvement_Plan_3.md](Query_Image_Improvement_Plan_3.md) |
| `ocr`, TextVQA photos | `PP-OCRv6` English (`0.4` det / `0.75` rec) + `UnsharpMask` pass + `LFM2.5-VL-3B-ONNX` (`lfm_read`, skipped when PP-OCR is empty) | **68.5%** answer text found (`ocr_blur_lfm_confirm`; `65.1%` round 22 tune without `lfm_read`) | **76.5–80.8%** (2024 models, VQA metric) | **P** | **🔻 about −8 to −12** | [OCR_TextVQA_Improvement_Plan_2.md](OCR_TextVQA_Improvement_Plan_2.md) |
| `ocr`, real blur | Same as above (`UnsharpMask(1.5, 220, 0)` + `LFM2.5` `lfm_read`) | **62.2%** key phrases (89 confirm images: rounds 25 v2 + 25b) | **Opus 5.5 96.2%, Sonnet 5.5 84.4%** | **M** | **🔻 −22 to −34** | [OCR_Blur_Improvement_Plan_2.md](OCR_Blur_Improvement_Plan_2.md) |
| `count_objects` (C1, shipped 2026-11-27) | `Grounding DINO` (`0.425`) / `Florence-2` + `LFM2.5` `lfm_check` + **`LFM3-VL-2B-ONNX` boxes** (`512/1536`, `think=off`) + `count_agreement` | Photos **55.4%** exact (round 33, all sizes; `70.7%` on `1–5`, `47.6%` on `6+`), flat **78.0%** (round 35), flat absent **88.0%** | **80–90%** on scenes of 3 or fewer | **E** | **🔻 still behind, gap smaller** | [Counting_Improvement_Plan_3.md](Counting_Improvement_Plan_3.md) |

---

## 2. Cross-Plan Dependencies & Shared Assets

```mermaid
flowchart LR
    W0["Wave 0: Offline Audits (OT0, OB0, C-Part, Q0) & Frontier M Baselines (C-M)"] --> W1_OCR["Wave 1 Shared OCR Pass: OT1+OB1 & OT2+OB2 (LFM3 lfm_read + 2-signal gate)"]
    W0 --> W1_CNT["Wave 1 Counting: C-Part, C-Crowd, C3 (disagreement-gated crop check)"]
    W0 --> W1_VQA["Wave 1 VQA: Q1 (C1 counts), Q2 (grounding presence), Q3 (empty-OCR fix), Q4a (SAM 3 zoom)"]
    W1_CNT -- "C1 count_image + C-Part" --> W1_VQA
    W1_OCR -- "Improved OCR context" --> W1_VQA
    W1_OCR -- "Heavy blur still < 70%?" --> W2_OCR["Wave 2 Conditional: OB3 (Restormer MIT ONNX)"]
    W1_VQA -- "Object/overall gap > ~4 pts?" --> W2_VQA["Wave 2 Conditional: Q4b (Ministral-3-3B / MolmoE-1B Stage 0)"]
    W1_OCR --> W3["Wave 3: Shared Fresh Confirm Round + Frontier M Head-to-Head + Blind Spot-Check"]
    W1_CNT --> W3
    W1_VQA --> W3
    W2_OCR --> W3
    W2_VQA --> W3
    W3 --> W4["Wave 4: Cross-Tool LFM2.5 Retirement Gate & Surgical src/ Merges"]
```

Three structural synergies coordinate the four plans:
1. **`OCR_TextVQA_Improvement_Plan_2.md` and `OCR_Blur_Improvement_Plan_2.md` share one VisionBench CPU pass** for `OT1`/`OB1` (`LFM3` `lfm_read` at `512`/`1024` tokens, `think=off` vs `think_cap=256`) and `OT2`/`OB2` (two-signal empty-page gate) over the union of photo, blur, sharp, rotated, and text-free sets. Neither plan ships without holding the other's controls.
2. **`LFM3-VL-2B-ONNX` ([`lfm3_onnx.py`](../src/fusion_vision_mcp/lfm3_onnx.py)) and `SAM 3` ([`sam3.py`](../src/fusion_vision_mcp/sam3.py)) are already shipped and merged in `src/`**, so Wave 1 across all four targets adds **zero new model downloads and zero new dependencies**.
3. **Approved Frontier `M` runs (`C-M` and `OT-Gate`):** Blind native-vision frontier runs on `count_round33` (`231` photos), `flat_round35` (`300` flat images), and unseen `round 22` TextVQA confirm (`154` items, paired with `OT-Gate` so confirm stays uncontaminated until scoring) convert the remaining **E** and **P** comparisons into exact **M** measurements.

---

## 3. Master Wave Schedule

### Wave 0 — Offline Audits & Approved Frontier `M` Baselines (Zero New Model Code)
- **`OT0` / `OB0` (`ocr`):** Cached miss decomposition on `ocr_blur_lfm_confirm` and `round 22` tune (`146` items): separate (a) `PP-OCR == ""` so `_lfm_extra` never ran, (b) `_alnum(text)` space-stripped substring collisions and `OCR_LFM_MIN_CHARS = 3` drops in [`analysis.py`](../src/fusion_vision_mcp/analysis.py#L1239-L1247), and (c) `LFM2.5` 256-token misses. Replay token-aware deduplication + 2-char numeric/word acceptance offline (`>= +2` items net, `0` text-free regressions).
- **`C-Part` (`count_objects` offline replay):** Replay the `neg_spotted_ball` part-fragmentation guard (`detector_count == 1`, `count_agreement.lfm_count == 1`, `>= 4` `LFM3` sub-boxes `>= 85%` inside `detector_boxes[0]`, `SAM2` silhouette `lobes == 1` and `solidity >= 0.90` → keep `1`) on all `18` C0 fixtures + cached `count_round33` (`231`) + `flat_round35` (`300`).
- **`Q0` (`query_image` offline audit):** Audit qualifier loss in [`question._trim_count_noun`](../src/fusion_vision_mcp/question.py#L257-L264) and unit-test `count_target_full(q)` on seen wording; measure how often `lfm_vqa_prompt` ([`analysis.py`](../src/fusion_vision_mcp/analysis.py#L1376-L1379)) sends `"An OCR pass found no readable text... answer none"` on real photo text questions across `4,705` cached questions (`all3789` + `r34`).
- **`C-M` (Frontier `M` baseline for counting):** Run blind native-vision frontier counts (Sonnet 5.5 + optional second frontier model) on `count_round33` (`231`) and `flat_round35` (`300`), stratified by `truth = 0`, `1–5`, and `6+`.

### Wave 1 — Zero-New-Dependency Seen Screens (VisionBench CPU, Merged `LFM3` + `SAM 3`)
- **Shared `ocr` pass (`OT1`+`OB1`, `OT2`+`OB2`):** Screen `LFM3-VL-2B-ONNX` `lfm_read` (`512` & `1024` tokens; `think=off` vs `think_cap=256`) and the two-signal `PP-OCR == ""` gate (raw `PP-OCR` `[0.45, 0.75)` or `SAM 3("text")` + `LFM3` text box). **Negative controls (`4/4` fixtures + `34` blurred text-free photos + `p11_textfree`) run first.**
- **`count_objects` (`C-Crowd`, `C3`):** Replay 3-way `crowd_range` (`GD` + `LFM3` + `SAM 3`) on cached Gate K (`92`) + Phase 11 (`747`) + `r33`; build and blind-check a new look-alike absent set (`>= 80%` agreement) and run disagreement-gated `C3` per-box crop denial check (`count in (1, 2)` and `count_agreement.agree is False`).
- **`query_image` (`Q1`, `Q2`, `Q3`, `Q4a`):**
  - `Q1`: Route `question_kind == "count"` to C1 `LFM3` `box_reply` (`think=off`, `512/1536`) using `count_target_full(q)`, scored by exact number / blind grader (never substring `v2_auto`), and upgrade `analysis.count_image` for `check_consistency`.
  - `Q2`: Grounded presence check (`LFM3` `box_reply` `[]` abstention + `SAM 3` `0.125`) — `20`-pair sanity → C4 `229` absent / `230` present → seen VQA screen.
  - `Q3`: Photo empty-OCR fallback fix (neutral visual prompt or sharpened OCR pass on `VQA_TEXT_QUESTION` photos, while flat images keep strict no-text prompt) + `GUARDED_TEXT_SUFFIX` + `max_new_tokens=256`.
  - `Q4a`: `SAM 3` top-box crop zoom (`< 15%` image area) on localizable `object`/`colour` questions.

### Wave 2 — Conditional New Non-Chinese Models (Strictly Behind Wave 1)
Executed **only** if Wave 1 leaves an unclosed gap under the pre-registered rules:
- **`OB3` (`ocr` real blur):** `swz30/Restormer` (MBZUAI UAE + Google Research, MIT, `26.1M` params, `motion_deblurring` / `single_image_defocus_deblurring` exported to ONNX INT8/FP16) on detected text-band crops **only if** `OB1`+`OB2` leaves heavy real blur `< 70%`.
- **`Q4b` (`query_image`):** `mistralai/Ministral-3-3B-Instruct-2512` (Mistral AI, France, Apache-2.0, `3.4B` LM + `0.4B` Pixtral encoder) and `allenai/MolmoE-1B-0924` (AllenAI, US, Apache-2.0, `1B` active / `7B` total) on Stage 0 CPU speed/memory (`<= 8.0 s` median, `<= 8.5 GB` peak, `0` GPU layers) **only if** `Q1`–`Q4a` still leaves `object` / overall gap `> ~4 pts`.
- **`C5` (`count_objects` crowds):** `tiiuae/Falcon-Perception` (Apache-2.0) stays parked until a Windows CPU / ONNX runtime exists without `triton` / CUDA `flex_attention`, and only if `C-M` reveals a material `6+` gap vs frontier.

### Wave 3 — Shared Fresh Confirm Round & Same-Set Frontier `M` Checks
- Score surviving frozen configurations **once** on fresh data with user blind spot-checks (`>= 75–80%` agreement):
  - **`OT-Gate`:** Unseen `round 22` TextVQA confirm (`154` questions, held in reserve) + approved same-set blind Frontier `M` transcription on those `154` images.
  - **`OB-Gate`:** Fresh real-blur confirm round (legibility-labelled per Round 25 protocol) + `p11_blur` confirm.
  - **`Q-Gate`:** Fresh `~900`-question VQA round scored by **both** `grader v2` **and** a blind A/B second frontier grader (preventing `ROUND34`'s `v2_auto` substring mismatch) + stratified `240`-question frontier head-to-head.
  - **Counting confirm:** Fresh look-alike & crowd slices + `C-Part` confirm check.

### Wave 4 — Cross-Tool `LFM2.5-VL-3B-ONNX` Retirement Check & Surgical `src/` Merges
- **Do not retire `LFM2.5-VL-3B-ONNX` (`8.7 GB` peak / `7.7 GB` resident) prematurely.** It currently serves `caption` default, `query_image`, `ocr(lfm_read)`, and `count_objects` (`lfm_check`, `count_agreement`, `estimates.vqa`). Retiring it requires non-inferiority across all remaining consumers (tracked alongside [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md)); until then, keep independent lazy proxies under `MemoryManager`.
- Ship one tool per branch, staging by path (`git add <paths>`).

---

## 4. Standing Rules, Model Origin Policy & Verification Checklist

1. **No Chinese-developed models or Chinese base models in new work:** Explicitly barred: `Qwen*`, `LightOnOCR` (Qwen-based), `Apple FastVLM` (Qwen2-based), `Molmo-D` / `Molmo2` (Qwen-based), `YOLO-World` / `YOLOE`, `NAFNet`, `FFTformer`. Every candidate in this plan is verified US, EU, or UAE origin.
2. **No fine-tunes or LoRAs:** Deferred until non-training improvements reach par or stall cleanly under the stop rule ([frontier_capability_gaps.md](frontier_capability_gaps.md#L82-L87)).
3. **Negative controls first — drop, don't tune, failures:** Never loosen a control or re-tune on a failed confirm set.
4. **VisionBench CPU execution rules:** Pin `18` threads on CPU; any `llama-server` run must set `LLAMA_ARG_N_GPU_LAYERS=0`, `LLAMA_ARG_DEVICE=none`, `LLAMA_ARG_MMPROJ_OFFLOAD=0`, `--no-mmproj-offload` and assert `offloaded 0/` in `-v` logs. Commit gate rules in script docstrings before running.
5. **Server merge checklist (every shipped step):**
   - `100%` offline replay parity on cached gate replies + live determinism check (`src` vs VisionBench).
   - Torch-free import invariant: `.\.venv\Scripts\python.exe -c "import sys, fusion_vision_mcp; assert 'torch' not in sys.modules"`.
   - `ruff` (`uvx ruff@0.16.1 check src tests`), `mypy` (`uv run --with mypy --with types-requests --with scipy-stubs mypy src`), unit tests (`.\.venv\Scripts\python.exe -m pytest tests -q --ignore=tests/test_server.py`), and targeted `tests/test_server.py` (with no benchmark holding models).
   - `MemoryManager` check (`MODEL_MEMORY_GB`, `MODEL_RESIDENT_GB` in [`constants.py`](../src/fusion_vision_mcp/constants.py#L448-L480)) and `server_status` check on the shared HTTP server (`127.0.0.1:8765`) after restart.
   - Synchronized docstrings and metadata: [`manifest.json`](../manifest.json), [`server.json`](../server.json), [`README.md`](../README.md), [`README_DETAILED.md`](../README_DETAILED.md), [`CLAUDE.md`](../CLAUDE.md), [`docs/history.md`](../docs/history.md), and [`frontier_capability_gaps.md`](frontier_capability_gaps.md).
