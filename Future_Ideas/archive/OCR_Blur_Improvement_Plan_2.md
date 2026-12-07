# `ocr` on Real Blurred Images Improvement Plan 2

> **Status:** **Closed 2026-12-07; archived.** OB0 audit done; OB1 (LFM3 `lfm_read`) failed (+4.0, CI 0.0 to 9.2); OB2 failed its text-free control; OB3 (Restormer) failed Stage 0 on memory and its screen (+0.8 vs +5.0). Heavy blur stays open. Status table: [Lagging_Tools_Improvement_Plan.md](Lagging_Tools_Improvement_Plan.md).
> **Orchestrated by:** [Frontier_Gaps_Orchestration_Plan.md](Frontier_Gaps_Orchestration_Plan.md)
> **Shared Wave 1 CPU pass & controls:** [OCR_TextVQA_Improvement_Plan_2.md](OCR_TextVQA_Improvement_Plan_2.md)
> **Target files:** [`src/fusion_vision_mcp/tools/text.py`](../../src/fusion_vision_mcp/tools/text.py), [`src/fusion_vision_mcp/analysis.py`](../../src/fusion_vision_mcp/analysis.py), [`src/fusion_vision_mcp/ppocr_engine.py`](../../src/fusion_vision_mcp/ppocr_engine.py), [`src/fusion_vision_mcp/constants.py`](../../src/fusion_vision_mcp/constants.py), [`src/fusion_vision_mcp/lfm3_onnx.py`](../../src/fusion_vision_mcp/lfm3_onnx.py)
> **Prior record & scoreboard:** [frontier_capability_gaps.md](../frontier_capability_gaps.md), [archive/ocr_blur_improvement_plan.md](ocr_blur_improvement_plan.md)

---

## 1. Scoreboard Standing & Diagnosis

| Row | Now | Frontier | Basis | Gap |
| --- | --- | --- | --- | --- |
| `ocr`, real blur | **62.2%** key phrases (`89` held-out images from rounds 25 v2 + 25b: `47.9% → 51.9%` sharpened → `62.2%` `lfm_read`; Gaussian-2 `37.0% → 45.1% → +7.1`) | **Opus 5.5 96.2%, Sonnet 5.5 84.4%** (same 89 real-blur images, different subsets) | **M** | **🔻 −22 to −34** |

*(Note: Rotation is already `✅ par` at `−5.7 pts` vs `−5 to −10` E and is held as a regression control.)*

**Why the −22 to −34 pt gap remains:**
1. **Heavy blur gets `+0` from classical sharpening:** `UnsharpMask` + `PP-OCRv6` works on mild motion (`+9.1`) and mild defocus (`+3.6`), but hits `+0` on heavy blur, compression, and low-resolution images because `PP-OCRv6` has no language context.
2. **`LFM2.5` `lfm_read` is starved of pixels (`256` tokens) and thinking:** Frontier models reach `84.4–96.2%` by combining higher spatial resolution with top-down language reasoning over degraded letterforms. `LFM2.5` ONNX sees only `~512 px` and has no thinking mode.
3. **`PP-OCR == ""` skips `lfm_read` completely:** When blur pushes every `PP-OCRv6` box below `0.75` (or prevents DBNet from firing), [`analysis._lfm_extra`](../../src/fusion_vision_mcp/analysis.py#L1227-L1247) returns `[]` even when a VLM can read the headline/sign clearly.

---

## 2. Closed / Do Not Repeat

- **The 12 classical restoration & detector arms in `B2` beyond `UnsharpMask(1.5, 220, 0)`:** CLAHE, Richardson-Lucy, Wiener, loose DBNet (`thresh 0.22`, `box_thresh 0.30`, `unclip 1.9`), larger `limit_side_len`, `1.5×` upscale all lost or tied on real blur (`heavy blur +0`).
- **The `B1` synthetic sharpness gate:** Fired on only `~10%` of real blurred images.
- **Lowering `OCR_MIN_CONFIDENCE` below `0.75` or 2-reader grey-zone rescue:** Failed text-free controls.
- **Unconditional `lfm_read` on empty pages:** Invented text on `4–5` text-free images.
- **Chinese-developed learned deblurring models (`NAFNet`, `FFTformer`):** Barred by the no-Chinese-models rule.

---

## 3. Plan Steps (`OB0`–`OB3`, `OB-Gate`)

*(Steps `OB1` and `OB2` run in **one shared VisionBench CPU pass** with `OT1` and `OT2` from [OCR_TextVQA_Improvement_Plan_2.md](OCR_TextVQA_Improvement_Plan_2.md).)*

| Step | Wave | What Changes / Runs | Why It Targets the Root Cause | Pre-Registered Gate / Stop Rule |
| --- | --- | --- | --- | --- |
| **OB0** *(0 model calls)* | **0** | **Cached blur miss audit:** Break down the `89` real-blur misses in `ocr_blur_lfm_confirm` and `p11_blur` tune by blur category (`heavy`, `defocus`, `motion`, `low-res`, `compression/mixed`) and failure stage: (a) `PP-OCR == ""` so `lfm_read` skipped, (b) `_lfm_extra` `_alnum` collision or `< 3` char drop, vs (c) `LFM2.5` 256-token misread. | Quantifies how much of the `37.8%` miss rate is blocked by the empty-`PP-OCR` gate vs resolution/reasoning. | Pure diagnostic on saved results. Feeds exact category ceilings into `OB1`–`OB3`. |
| **OB1** *(Zero new dependencies; shared with `OT1`)* | **1** | **Native-res `LFM3-VL-2B-ONNX` + contextual thinking:** Screen `LFM3` `lfm_read` at `max_image_tokens = 512` and `1024` with `think=off` vs `think_cap=256` (using LFM3's `71.2 → 83.9` Doc/OCR thinking jump to resolve degraded words from context). | Directly attacks both resolution (`2×–4×` more vision tokens) and contextual reading without adding a new model. | Tune screen (`p11_blur` tune + `r25` tune + synthetic blur ladder + sharp/rotated/text-free controls): `>= +4.0 pts` on blur tune with `CI > 0`, `4/4` fixtures & `34` blurred text-free photos (`sharp`, `G2`, `G3`) **`0` newly non-empty**, `p11_textfree <= baseline`, median `<= 8.0 s` per text-bearing photo. |
| **OB2** *(Shared with `OT2`)* | **1** | **Safe two-signal gate for `PP-OCR == ""` blurred photos:** Trigger `lfm_read` on `PP-OCR == ""` **only** when **both** (1) raw `PP-OCR` has a multi-char span in `[0.45, 0.75)` **or** `SAM 3("text")` scores `>= floor`, **and** (2) `LFM3` boxes the text region at the matching location. | Recovers blurred signs/pages where DBNet/SVTR drops all spans `< 0.75`. | **Controls first:** `4/4` fixtures empty, `34` blurred text-free photos (`sharp`, `G2`, `G3`) `0` newly non-empty, `p11_textfree <= baseline + 1`; else stop immediately. |
| **OB3** *(Strictly behind Wave 1, conditional)* | **2** | **Learned non-Chinese deblurring (`swz30/Restormer`):** Verified **MBZUAI (UAE) + Google Research**, **MIT License**, `26.1M` params (`motion_deblurring` and `single_image_defocus_deblurring` weights exported to ONNX INT8/FP16). Run **only on detected text-band crops** (or tiled low-sharpness strips) when triggered. | Directly closes the open `Open_Ideas_By_Tool.md` learned-deblur item where all 12 classical arms gave `+0` on heavy blur. | **Runs only if `OB1`+`OB2` leaves heavy real blur `< 70%`.** Stage 0 ONNX CPU smoke first: `<= 1.5 s` per image on CPU, `< 1.0 GB` RAM, `>= +5.0 pts` on heavy-blur synthetic ladder & `r25` tune heavy blur, `0` newly non-empty blurred text-free controls. |
| **OB-Gate** | **3** | **Single-shot confirm on a fresh real-blur round:** Build a fresh real-blur confirm set (legibility-labelled by the worker + user blind spot-check, matching Round 25's protocol) + `p11_blur` confirm. Score the frozen `OB0`–`OB3` winner **once**. | Rounds 25 v2 + 25b were used to score `B4` and `lfm_read`; a fresh real-blur set ensures an uncontaminated gate. | Paired 95% CI `> 0` on legible real-blur phrases, `p11_blur` non-regressing / up, all sharp (`rendered`, `rendered_jpeg`, `lines`, `p11_text`), Phase 13 rotated, and text-free (sharp + blurred) controls held. |

---

## 4. Verification & Contract Rules

- `ocr(lfm_read=false)` remains the fast `PP-OCRv6 + UnsharpMask` path (`~2.7 s` median) and must stay unaffected by `OB1`–`OB3` (`OB3` crop restoration, if shipped, must benchmark whether it stays inside `<= 5.0 s` on `lfm_read=false` or sits behind an explicit option/blur trigger).
- **Text-free empty invariant:** Every `OB` stage must keep `tests/test_server.py::test_ocr_textless_image_returns_no_text` (`tests/sample.jpg`, `0` regions) and all `34` blurred text-free photos empty.
- Record measured `MODEL_MEMORY_GB` and `MODEL_RESIDENT_GB` in [`constants.py`](../../src/fusion_vision_mcp/constants.py#L448-L480) if `Restormer` ONNX is added in Wave 2.
