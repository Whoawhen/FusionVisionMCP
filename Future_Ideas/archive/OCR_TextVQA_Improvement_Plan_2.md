# `ocr` on Photos (TextVQA) Improvement Plan 2

> **Status:** **Closed 2026-12-07; archived.** OT0 shipped 2026-11-29 (r22 confirm 73.4 -> 78.6%); OT-Gate's Sonnet 5.5 baseline done (85.7%); OT1 (LFM3 `lfm_read`) failed -2.1; OT2 failed its text-free control; the later OCR-2 rescue was confirmed on round 41 but not shipped. Status table: [Lagging_Tools_Improvement_Plan.md](Lagging_Tools_Improvement_Plan.md).
> **Orchestrated by:** [Frontier_Gaps_Orchestration_Plan.md](Frontier_Gaps_Orchestration_Plan.md)
> **Shared Wave 1 CPU pass & controls:** [OCR_Blur_Improvement_Plan_2.md](OCR_Blur_Improvement_Plan_2.md)
> **Target files:** [`src/fusion_vision_mcp/tools/text.py`](../../src/fusion_vision_mcp/tools/text.py), [`src/fusion_vision_mcp/analysis.py`](../../src/fusion_vision_mcp/analysis.py), [`src/fusion_vision_mcp/ppocr_engine.py`](../../src/fusion_vision_mcp/ppocr_engine.py), [`src/fusion_vision_mcp/constants.py`](../../src/fusion_vision_mcp/constants.py), [`src/fusion_vision_mcp/lfm3_onnx.py`](../../src/fusion_vision_mcp/lfm3_onnx.py)
> **Prior record & scoreboard:** [frontier_capability_gaps.md](../frontier_capability_gaps.md), [archive/OCR-TextVQA_Improvement_Plan.md](OCR-TextVQA_Improvement_Plan.md)

---

## 1. Scoreboard Standing & Unseen Reserve

| Row | Now | Frontier | Basis | Gap |
| --- | --- | --- | --- | --- |
| `ocr`, photos (TextVQA) | **68.5%** on `ocr_blur_lfm_confirm` TextVQA set since `lfm_read` (`57.4% → 68.5%`, `2026-10-30`); `65.1%` on round 22 tune (`146` items, without `lfm_read`; `8%` not written) | **76.5–80.8%** (Claude 3.5 Sonnet `76.5`, GPT-4o `77.4`, Gemini 1.5 Pro `78.8`, Claude 3 Opus `80.8`, TextVQA val VQA metric) | **P** | **🔻 about −8 to −12** (provisional: different sets and metrics) |

**Key asset held in reserve:** **Round 22's `154` unseen TextVQA confirm questions** (built with `written` labels, never touched by `lfm_read` or Track 4b).

**Why `ocr` still trails on photos:**
1. **`_lfm_extra` resolution bottleneck:** `LFM2.5-VL-3B-ONNX` encodes every image to at most **256 tokens (~512 px)**, crushing small signage, product labels, and dense storefront text.
2. **Empty-`PP-OCR` gate drops stylized/arched/tiny signs:** [`analysis._lfm_extra`](../../src/fusion_vision_mcp/analysis.py#L1227-L1247) returns `[]` whenever `PP-OCRv6` produces `0` spans `>= 0.75` (`if not text.strip(): return []`). Stylized logos, arched text, and single jersey digits drop below `0.75`, so `lfm_read` never runs on them.
3. **Aggressive `_alnum` substring deduplication & 3-char floor:** `_alnum(text)` strips all spaces across the entire page (`"art"` collides with `"department"`, `"91"` with `"1991"`), and `OCR_LFM_MIN_CHARS = 3` drops valid 1–2 character tokens (`"27"`, `"91"`, `"4"`, `"OK"`).

---

## 2. Closed / Do Not Repeat

- **Re-reading `PP-OCRv6` boxes with `TrOCR`, `docTR PARSeq`, `EasyOCR`, `Windows.Media.Ocr` crops, or `PP-OCR` rec (`Gate 0 wave 1`):** `+0` calibrated items on TextVQA; `baudm/parseq` is contaminated on TextVQA val.
- **Grey-zone (`0.52–0.75`) rescue (even with two-reader corroboration):** Failed text-free controls at every grid point.
- **`ocr(region=...)` even at `100%` padding (`Gate RO`):** `58.2%` vs `65.1%` whole image.
- **`PP-OCRv6` medium models with confidence or non-Latin filters (`Track 4b`):** Strays score like real text; strict filters lose `-9` items net and hurt non-Latin sourced lines.
- **Skipping `layout.reading_blocks` on photos (`A1`):** Only `8/184` TextVQA images split; dropped by pre-registered rule.
- **Dictionary / lexicon spell-check filters (`Sprint 20`):** Break brand names, acronyms, and UI tokens.

---

## 3. Plan Steps (`OT0`–`OT2`, `OT-Gate`)

*(Steps `OT1` and `OT2` run in **one shared VisionBench CPU pass** with `OB1` and `OB2` from [OCR_Blur_Improvement_Plan_2.md](OCR_Blur_Improvement_Plan_2.md).)*

| Step | Wave | What Changes / Runs | Why It Targets the Root Cause | Pre-Registered Gate / Stop Rule |
| --- | --- | --- | --- | --- |
| **OT0** *(0 model calls)* | **0** | **Cached miss audit + `_lfm_extra` dedup test:** Decompose remaining misses on `ocr_blur_lfm_confirm` and `round 22` tune (`146` items) into: (a) not written (`~8%`), (b) `PP-OCR == ""` (`lfm_read` never ran), (c) `LFM2.5` output dropped by whole-page `_alnum(text)` substring collision or `OCR_LFM_MIN_CHARS = 3`, vs (d) `LFM2.5` 256-token misses. Replay token-boundary deduplication and 2-char numeric/word acceptance offline. | Fixes silent drops of real short codes/numbers and substring collisions at `0 ms` and `0 MB`. | Pure analysis + offline replay over `680` cached `ocr_blur_lfm_confirm` items. Advance `OT0` dedup fix only if net gain `>= +2` items with `0` text-free regressions. |
| **OT1** *(Zero new dependencies; shared with `OB1`)* | **1** | **Upgrade `lfm_read` to native-res `LFM3-VL-2B-ONNX` ([`lfm3_onnx.py`](../../src/fusion_vision_mcp/lfm3_onnx.py)):** Test `max_image_tokens = 512` and `1024` (`2×–4×` spatial resolution, aspect ratio preserved) with `think=off` vs `think_cap=256`. | Gives `lfm_read` native high-resolution reading (already resident in `count_objects` at `5.0 GB` peak vs `LFM2.5`'s `8.7 GB`). | Tune screen (`r22` tune `146` + `lines` + `rendered_jpeg` + `p11_text` + `4/4` text-free fixtures + `p11_textfree` + `OB1` blur sets): report all 3 scorer variants (any-answer, `>= 3`-annotator, `2+` chars) + `written`-only subset; precision guard (`rendered_jpeg` / `lines` `>= -1.0 pt`), text-free non-empty `<= baseline`, median `<= 8.0 s` per text-bearing photo (`ocr(lfm_read=false)` stays fast path). |
| **OT2** *(Shared with `OB2`)* | **1** | **Safe two-signal gate for `PP-OCR == ""` photos:** Fire `lfm_read` on a `PP-OCR == ""` photo **only** when **both** (1) raw `PP-OCR` has a multi-char candidate in `[0.45, 0.75)` **or** `SAM 3("text")` scores `>= floor`, **and** (2) `LFM3` grounding boxes the text region at a matching location. | Recovers stylized logos, arched text, and single-region signs dropped `< 0.75` without letting VLM hallucinations onto blank images. | **Controls first:** `4/4` text-free fixtures empty, `34` blurred text-free photos (`sharp`, `G2`, `G3`) **`0` newly non-empty**, `p11_textfree <= baseline + 1`; else `OT2` stops immediately. |
| **OT-Gate** *(Includes approved Frontier `M` baseline)* | **3** | **Single-shot confirm on unseen `round 22` confirm (`154` questions) + blind Frontier `M` transcription:** Run the frozen `OT0`–`OT2` winner **once** on `round 22` confirm alongside a blind frontier transcription run on the exact same `154` images. | Converts the provisional **P** row (`76.5–80.8%` different metric) into a clean same-set **M** measurement on uncontaminated data. | Ship rule: paired 95% CI lower bound `> 0` on any-answer and non-negative on `>= 3`-annotator & `written`-only; `rendered` (`97.3%`), `rendered_jpeg`, `lines`, Phase 13 rotated, and all text-free controls held. |

---

## 4. Downstream & Long-Term Notes

- **`caption(read_text=true)` and `query_image` OCR context:** Both currently pass `sharpened=False, lfm_read=False` ([`CLAUDE.md`](../../CLAUDE.md#L131-L132)). Neither inherits `OT0`–`OT2` automatically without its own gate.
- **`PP-OCRv6` replacement backlog (out of scope for closing `🔻`):** Under the no-Chinese-models rule, `PP-OCRv6` still awaits replacement once a non-Chinese candidate matches it (`Windows.Media.Ocr` whole-photo Gate 0 remains untried; `docTR` scene-text fine-tune waits for the "good" bar; see [Open_Ideas_By_Tool.md](../Open_Ideas_By_Tool.md#ocr)).
- **`LFM2.5-VL-3B-ONNX` retirement gate:** If `OT1` ships `LFM3` for `lfm_read`, verify non-inferiority on `ocr_blur_lfm_confirm` latency/text-free controls before retiring `LFM2.5-VL-3B-ONNX` across tools.
