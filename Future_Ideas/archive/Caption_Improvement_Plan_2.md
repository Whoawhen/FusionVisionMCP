# `caption` Improvement Plan 2

> **Status:** **Closed 2026-12-07; archived.** A1, A2 and A5 (LFM3 default/`deep`, CLIP-routed prompts) failed on the tune screen; A3 shipped as `verify_objects` (CAP-3); the `Image type:` line on `deep` shipped (CAP-4); A4 never ran and is in Open_Ideas_By_Tool; the LFM2.5 retirement gate is moot. Status table: [Lagging_Tools_Improvement_Plan.md](Lagging_Tools_Improvement_Plan.md).
> **Target tool:** `caption` ([`src/fusion_vision_mcp/tools/text.py`](../../src/fusion_vision_mcp/tools/text.py)), [`src/fusion_vision_mcp/analysis.py`](../../src/fusion_vision_mcp/analysis.py), [`src/fusion_vision_mcp/lfm_onnx.py`](../../src/fusion_vision_mcp/lfm_onnx.py), [`src/fusion_vision_mcp/lfm.py`](../../src/fusion_vision_mcp/lfm.py), [`src/fusion_vision_mcp/sam3.py`](../../src/fusion_vision_mcp/sam3.py)
> **Companion plans (share Stage 0):** [Query_Image_Improvement_Plan_2.md](Query_Image_Improvement_Plan_2.md) (Plan B), [Counting_Improvement_Plan_2.md](Counting_Improvement_Plan_2.md) (Plan C)
> **Prior record & scoreboard:** [frontier_capability_gaps.md](../frontier_capability_gaps.md), [archive/Caption_Improvement_Plan.md](Caption_Improvement_Plan.md)

---

## Context

On the scoreboard ([frontier_capability_gaps.md](../frontier_capability_gaps.md)), `caption` is one of the three tools still behind a frontier model:

| Tool | Now | Frontier | Gap | Where the gap is |
| --- | --- | --- | --- | --- |
| `caption` (default) | 73.2% key facts (280 held-out images, 400-word `Visible text` + CLIP `Image type`); CHAIR-i 12.4% | ~77.1% label repeatability ceiling | about -4 | game UI, AI images, charts |
| `caption(deep=true)` | 75.0% key facts (400-word `Visible text`); CHAIR-i 16.5% | ~77.1% ceiling | about -2 | speed (~35 s), 6.4 GB bf16 model separate from ONNX default |

All three earlier plans (`caption`, `query_image`, `count_objects`) closed with the same finding: **the answering model is the limit**, not prompts or routing. This plan leads with a new local model (`LFM3-VL-2B` ONNX), adds detector-checked object verification and CLIP-routed prompting that were not previously tried, and does not repeat closed paths.

---

## Research summary (2026-11-16, verified 2026-11-23)

- **LFM3-VL-2B** (`LiquidAI/LFM3-VL-2B`, `LiquidAI/LFM3-VL-2B-ONNX`; Liquid AI, US; released 2026-10-27; LFM Open License v1.0, ungated — same licence already accepted for `LFM2.5-VL`). 1.92B parameters against 3.1B.
  - Official ONNX CPU bundles: `q4` (1.69 GB: `onnx/decoder_q4.onnx` + `onnx/vision_encoder_q8.onnx`) and `q8` (2.51 GB: `onnx/decoder_q8.onnx` + `onnx/vision_encoder_fp16.onnx`), vs `LFM2.5-VL-3B-ONNX`'s 7.9 GB peak (8.7 GB in `MODEL_MEMORY_GB`).
  - **2-graph export** (no `embed_tokens.onnx`): `vision_encoder*.onnx` takes 5D block-major patches `[h/2, w/2, 2, 2, patch_dim]` (`patch_size=16`, `merge_size=2`) and outputs `image_features [num_image_tokens, 2048]`; `decoder*.onnx` takes `input_ids`, `image_features`, `video_features` (empty `[0, 2048]`), `attention_mask`, `position_ids`, `logits_to_keep`, and dynamic conv/KV cache tensors (`conv_L_cache=7`, `num_key_value_heads=4`, `head_dim=128`, 24 layers mixing `conv`, `full_attention`, `sliding_attention` with `sliding_window=256`).
  - Native-resolution hybrid vision encoder, optional thinking (`enable_thinking` in `chat_template.jinja`, defaults `true`; `false` appends `<think></think>`).
  - Liquid's published figures against `LFM2.5-VL-3B` (62 benchmarks, not ours):

  | Category | LFM3 thinking | LFM3 no thinking | LFM2.5-VL-3B |
  | --- | --- | --- | --- |
  | General | 66.0 | 56.4 | 57.6 |
  | Perception | 75.6 | 68.9 | 67.9 |
  | Document, OCR, chart | 83.9 | 71.6 | 71.2 |
  | Visual grounding | 77.3 | 72.6 | 68.3 |
  | GUI understanding | 83.1 | 81.5 | 66.0 |

  **Honest reading:** without thinking, LFM3 is roughly level with what ships except on visual grounding and GUI understanding. Most of the gain comes from thinking, which costs CPU time — so the first question is what thinking and image resolution cost here on CPU.
- **Ideas borrowed without a new captioner:** Caption research (arXiv:2510.27164v1) shows omissions far outnumber inventions, and checking named objects with a detector cuts inventions without retraining.
- **Ruled out:** Moondream 3.1 (9B, no CPU runtime, ~10 GB VRAM vs the RTX 5060's 8 GB); Molmo2-4B (Qwen3 base) and CountGD++ (Grounding DINO base), both barred by the no-Chinese-models rule; Molmo2-O-7B (too large for CPU); Gemma 4 E2B (already failed on speed and below LFM2.5 on Liquid's table).
- **Retired candidate (`Gemma 4 E4B` `UD-IQ2_M` + `mmproj-Q8_0`):** Passed Stage 0 speed/memory (`2.68/3.1 GB`, `11.05 s` `edge=720`), then failed Plan A1 tune (`-7.4` raw / `-13.2` matched recall, `15/120` 8-gram loops), Plan C0 (`3/8` & `5/8` negatives), and Plan B1 (`7/20` parse errors); retired 2026-11-24 ([archive/gemma_4_e4b_iq2_xxs_iq2_xs_cpu_vision_guide.md](gemma_4_e4b_iq2_xxs_iq2_xs_cpu_vision_guide.md)).

---

## Stage 0: Can LFM3-VL-2B run here? (shared by Plans A, B, C)

Sonnet 5.5, in VisionBench only — **no changes to the MCP server.**

1. **Port VisionBench's `lfm_onnx.py` runner to the LFM3 2-graph ONNX format** (following Liquid's `Liquid4All/onnx-export` `src/liquidonnx/lfm3_vl/session.py`):
   - **No `transformers` upgrade:** Stay on pinned `transformers 5.19.0` (Moondream2 is pinned; `bf16` LFM3 needs `transformers >= 5.21` and is out of scope). Instantiate `Qwen2VLImageProcessor` directly from `processor_config.json["image_processor"]` (stripping `image_processor_type` and `auto_map`) plus `AutoTokenizer` from `LiquidAI/LFM3-VL-2B-ONNX`, with no `trust_remote_code`.
   - **Cap `max_image_tokens`:** `processor_config.json` defaults to `size.longest_edge = 16,777,216` (4096×4096), which would produce ~2,000–4,000+ vision tokens on CPU. Override `longest_edge = max_image_tokens * 1024` (`(16 * 2)^2 = 1024` px per token, respecting `MAX_GRID_SIDE`) and sweep **`256`, `512`, and `1024`** tokens.
   - **Decoding:** Use `generation_config.json` / ONNX README parameters (`temperature=0.1`, `top_p=1.0`, `top_k=50`, `min_p=0.0`, `repetition_penalty=1.1`; add `top_k` support to `pick_token`).
   - **Dynamic state & thinking control:** Initialize conv/KV cache tensors dynamically from `session.get_inputs()`. Verify `enable_thinking=False` keeps the reply out of `<think>`. Strip `<think>...</think>` from returned text. For capped-thinking arms (`128` and `512` thinking tokens), if `</think>` has not been emitted by the cap, inject `</think>\n` token IDs into the live decoder state and continue decoding the final answer up to `max_answer_tokens`.
   - **CPU fp16 check:** If `vision_encoder_fp16.onnx` in the `q8` bundle runs slowly on `CPUExecutionProvider`, also time `decoder_q8.onnx` paired with `vision_encoder_q8.onnx` or `vision_encoder.onnx`.
2. **Benchmark on 20 images (CPU):** Measure `q8` and `q4` across `max_image_tokens` (`256 / 512 / 1024`) and thinking (`off`, `128`-cap, `512`-cap, `unbounded`): median and p90 seconds for a caption and a question, plus **both** after-load resident memory and peak commit/working-set on a 2,000 px image matching VisionBench `model_memory.py` (for `MODEL_MEMORY_GB` and `MODEL_RESIDENT_GB`).
3. **Split stop rules (fixed before running):**
   - `caption` default (**Plan A1**): stop LFM3 default-caption arms if no arm reaches **≤ 13 s** median raw caption (leaving room for OCR so caption + text line stays ≤ 15 s).
   - `caption(deep=true)` (**Plan A5**): stop LFM3 deep arms if no arm reaches **≤ 35 s** median caption.
   - `query_image` (**Plan B**): stop LFM3 VQA arms if no arm reaches **≤ 8 s** median per question.
   - Non-model steps still proceed for any slot whose model arm stops.

---

## Plan A: `caption`

| Step | What | Why it is new | Rule (fixed before the run) |
| --- | --- | --- | --- |
| A0 | Sort the default caption's misses on the **120 tune images** by kind and by miss type from cached replies | Free; picks which steps below are worth running without contaminating the 280 held-out images | none (analysis) |
| A1 | LFM3 as the default captioner: no-thinking and capped-thinking arms from Stage 0, same prompt and seed | New model; native resolution should help UI and small detail | Screen on the 120 tune images, then one fresh round: raw **and** length-matched key facts gain with 95% CI above 0, CHAIR-i ≤ +1.0 pt, caption + text line at ≤ 15 s median; no regression on `region=` or `verify_text=true` |
| A2 | Prompt chosen by CLIP's `Image type:` probability (`screenshot`, `chart`, `document`, `photo/art`), only when probability clears a pre-registered floor | The type line exists now; earlier attempts asked the captioner to guess the type | Offline CLIP probability-vs-accuracy check first; same gate as A1, plus a wrong-type prompt must not lower any kind by > 2 pts |
| A3 | Opt-in `verify_objects`: SAM 3 checks each object the caption names and returns `unverified_objects`; prose is not rewritten | A flag in line with `verify_text`; SAM 3 boxes an absent object only 9–11% of the time | On COCO CHAIR: flagged objects are invented ≥ 15 pts more often than unflagged (each bucket `n >= 20`); report non-COCO false-flag rate on generalist UI/screenshots |
| A4 | `deep` only: a second pass asks what the description left out, and each addition is kept only if SAM 3 finds it | The failed `Also visible:` line took labels from Florence-2 regions with no check | Key facts gain CI > 0 over the length control ([archive/Caption_Improvement_Plan.md](Caption_Improvement_Plan.md) §0.4); CHAIR and non-COCO precision no worse; total time within `deep`'s ≤ 35 s cap |
| A5 | If A1 passes: `deep` becomes LFM3 with full thinking (also testing higher `max_image_tokens`, e.g. `1024`), and `Image type:` is measured on `deep` separately | One loaded ONNX model for both slots; frees the 6.4 GB bf16 copy ([`lfm.py`](../../src/fusion_vision_mcp/lfm.py)) | `deep` at least level with today's 75.0% on the fresh round at ≤ 35 s median; COCO CHAIR no worse than current `deep` (16.5% / 31.0%); `Image type:` measured separately |

### Screen results on the 120 tune images (recorded 2026-12-02, Lagging_Tools Wave 0B `CAP-0`)

Run 2026-11-23/24 in another session; the figures below are copied from VisionBench `benchmarks/results/` and were
never written here before. Baseline: the shipped default (LFM2.5-VL-3B ONNX + `Image type:` + 400-word `Visible
text:`), 74.5% key facts (parity with the 160-word reference exact). "Matched" is the length-matched comparison.

- **A0** (`plan_a0_tune_misses.json`): 114 of 447 key-fact groups missed. 70.2% are an object or subject left out,
  13.2% image type or style, 7.9% UI or chart detail, 6.1% colour, 1.8% visible text, 0.9% a count. Weakest kinds:
  AI-generated images 51.9%, game UI 62.0%; the rest 75.5-84.0%. Text is not where the misses are.
- **A1** (`plan_a1_tune_screen.json`): **no arm advances.**

  | Arm | Raw pts (95% CI) | Matched pts (95% CI) | Median s | Words |
  | --- | --- | --- | --- | --- |
  | LFM3 q8, 512 tokens, no thinking | -5.1 (-9.3, -1.3) | +2.9 (-1.1, 6.9) | 5.4 | 46 |
  | LFM3 q8, 1024 tokens, no thinking | -6.7 (-10.6, -3.0) | +0.2 (-4.0, 4.3) | 7.9 | 48 |
  | Gemma 4 UD-IQ2_M, 720 px | -7.4 (-11.2, -3.8) | -13.2 (-17.3, -9.2) | 11.6 | 138 |

  LFM3 is level per word but says half as much, so it names fewer facts.
- **A1b / A2** (`plan_a1b_a2_tune_screen.json`, LFM3 q8 512, longer default prompt): full default prompt +1.6 raw
  (CI -2.3, 5.3) but -12.1 matched; CLIP-routed prompts (A2, floor 0.75: 28 screenshot, 11 chart, 9 document, 72
  photo/art) +2.5 raw (CI -1.5, 6.2), -10.7 matched, ~15 s median. A2 vs the full default prompt +0.9 raw (CI -0.9,
  2.7), charts -4.0: **fails** (needs no kind below -2). Neither went to CHAIR. A2's CLIP calibration
  (`plan_a2_clip_calibration.json`) reproduced the shipped type line exactly; specialised routes were right 76.7% of
  the time.
- **A5** (`plan_a5_deep_screen.json`, LFM3 q8 512 with 128 thinking tokens): 73.6% vs shipped `deep` 78.5%, -4.9 raw
  (CI -9.8, -0.2), -11.4 matched, 36.05 s median (cap 35 s), 12 looping captions vs 1, 363 words vs 146. **Fails.**
  The `Image type:` line on shipped `deep`: +0.9 (CI 0.0, 2.1) on these 120 seen images; a fresh round is still
  needed before it ships (Lagging_Tools `CAP-4`).

So A1, A2 and A5 are closed on this evidence; A3/A4 (SAM 3 checks) were never run.

### Implementation & pre-registration details

- **A0 data hygiene:** Do not sort misses on the 280 held-out confirm images if those misses guide A2 prompts or A5 choices; use the 120 tune set only (or treat the 280 as seen and require the shared fresh round for every gate).
- **A1 baseline parity:** Baseline reproduction must include the shipped `Image type:` line and 400-word `Visible text:` line ([`tools/text.py`](../../src/fusion_vision_mcp/tools/text.py#L281-L320)). Check `caption(region=...)` and `caption(verify_text=true)` before shipping.
- **A2 CLIP ordering & calibration:** Currently [`tools/text.py`](../../src/fusion_vision_mcp/tools/text.py#L291-L307) runs CLIP *after* captioning and [`analysis.image_type_lines`](../../src/fusion_vision_mcp/analysis.py#L1106-L1110) discards probabilities. A2 moves CLIP before captioning (preserving graceful fallback to the default prompt if CLIP fails to load, and specifying behavior when `image_type=False` or `region` is set). Because CLIP's top type agreed with the labelled kind only 69% of the time on round 21 ([`constants.py`](../../src/fusion_vision_mcp/constants.py#L242)), run a free offline calibration of accuracy vs probability floor first, and pre-register the complete mapping from all 24 `CAPTION_IMAGE_TYPES` to the 4 prompt buckets + the 4 prompt strings before any A2 caption run.
- **A3/A4 noun extraction, SAM 3 caching, and fallback:**
  - Pre-register a deterministic boxable-noun extractor and abstract/layout stoplist (e.g. `"background"`, `"left side"`, `"section"`) tested on generalist captions, not just COCO-80.
  - Extend [`Sam3Detector`](../../src/fusion_vision_mcp/sam3.py#L45-L54) to encode the image once and reuse vision features across all text prompts for that image; otherwise checking ~8 nouns pays 8× ~7 s on CPU.
  - If gated `facebook/sam3` cannot load, mark `verify_objects` skipped/unavailable — **never** silently fall back to Grounding DINO (which boxes absent objects ~66% of the time).
  - Define the merged return dict when both `verify_text=true` and `verify_objects=true` are passed.
  - On generalist screenshots and game UI (where SAM 3 recall is only 40–56%), measure and report how often `verify_objects` falsely flags real UI elements.

---

## Cross-tool LFM2.5-VL-3B ONNX retirement gate

In [`__init__.py`](../../src/fusion_vision_mcp/__init__.py#L235-L240), a single `lfm_onnx` proxy serves `caption`, `query_image`, `count_objects` (`lfm_check`, `count_agreement`, `vqa_count_estimate`), **and `ocr(lfm_read=true)`** ([`analysis._lfm_extra`](../../src/fusion_vision_mcp/analysis.py#L1083-L1103)).

- **Before retiring `LFM2.5-VL-3B-ONNX`:** Run a non-inferiority gate on VisionBench `ocr_blur_lfm_confirm.py` (real-blur key phrases 62.2%, Gaussian-2, TextVQA 68.5%, text-free empty invariant, latency) and `count_gate_vqa_estimate.py` ([`analysis.vqa_count_estimate`](../../src/fusion_vision_mcp/analysis.py#L822-L832)) so one LFM3 ONNX bundle replaces LFM2.5 cleanly rather than keeping both loaded.
- **Staggered shipping:** If Plan A1 ships before Plan B or `ocr(lfm_read)` is gated, keep separate proxies in `app_lifespan` until all consumers are migrated, and update `CAPTION_MODELS` / `--caption-model` ([`constants.py`](../../src/fusion_vision_mcp/constants.py#L235), [`cli.py`](../../src/fusion_vision_mcp/cli.py#L70-L78)). Also note `batch_analyze_images` `operation="caption"` ([`analysis._dispatch`](../../src/fusion_vision_mcp/analysis.py#L1320-L1321)) currently routes to Florence-2.

---

## Order and working rules

1. **Stage 0**, then stop for the user's go-ahead.
2. **Screens on cached data** (`A0`, `A1` screen): no new images, queued for when the user is away. Then stop and report.
3. **One shared fresh round** from the worker for whatever survived across Plans A, B, and C: captions' key facts, questions, counts, and checked-absent objects on the same images, with the user's blind spot-check.
4. **Gates, then ship** one change at a time.

Rules and scripts are written with Opus 5.5 in a fresh session; runs and ports with Sonnet 5.5. Rules are committed before each run, no run is started that cannot change a decision, commits are staged by path, and nothing is pushed without checking `origin/main..HEAD` first.

**Deferred, for the user to decide:** fine-tuning LFM3 (Liquid ships single-GPU recipes) for counting or captions. It waits on the "good" bar and on the GPU crash risk.

---

## Not repeated (closed, with the reason)

`Also visible:` from Florence-2 regions; rewriting caption prose against OCR; image type guessed by the captioner; `LFM2.5-VL` transcription inside `caption`'s text line.

---

## Verification

- Stage 0 produces a table of seconds (median/p90) and memory (resident and peak) per arm; the split stop rule is checked against it.
- Every screen reproduces the shipped baseline from cached replies before scoring a new arm, so a port error shows up as a baseline mismatch.
- Shipped steps: parity script on cached replies, `ruff` + `mypy`, unit tests (`--ignore=tests/test_server.py`) and `tests/test_server.py` for touched tools, torch-free import check, `server_status` check confirming both `MODEL_MEMORY_GB` and `MODEL_RESIDENT_GB`, plus updates to tool docstrings, `manifest.json`, `server.json`, `README.md` tiers, `README_DETAILED.md`, `CLAUDE.md`, `cli.py` / `constants.py` enums, and `frontier_capability_gaps.md`.

---

## Sources

- https://www.liquid.ai/blog/lfm3
- https://huggingface.co/LiquidAI/LFM3-VL-2B and https://huggingface.co/LiquidAI/LFM3-VL-2B-ONNX
- https://github.com/Liquid4All/onnx-export (`src/liquidonnx/lfm3_vl/session.py`)
- https://arxiv.org/html/2510.27164v1 (detector-checked captions)
- https://arxiv.org/html/2605.01733 (GEASS)
