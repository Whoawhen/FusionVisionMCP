# Potential Chinese Models, Lightweight Libraries, and Runtimes (Research & Screens, 2026-12-19 / 20)

Status (2026-12-20): **all screens complete**, plus a UD-Q4_K_XL comparison for Qwen3.5-4B (§5.14) and Qwen3-VL-4B inclusion tests on round 34 VQA and presence (§5.15). Handoff Steps A–D are done. Six extra candidates were screened overnight: `Qwen3-VL-2B`, `MiniCPM-V-4`, `DeepSeek-OCR`, `dots.ocr`, `InternVL3.5-4B` and `Qwen3-VL-8B`. Detector-cropped table runs were added, and the final decision matrix is in §7. Every GGUF run was uncontended, CPU-only, `t=12`, with 0 errors. These are **screens only**: small slices of seen sets, with no fresh round and nothing shipped. The artifacts are in `C:\AI\Workbench\handoffs\chinese_models_screen\`. This document evaluates what relaxing FusionVisionMCP's standing rule against Chinese-developed models (2026-10-08 / 2026-10-21 — no Chinese-developed models or Chinese base models in new work) could realistically buy on the current scorecard, prioritizing **fast, lightweight models, pure-ONNX libraries, CPU runtimes, and heavy-quant trade-offs**.

It does **not** change the rule or any shipped code. No existing tracked file in `FusionVisionMCP` or `VisionBench` was modified.

## 0. Outcome (2026-12-20): the ship gates ran, nothing shipped

The user relaxed the rule to a preference and ship-tested every candidate with potential
([Chinese_Models_Gate_Plan.md](Chinese_Models_Gate_Plan.md)).

**What cleared a gate.** Only G7, Qwen3-VL-4B taking `count_objects`' two LFM2.5 prompts. Its gains were small (flat
absent objects 93 vs 88), and it was not shipped.

**What failed:**
- Qwen3-VL-4B on `query_image` (round 32): +5.6 overall, but object −15.3, yes/no −5.2 and no_text −2.6.
- PaddleOCR-VL on charts: 65.5% of values right, under the 75% bar, though +32 over LFM2.5.
- DeepSeek-OCR behind Heron on tables: 8 right vs 7.
- Qwen on `measure_framing`'s busy hint: 65.7 vs 75.2 balanced.

**Retirements:** none. LFM2.5 ONNX stays for `query_image` and `caption`, and Moondream2 stays for the busy hint.

**Beyond the Chinese models already shipped, allowing more did not help on the current bars.** What the screens and
gates did show is where the shipped models are weakest, which matters whatever the origin of the next candidate:
- text questions and screenshots (Qwen +16 / +17);
- presence (false yes 2–4% vs 18–42%);
- chart values (33% read);
- heavy blur.

The section 1 to 7 figures below are the screens, kept as they were.

## 1. Bottom line

These figures come from screens: slices of 20 to 90 items from seen sets. Each would need a fresh round before any decision.

1. **Relaxing the rule would buy clear wins in three slots, and nothing in counting.** Per slot, against shipped:
   - **`query_image`:** `Qwen3-VL-4B` (Apache-2.0, 6.1 GB peak, 6.4 s median) scores **87.5% vs 81.2%** on 80 r29 questions. False premise is **95.0 vs 75.0**, text 66.7 vs 61.1, and "there is no text" 90.9 vs 72.7. **It held on 916 unseen round 34 questions under shipped's own routing: 87.7% vs 83.3%, +4.4 with a CI of 1.7 to 7.0, and false premise 88.6 vs 74.7.** Asked plain "Is there X?", it said yes to 2.3% of absent things on round 39 (shipped 17.6%, `verify_presence` 6.9%) and 4.4% on C4 (shipped 41.9%). It costs recall on C4 (92.6 vs 98.3) and loses on colour (−5.1) and position (−3.6) (§5.15).
   - **Real tables:** `DeepSeek-OCR` (MIT, 3B, 5.8 GB) behind Heron gets **9/20 right with 0/10 false tables**, against `H1`'s **7/20**. On its own it gets 10/20 with 1 false table.
   - **Real charts:** `PaddleOCR-VL-1.8` (Apache-2.0, 0.9B, 2.3 GB) gets **70.0% of values and 45% of charts fully right**. On the same 20 charts LFM2.5 gets 37.0% / 20% and DePlot 33.7% / 20%; the bar is 75% / 50%.
   - **Heavy blur:** `PaddleOCR-VL-1.8` fused with PP-OCR reads **66.7% of heavy-blur phrases**, against shipped's **29.2%** and Gemini's 95.8%. It hallucinates text on 2 of 10 text-free images. `Qwen3-VL-4B` fused reads 54.2% and hallucinates on none.
2. **No candidate replaces the shipped counter.** On flat 6+, `Qwen3-VL-4B` gets 51.1% against shipped `C1`'s 40.0%, but it loses badly on absent objects (67.7 vs 100) and vector charts (37.3 vs 51.0). On r33 photos it gets 60.0% against P2's 75.0%. `Qwen3-VL-8B` ties r33 at 75.0 and reaches 86.7 on the vector-chart extra set (shipped 70.0). However, it peaks at **10.4 GB** with **9.0 s** VQA, over both bars, and it still misses absent objects (93.5 vs 100). `InternVL3.5-4B` counts positives well (8/10, `dense_grid30` = 30 exactly) but fails the negatives (5/8 literal).
3. **One Qwen3-VL-4B could plausibly consolidate LFM2.5's jobs, but not LFM3's.** At 6.1 GB peak against LFM2.5 ONNX's 8.7 GB:
   - It beats LFM2.5 on VQA (+6.3) and charts (51.2 vs 37.0 frozen; 56.9 vs 44.8 transpose-tolerant).
   - On blur, as an `lfm_read` stand-in, it reads 68.8% fused (54.2% heavy) and stays empty on all text-free images.
   - It ties photo OCR at 82.5%.
   - It does **not** count well enough to replace LFM3's C1, and it is slow on tables (48 s).
4. **Scale floor: `4B Q4_K_M` holds for VQA as well as counting.**
   - The 2B and 2-bit models fall below shipped on VQA: `Qwen3.5-2B` 73.8%, `Qwen3-VL-2B` 73.8%, `Qwen3.5-4B UD-IQ2_M` 80.0%.
   - `MiniCPM-V-4.7-1B` is the exception at 82.5%, but at 9.25 s.
   - Going up to `Qwen3-VL-8B` buys no VQA gain over the 4B (87.5 both, premise 100 vs 95) and costs 10.4 GB.
5. **OCR specialists are uneven, and every one needs a gate.**

   | Specialist | Heavy blur, fused | All blur, fused | Text-free hallucinated | Tables |
   | --- | --- | --- | --- | --- |
   | `GLM-OCR` | 50.0% | 71.0% | 6/10 | 10/20 whole page (2 false); 8/20 behind V3 |
   | `PaddleOCR-VL` | 66.7% | — | 2/10 | 3/20 whole page; 6/20 behind V3 |
   | `DeepSeek-OCR` | 41.7% | — | 10/10 | 10/20 whole page (1 false); 9/20 behind Heron (0 false) |
   | `dots.ocr` | 20.8% | — | 0/10 | 9/20 whole page (2 false) |

   - **`GLM-OCR`** is the best all-round blur reader.
   - **`PaddleOCR-VL`** is the best on heavy blur and charts, but on a whole page it turns everything into a table (7/10 false tables).
   - **`DeepSeek-OCR`** is the best table reader, but it hallucinates text (scene descriptions, loops) on every text-free image.
   - **`dots.ocr`** reads nothing on heavy blur (0.0% model-only) and is slow (27 s).
   - **No OCR specialist beats shipped on photo OCR (r22, 82.5%).**
6. **Pure-ONNX `PP_DOC_LAYOUTV3` (Apache-2.0, 125 MB, 0.5 s per page) is a better table *finder* than Heron** (17/20 vs 13/20), but it lets in 2/10 non-table pages. Every reader scored more tables right behind it than behind Heron, but also returned 1 false table where Heron's crops gave 0. `RapidTable` (`SLANet_plus`) loses to Table Transformer (4/13 vs 7/13).
7. **Several models stay excluded on licence grounds whatever happens to the rule:**
   - `THU-MIG/yoloe`: AGPL-3.0.
   - `IDEA-Research/Rex-Omni`: IDEA License 1.0.
   - `HunyuanOCR`: EU, UK and South Korea ban, plus MAU caps.
   - `Depth Anything` Large and Giant: CC-BY-NC-4.0.
   - `Q-Align`: S-Lab licence.

## 2. Where the scoreboard stands (2026-12-19)

Incorporating phase-11 run #5 (2026-12-16, seen set), Wave A Gemini comparisons (`frontier_capability_gaps.md`), and the 2026-12-18 / 2026-12-19 results from `Improvement_Plan_2026-12-18.md`, `Lagging_Tools_Improvement_Plan_2026-12-18.md`, and `Handoff_And_Specialists_Plan.md`:

| Weak spot / capability | Shipped result | Frontier / bar | Gap | Recent Dec 18–19 status |
| --- | --- | --- | --- | --- |
| `count_objects`, flat 6+ | **40.0%** (r35) | Gemini 95.6% | **−55.6 pts** | `stage0_flat_geometry` **STOP** (2026-12-18: pos 9/10→6/10, 20.2 s) |
| `count_objects`, vector charts | **51.5%** (r35) | Gemini 98.5% | **−47.0 pts** | Closed with flat geometry until Track M brings a model |
| `ocr`, heavy blur | **29.2%** heavy (`62.2%` all blur) | Gemini 95.8% heavy (`97.1%` upper bound) | **~−35 pts** (`−66.6` heavy) | `degraded_text` **FAIL** (2026-12-19); restorers closed |
| `count_objects`, photos | **64.5%** (r33 P2 replay) | Gemini 86.6% (absent 63.2 vs 93.1) | **−22.1 pts** | `x1_count_calibrator` **FAIL** (2026-12-19: top bin 92.4%) |
| `query_image` overall | **81.2%** strict r29 (`85.2%` cont.) | Gemini 94.2% strict | **−13.0 pts** | `answer_confidence` **CONFIRMED** on r34 (21.2% @ 95.4%) |
| `query_image`, text questions | **71.0%** (`67.3%` r29) | Gemini 92.7% r29 | **−25.4 pts** (r29) | Miss split / extractor pending (Plan 2a/2b) |
| `ocr`, photos (TextVQA) | **78.6%** (r22 confirm) | Gemini 87.0% | **−8.4 pts** | `unread_regions` **FAIL** (2026-12-19: 6.4% located); `winocr` out |
| `ocr`, artwork / illustrations | **17.9% / 51.3%** key phrases | — | large | Weakest run #5 kinds |
| Real-world tables | `aggressive` **48.3%** right (`23.5%` partial) | frontier reads most | large | TableFormer & Granite-Docling failed; TableReadLab tied 15 vs 15 |
| Real charts (`charts_round46`) | LFM2.5 **35.1%** val / DePlot **30.5%** | bar 75% / 50% | large | DePlot **FAIL** every bar (2026-12-18) |
| UI-element detection | `detect_objects` **40.2%** app/web, **55.0%** game UI | — | missing specialist | ShowUI / UGround excluded (Qwen2-VL base); OmniParser AGPL |
| `measure_framing` (retire Moondream2) | Moondream2 seeded | — | parity blocker | LFM2.5 & LFM3 both failed |
| `defect_probe` | 41.7–44.8% sens / 84.1–87.5% spec | mixed | sensitivity lags | `anatomy_pose_stage0` **STOP** (2026-12-19: +4.5 vs +8) |
| Image diff | — | <= 5% false alarms | missing | DINOv2 & DINOv2-registers **FAIL** (2026-12-19: 8–33% FA) |
| Masks / cutouts (`masks=true`) | SAM2 RLE **0.808 / 0.803** IoU | — | 1a **SHIPPED** | Soft-edge matting (1b), depth, SVG still open |
| Depth / normals / multilingual / handwriting | none | — | missing | Depth Anything barred; PP-OCR multilingual barred |
| Latency (run #5 median / p90) | count 15.4/24.6 s, cap 14.9/23.3 s, ocr 9.9/21.2 s | VQA <= 8 s, <= 8.5 GB | slow tools | Track S profile pending |

## 3. Candidate landscape, lightweight libraries & license audit

Verified against Hugging Face API metadata, model card READMEs, and published benchmarks on 2026-12-19.

### 3.1 General VLMs (counting, grounding, VQA, charts, UI, OCR fallback)

| Model | Maker / Base | Params | License | Key published / claimed strengths | CPU runtime / GGUF | Weak spots targeted |
| --- | --- | --- | --- | --- | --- | --- |
| **Qwen3.5-4B** | Alibaba | ~4B (hybrid Gated DeltaNet) | **Apache-2.0** | `CountBench` **80.0**, `OCRBench` **75.3–82.5**, `RealWorldQA` **71.8**, `OmniDocBench1.5` **55.9**, native video/image | `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M` **2.55 GB** + `mmproj-F16` 0.63 GB; `UD-IQ2_M` **1.64 GB**) — *pre-downloaded* | Flat 6+/charts, `query_image`, photo counts, UI, `lfm_read`, potentially consolidates LFM2.5+LFM3 |
| **Qwen3.5-2B** | Alibaba | ~2B (hybrid Gated DeltaNet) | **Apache-2.0** | Compact native multimodal sibling of 4B; faster decode & half RAM | `unsloth/Qwen3.5-2B-GGUF` (`Q4_K_M` **1.19 GB** + `mmproj-F16` 0.62 GB) — *pre-downloaded* | Speed/RAM sweet spot vs LFM2.5-VL-3B / LFM3-VL-2B |
| **Qwen3.5-0.8B** | Alibaba | ~0.8B | **Apache-2.0** | Ultra-light (~0.5 GB Q4); ~3.4x faster decode than 2B on edge CPUs (MNN reports) | `unsloth/Qwen3.5-0.8B-GGUF` (`IQ4_XS` 0.46 GB) | Ultra-fast triage / count checks if accuracy holds |
| **Qwen3-VL-4B-Instruct** | Alibaba | ~4B (DeepStack + Interleaved MRoPE) | **Apache-2.0** | Non-thinking instruct, strong `DocVQA` (~0.95 ANLS), `ScreenSpot` UI grounding, `[0,1000]` `bbox_2d` | `Qwen/Qwen3-VL-4B-Instruct-GGUF` (`Q4_K_M` **2.33 GB** + `mmproj-Q8_0` 0.42 GB) — *pre-downloaded* | Flat 6+/charts, `query_image`, UI grounding, real tables/charts, `measure_framing` |
| **Qwen3-VL-2B-Instruct** | Alibaba | ~2B | **Apache-2.0** | Official compact grounding/VQA model | `Qwen/Qwen3-VL-2B-Instruct-GGUF` (`Q4_K_M` **1.03 GB** + `mmproj-Q8_0` 0.41 GB) | Fallback if 4B exceeds VQA 8 s bar |
| **MiniCPM-V-4.7-1B** | OpenBMB | ~1B | **Apache-2.0** | Early **4x intra-ViT visual token compression** for fast CPU prefill | `openbmb/MiniCPM-V-4.7-1B-gguf` (`IQ4_XS` **0.59 GB** + `mmproj-f16-4x` 0.84 GB) — *pre-downloaded* | Ultra-fast VQA / `lfm_read` / `measure_framing` |
| **MiniCPM-V-4 / 4.5** | OpenBMB | ~4.1B / ~8B (SigLIP2 + MiniCPM4/Qwen) | **Apache-2.0** *(check 4.5 card)* | Strong OCR & video; official GGUFs (`Q4_K_M` 2.04 GB / 4.68 GB) | `openbmb/MiniCPM-V-4-gguf` | Alternative 4B VLM if Qwen fails |
| **InternVL3.5-2B / 4B** | OpenGVLab (Shanghai AI Lab) | ~2.3B / ~4.7B (Qwen backbone) | **Apache-2.0** | Cascade RL + Visual Resolution Router (ViR) | Community GGUFs; no official HF GGUF | General VQA / reasoning |
| **Ovis2.5-2B** | AIDC-AI (Alibaba) | ~2B | **Apache-2.0** | Native-res vision alignment | No major HF GGUF yet; heavy native-res CPU prefill | Document/scene perception |

### 3.2 OCR, document & table specialists

| Model | Maker | Params | License | Published benchmarks | CPU runtime / GGUF | Status / caveat |
| --- | --- | --- | --- | --- | --- | --- |
| **GLM-OCR** | Zhipu (`zai-org`) | **0.9B** (0.4B CogViT + 0.5B GLM) | **MIT** | **94.62** OmniDocBench v1.5 (#1 at release); prompts: `"Text Recognition:"`, `"Table Recognition:"`, `"Formula Recognition:"` | `ggml-org/GLM-OCR-GGUF` (`Q8_0` **0.89 GB** + `mmproj-Q8_0` 0.45 GB) — *pre-downloaded & partially screened* | **Strong heavy-blur signal (+16.6 to +20.8 pts)** |
| **PaddleOCR-VL-1.8** *(1.6/1.5)* | Baidu | **0.9B** | **Apache-2.0** | **97.44** OmniDocBench v1.6, **94.67** Real5-OmniDocBench, **91.18** Wild-OmniDocBench; prompts: `"OCR:"`, `"Table Recognition:"`, `"Chart Recognition:"`, `"Spotting:"` | `PaddlePaddle/PaddleOCR-VL-1.8-GGUF` (0.87 GB + 0.82 GB `mmproj`) — *pre-downloaded* | Top candidate for blur, real tables, real charts, multilingual OCR |
| **DeepSeek-OCR / -2** | DeepSeek | ~3B | MIT (verify v2) | Visual token compression (`Gundam` tiling) for dense pages | `ggml-org/DeepSeek-OCR-GGUF` (`Q8_0` 2.91 GB + 0.42 GB) | Larger/heavier than GLM-OCR & PaddleOCR-VL |
| **dots.ocr** | RedNote HiLab | 1.7–3B (Qwen2.5-VL base) | **MIT** | Strong 100+ language HTML table + JSON bbox parsing | Community GGUFs | Alternative document parser |
| **HunyuanOCR** | Tencent | ~1.1B | **Restricted** *(Tencent Hunyuan Community License)* | Strong HTML tables + spotting; upstream `llama.cpp` support | `ggml-org/HunyuanOCR-GGUF` (`Q8_0` 0.54 + 0.68 GB) | **EXCLUDE: forbids commercial use in EU, UK, South Korea + MAU caps** |

### 3.3 Fast pure-ONNX libraries & pipelines (in-process, zero `llama-server`!)

| Library / model | Maker | Size | License | CPU speed | Empirical / notes |
| --- | --- | --- | --- | --- | --- |
| **RapidTable (`SLANet_plus`)** | Baidu / RapidAI | **7.4 MB** ONNX | **Apache-2.0** | **0.10 s** / Heron crop (*measured*) | **Screened below**: fast, but **4/13** right vs shipped Table Transformer **7/13** |
| **RapidLayout (`PP_DOC_LAYOUTV2` / `V3`)** | Baidu / RapidAI | **204 MB / 124.5 MB** ONNX *(INT8 ~34 MB exists for `PP-DocLayout-L`)* | **Apache-2.0** | **0.345 s / 0.493 s** per page (*measured*) | **Screened below**: `V3` finds **17/20** real tables vs Heron **13/20** (+4 recovered), `2/10` neg @0.65 |
| **PP-StructureV3** | Baidu | <100M combined | **Apache-2.0** | fast ONNX/Paddle CPU | Modular layout + table + formula + seal pipeline |
| **UNITable** *(in RapidTable)* | — | heavy Transformer | Apache-2.0 | slow on CPU | PyTorch/GPU-oriented; skipped for CPU |

### 3.4 UI grounding & missing capabilities (currently blocked or license-barred)

| Model | Maker / Base | Params | License | Verdict even if no-Chinese rule were relaxed |
| --- | --- | --- | --- | --- |
| **UI-TARS-1.5-7B** | ByteDance Seed / Qwen2.5-VL | 7B | Apache-2.0 | Heavy for CPU (~4.5+ GB Q4, likely slow); prefer testing `Qwen3-VL-4B` first |
| **UGround-V1-2B** | OSU / Qwen2-VL | 2B | Apache-2.0 weights *(CC-BY-NC-SA data)* | Lightweight UI grounding option; currently excluded solely for Qwen2-VL base |
| **ShowUI-2B** | NUS / Qwen2-VL | 2B | MIT | Lightweight UI grounding option; currently excluded solely for Qwen2-VL base |
| **Depth Anything V2 Small / DA3-SMALL / DA3-BASE** | ByteDance / HKU | 24.8M / 34.3M / 120M | **Apache-2.0** *(Large/Giant are **CC-BY-NC-4.0**!)* | **Best technical fit** if Track N adds depth/normals (clean ONNX/HF CPU, tiny footprint) |
| **BiRefNet** | ZhengPeng7 | ~200M | **MIT** | High-res dichotomous segmentation / cutouts (Track N 1b alternative to `pymatting`) |
| **ViTMatte** | HUST | 25.8M–100M+ | **Apache-2.0** | Trimap-based alpha matting (hair/fur edges) |
| **Q-Align / Q-ReAlign** | NTU / SJTU / SenseTime | 0.8B–9B | **S-Lab License** | **Check carefully:** academic/research-oriented license, not Apache/MIT |
| **THU-MIG/yoloe** | Tsinghua (on Ultralytics) | small/medium/large | **AGPL-3.0** | **EXCLUDE:** strong copyleft (same bar as OmniParser) |
| **IDEA-Research/Rex-Omni** | IDEA Research (Qwen base) | 3B | **IDEA License 1.0** | **EXCLUDE:** custom/restricted license; strong counting/grounding paper (`arXiv:2510.12798`) |

### 3.5 Lightweight CPU inference frameworks on x86 Windows

| Framework | Origin / License | x86 Windows CPU reality | Fit for FusionVisionMCP |
| --- | --- | --- | --- |
| **`llama.cpp` (GGUF)** | Open (MIT) | First-class AVX2 / AVX-512 / AMX kernels; `llama-b13132` already installed on `C:\AI\Tools\llama-b13132` (must enforce `-ngl 0 --no-mmproj-offload`!). Broadest VLM + quant ecosystem (`IQ1`–`Q8`). | **Best runtime for screening & any GGUF VLM**, though subprocess lifecycle needs wrapping in `MemoryManager`. |
| **ONNX Runtime (+ OpenVINO EP)** | MS / Intel (MIT / Apache-2.0) | In-process Python, zero subprocess overhead, already powers LFM2.5, LFM3, PP-OCRv6, MUSIQ. | **Best shipping architecture** for pure-vision / OCR / layout / depth models (`RapidLayout`, `Depth Anything`). |
| **Alibaba `MNN` (`mnn-llm`)** | Alibaba (Apache-2.0) | Has Windows x64 CMake build, AVX2 paths, and `pip install MNN` + `mnn_convert`. Its publicized **1.5–2.3×** speedup over `llama.cpp` is primarily from **ARM NEON/DotProd/SVE** mobile assembly — on x86 AVX2 desktop CPUs it is competitive on `<3B` models with tight memory reuse, not a dramatic jump over `llama.cpp`. | **Worth watching only for `<3B` models** if `llama.cpp` RAM/latency misses by a narrow margin. |
| **Tencent `ncnn` (`ncnn_llm`)** | Tencent (BSD-3) | Legendary AVX/AVX-512 micro-kernels for CNN/ViT encoders and zero dependencies, but `ncnn_llm` is much less mature/ubiquitous for autoregressive VLM serving than `llama.cpp`. | Good only for standalone encoders, not general VLMs. |

## 4. Lightweight scale & heavy-quant trade-off (`UD-IQ2_M` vs `Q4_K_M` vs 1B–2B)

- **Literature + prior project failure:** Unsloth Dynamic 2.0 (`UD-IQ2_M`) protects text layers with `imatrix`/KL profiling, yet degrades dense OCR, charts, and spatial grounding. `Gemma 4 E4B UD-IQ2_M` previously failed Plan A1 (`-13.2` matched, `15/120` loops), C0 (`3/8` & `5/8` neg, `0.17` IoU), and B1 (`7/20` parse errors) (`Future_Ideas/archive/gemma_4_e4b_iq2_xxs_iq2_xs_cpu_vision_guide.md`).
- **Confirmed empirically here on Qwen3.5 (2026-12-19, uncontended C0 + Stage 0):**
  - `qwen35_4b` **`Q4_K_M`** (`5.8 GB` peak): `literal` **`7/10` pos, `7/8` neg, `0.802` IoU, `dense_grid30 = 25`**, VQA `11.11 s`.
  - `qwen35_4b_iq2` **`UD-IQ2_M`** (`3.4 GB` peak): saves `2.4 GB` RAM with **no speed gain** (VQA `11.07 s`, OCR `13.41 s` vs `10.74 s`), and **grounding/counting collapsed** (`5/10` pos, `6/8` neg, **`0.658` IoU [−0.144]**, **`dense_grid30 = 1`**, `2` parse errors).
  - `qwen35_2b` **`Q4_K_M`** (`3.2 GB` peak): fast VQA (`7.52 s`) & caption (`9.41 s`), **but collapses on multi-object box grounding** (`1/10` pos, **`0.424` IoU**, **`dense_grid30 = 0` [`hit_cap`]**, `2` literal / `4` fixture parse errors).
  - **Verdict, confirmed by VQA (2026-12-20):** `4B Q4_K_M` is the floor for both box-grounded counting and VQA. On 80 r29 questions, against shipped's 81.2%:
    - `qwen35_4b_iq2` (`UD-IQ2_M`) scores **80.0%**, with false premise down to 65.0 and "no text" to 54.5. It gives no speed gain (11.9 s).
    - `qwen35_2b` scores **73.8%** (premise 45.0, no text 27.3).
    - `qwen3_vl_2b` scores **73.8%**, though it is the fastest at 1.77 s.
    - `minicpm_v47_1b` (1B, `IQ4_XS`) is the one small model at or above shipped, at **82.5%**, but takes 9.25 s.
  - **Unsloth's recommended `UD-Q4_K_XL` doesn't help Qwen3.5-4B either (2026-12-20, §5.14).** Against plain `Q4_K_M` it saves 0.4 GB, is no faster, and scores lower on VQA (83.8 vs 86.2) and r33 counts (42.5 vs 50.0). Dropping to `-t 8` makes it slower on an idle machine. Qwen3-VL-4B stays ahead on both accuracy and speed.
  - **Going up to 8B doesn't pay.** `qwen3_vl_8b` (Q4_K_M) matches the 4B on VQA (87.5) and gains on vector-chart counting (+36.7 over the 4B). It costs 10.4 GB peak and 9.0 s VQA, over both bars.

## 5. Empirical screen results (2026-12-19 / 20)

### 5.1 Runtime & contention log

- **Pure-ONNX screens (`RapidTable`, `RapidLayout`)** ran while the sibling Surya worker (`benchmarks/wave_b_surya_screen.py`, PID `54984`) was active (2.4–12.16 GB RAM, 14–22 cores). Their latency figures are `[contended]`.
- **All GGUF results in §§5.4–5.6 below ran uncontended** after Surya finished (`11.6–15.1 GB` free RAM, `contended: false`, **`t=12`** threads). Strict CPU-only verified on every launch (`C:\AI\Tools\llama-b13132\llama-server.exe`, port `8796`, `-ngl 0 --no-mmproj-offload`, `CUDA_VISIBLE_DEVICES=""`, stderr `offloaded 0/... layers to GPU`).
- **Artifacts & resumable handoff:** `C:\AI\Workbench\handoffs\chinese_models_screen\` (`results/*.json`, `rows/*.jsonl`, `HANDOFF.md`).

### 5.2 Pure-ONNX `RapidTable` (`SLANet_plus`, 7.4 MB, Apache-2.0) vs shipped `H1`

Same 20 real `tables_round45` tables (10 `partial`, 10 `grid`, seed `20261219`), cached `PP-OCRv6` spans, verbatim `tables_round43_gate._score_unboxed`. Source: `results/rapid_table_slanet_plus_tables.json`.

| Arm | Load / median | Found (of 20) | Shape OK | Right (all 20) | Right (of returned) | Partial right | Grid right |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Shipped `H1`** (`Heron` + `Table Transformer`) | cached | 13/20 | 9/20 | **7/20 (35.0%)** | **7/13 (53.8%)** | 4/5 ret | 3/8 ret |
| `RapidTable` (`SLANet_plus`, full page) | 0.66 s / **0.128 s** | 20/20 | 1/20 | 0/20 (0.0%) | 0/20 (0.0%) | 0/10 | 0/10 |
| `RapidTable` (`SLANet_plus`, Heron boxes) | 0.66 s / **0.100 s** | 13/20 | 7/20 | 4/20 (20.0%) | 4/13 (30.8%) | 2/5 ret | 2/8 ret |

### 5.3 Pure-ONNX `RapidLayout` (`PP_DOC_LAYOUTV2` / `V3`, Apache-2.0) vs shipped `Heron`

Same 20 real `tables_round45` tables + 10 real negatives. Source: `results/rapid_layout_tables.json`.

| Model | Size / load / median | Thresh | Pos found (of 20) | Partial (of 10) | Grid (of 10) | Heron-missed recovered | Neg false tables (of 10) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Shipped `Heron`** | ~0.4 GB res | 0.65 | 13/20 (65%) | 5/10 | 8/10 | — | **0/10 (0%)** |
| `PP_DOC_LAYOUTV2` | 204 MB / 20.15 s / **0.345 s** | 0.50 / 0.65 | 16/20 (80%) | 7/10 | 9/10 | +3 | 3/10 / 2/10 |
| **`PP_DOC_LAYOUTV3`** | 124.5 MB / 8.61 s / **0.493 s** | 0.50 / 0.65 | **17/20 (85%)** | **7/10** | **10/10** | **+4** | 2/10 (20%) |

*Threshold note (illustrative only):* all 17 `PP_DOC_LAYOUTV3` positives scored `0.844–0.984`; the two negatives were `r69` (`0.706`) and `r81` (`0.953`).

### 5.4 Uncontended Stage 0 — All 7/7 pinned GGUFs (`t=12`, 0 GPU offload, 0 errors)

| Model | Params / quant | Peak RAM | Load | VQA med | OCR med | Cap med | Banner | Loops / Giraffe fail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`qwen3_vl_4b`** | 4B `Q4_K_M` + `Q8_0` mmproj | **6.1 GB** | 4.10 s | **2.89 s** ✅ | **1.30 s*** ✅ | 17.07 s | 3.83 s | 0 / 0 |
| **`qwen35_2b`** | 2B `Q4_K_M` + `F16` mmproj | **3.2 GB** | 2.57 s | **7.52 s** ✅ | 9.30 s | **9.41 s** ✅ | **2.03 s** | 0 / 0 |
| `qwen35_4b_iq2` | 4B `UD-IQ2_M` + `F16` mmproj | **3.4 GB** | 2.60 s | 11.07 s | 13.41 s | 18.14 s | 3.42 s | 0 / 0 |
| `qwen35_4b` | 4B `Q4_K_M` + `F16` mmproj | 5.8 GB | 3.62 s | 11.11 s | 10.74 s | 20.12 s | 3.10 s | 1 / 0 |
| `minicpm_v47_1b` | 1B `IQ4_XS` + `4x` mmproj | **2.3 GB** | 3.10 s | 10.03 s | 9.69 s | **10.13 s** ✅ | 7.03 s | 0 / **1** |
| **`paddleocr_vl_18`** | 0.9B | **2.3 GB** | 4.60 s | — | 9.76 s | — | **2.99 s** | — |
| `glm_ocr` | 0.9B `Q8_0` | **2.2 GB** | 4.68 s | — | 14.35 s** | — | 3.57 s | — |

\*`qwen3_vl_4b` `ocr_median_s=1.30 s` benefited from `llama.cpp` KV prefix caching after `vqa` on the same image; check standalone cold-encode latency in `screen_blur` / `screen_ocr`. \*\*`glm_ocr` had 1 outlier (`117.4 s` on `s76bf5eb77b`). (Earlier contended `glm_ocr` Stage 0 archived as `results/glm_ocr_stage0_contended.json`: banner `6.56 s`, median `22.75 s`.)

### 5.5 Uncontended C0 counting controls — all 4 Qwen variants (`t=12`, `literal` names)

| Model | Quant | Neg held (of 8) | Pos exact (of 10) | `neg_spotted_ball` | `dense_grid30` | `xyxy` IoU | Parse err | Median s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`qwen3_vl_4b`** | `Q4_K_M` | **8/8** ✅ | 5/10 | **1** ✅ | 42 (no cap) | **0.910** | **0** | **1.89 s** |
| **`qwen35_4b`** | `Q4_K_M` | 7/8 | **7/10** ✅ | 0 *(parse err)* | **25** (no cap) | 0.802 | 1 | 10.30 s |
| `qwen35_4b_iq2` | `UD-IQ2_M` | 6/8 | 5/10 | 0 | **1** | 0.658 (−0.144) | 2 | 5.00 s |
| `qwen35_2b` | `Q4_K_M` | 8/8 | **1/10** | 1 | **0** *(hit cap)* | **0.424** | 2 *(4 fix.)* | 2.99 s |

*Fixture ("petal") note:* `qwen3_vl_4b` scored `3/8` neg / `0/10` pos (strict literal naming like SAM 3 / OWLv2); `qwen35_4b` scored `3/8` neg / `5/10` pos.

### 5.6 Uncontended `GLM-OCR` (`0.9B`, `Q8_0`, MIT, `2.2 GB` peak, 0 errors) — full specialist screens

Sources: `results/glm_ocr_blur.json`, `results/glm_ocr_ocr.json`, `results/glm_ocr_tables.json`.

- **Real blur (`25` confirm images, `93` phrases, `10.73 s` median):**

| Split | Images / phrases | `PP-OCR+USM` | Shipped `ocr` (`+LFM2.5`) | `GLM-OCR` alone | `fused_nonempty_ot0` | `fused_ot0` (always) | Gemini ref |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **All 25 confirm** | 25 / 93 | 39.8% | — | **68.8%** | **68.8%** | **71.0%** | — |
| **Heavy blur** *(all 9)* | 9 / 24 | 20.8% | **29.2%** | **45.8%** | **45.8%** | **50.0%** | 95.8% |
| Moderate / mild | 16 / 69 | 46.4% | — | **76.8%** | **76.8%** | **78.3%** | — |

- **Photo OCR (`40` `r22` confirm + `10` `p11_textfree`, `10.74 s` median):** any-answer `GLM-OCR` **`82.5%`** / `fused_ot0` **`82.5%`** / shipped `OT0` **`82.5%`** (exact tie; `>=3` annotators **`70.0%`** all three). **Hallucinated text on `6/10` text-free images** — must stay behind PP-OCR's non-empty gate.
- **Real tables (`20` `tables_round45` real + `10` neg, `16.64 s` median):** found **`19/20`**, shape OK **`13/20`**, right **`10/20 (50.0%)`** vs shipped `H1` **`7/20 (35.0%)`** (`partial` `5/10` vs `4/10`; `grid` `5/10` vs `3/10`). **False tables on `2/10` negatives** (`r63` `[2,2]`, `r66` `[7,2]`; `r75` `[11,1]` excluded) — needs a detector/gate (`Heron` or `PP_DOC_LAYOUTV3`).

### 5.7 Stage 0 for the six extra candidates (2026-12-20, uncontended, `t=12`, 0 GPU layers, 0 errors)

| Model | Maker / licence | Quant | Peak RAM | VQA med | OCR med | Cap med | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3_vl_2b` | Alibaba / Apache-2.0 | `Q4_K_M` + `Q8_0` | 3.4 GB | 1.49 s | 0.84 s | 9.37 s | 1 caption loop, 3 giraffe format fails |
| `minicpm_v4` | OpenBMB / Apache-2.0 | `Q4_K_M` + `f16` | 5.4 GB | 0.66 s | 0.43 s | 13.72 s ✗ | 1 caption loop |
| `internvl35_4b` | Shanghai AI Lab / Apache-2.0 (Qwen3 base) | `Q4_K_M` (bartowski) + `f16` | 6.4 GB | 2.60 s | 1.71 s | 25.11 s ✗ | — |
| `qwen3_vl_8b` | Alibaba / Apache-2.0 | `Q4_K_M` + `Q8_0` | **10.4 GB ✗** | **9.00 s ✗** | 2.79 s | 31.03 s ✗ | over both bars |
| `deepseek_ocr` | DeepSeek / MIT | `Q8_0` + `Q8_0` | 5.8 GB | — | 9.50 s ✗ | — | 3B |
| `dots_ocr` | RedNote / MIT (Qwen2.5 base) | `Q8_0` + `Q8_0` | 4.0 GB | — | **27.81 s ✗** | — | 1.7B |

Stage 0's VQA and OCR medians reuse the KV prefix cache on repeated images. Read the cold latencies off the slot screens below. For example, `qwen3_vl_4b` takes 1.30 s in Stage 0 but 12.1 s on cold r22 OCR.

### 5.8 C0 counting controls: extra candidates (`literal` names; bar: neg >= 7/8 and pos >= 5/10)

| Model | Neg held | Pos exact | `neg_spotted_ball` | `dense_grid30` | `xyxy` IoU | Parse err | Median | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3_vl_8b` | 7/8 | **8/10** | 1 ✅ | 35 | 0.826 | 0 | 5.64 s | passes |
| `qwen3_vl_2b` | **8/8** | 4/10 | 1 ✅ | 6 | 0.747 | 0 | 1.02 s | fails on positives |
| `internvl35_4b` | 5/8 | **8/10** | 0 | **30** (exact) | 0.771 | 1 | 7.41 s | fails on negatives |
| `minicpm_v4` | 0/8 | 0/10 | 0 | 0 (cap) | — | 13 | 1.74 s | no usable boxes |

Under fixture names ("petal"), `qwen3_vl_8b` falls to 3/8 neg and 3/10 pos. That is the same strict literal naming seen on `qwen3_vl_4b`.

### 5.9 Counting accuracy: `qwen3_vl_4b`, `qwen35_4b`, `qwen3_vl_8b` against shipped

`screen_flat` has 90 r35 items; the r33 slice has 40 photos (20 absent, 20 present). Box mode is the model's own boxes; direct is the number it states.

| Slice | `qwen3_vl_4b` box / direct | `qwen35_4b` box / direct | `qwen3_vl_8b` box / direct | Shipped | Gemini |
| --- | --- | --- | --- | --- | --- |
| Flat 6+ (45) | **51.1** / 35.6 | 40.0 / 31.1 | 46.7 / 42.2 | C1 40.0 | 95.6 |
| Vector-chart extra (30) | 50.0 | 53.3 | **86.7** | C1 70.0 | 100 |
| Vector charts, all in slice (51) | 37.3 | 35.3 | **60.8** | C1 51.0 | 98.0 |
| Absent, truth 0 (31) | 67.7 | 71.0 | 93.5 | **C1 100** | 100 |
| r33 photos, all (40) | 60.0 | 50.0 | **75.0** | P2 **75.0** | 95.0 |
| r33 absent (20) / present (20) | 55 / 65 | 25 / 75 | 80 / 70 | 75 / 75 | 95 / 95 |
| Parse errors (flat), median box s | 6, 16.7 s | 9, 18.6 s | 1, 21.4 s | — | — |

All three Qwen models fall short on absent objects. Shipped C1 never sends a 0 to LFM3, which is why it scores 100% there. Any Qwen counter would need the same arrangement: the detector says 0, and the VLM only recounts a non-zero count.

### 5.10 `query_image` VQA, all nine general VLMs (r29, 80 questions, strict)

| Model | Overall | Ordinary (60) | False premise (20) | Text (18) | No text (11) | No object (9) | Count (6) | Median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`qwen3_vl_4b`** | **87.5** | 85.0 | 95.0 | 66.7 | 90.9 | 100 | 100 | **6.36 s** |
| `qwen3_vl_8b` | **87.5** | 83.3 | **100** | **83.3** | 100 | 100 | 66.7 | 10.34 s |
| `qwen35_4b` | 86.2 | 86.7 | 85.0 | 72.2 | 72.7 | 100 | 100 | 14.88 s |
| `minicpm_v47_1b` | 82.5 | 86.7 | 70.0 | 72.2 | 72.7 | 66.7 | 83.3 | 9.25 s |
| `qwen35_4b_iq2` | 80.0 | 85.0 | 65.0 | 72.2 | 54.5 | 77.8 | 66.7 | 11.90 s |
| `qwen35_2b` | 73.8 | 83.3 | 45.0 | 77.8 | 27.3 | 66.7 | 83.3 | 8.37 s |
| `qwen3_vl_2b` | 73.8 | 78.3 | 60.0 | 66.7 | 54.5 | 66.7 | 66.7 | **1.77 s** |
| `internvl35_4b` | 58.8 | 75.0 | 10.0 | 66.7 | 18.2 | 0 | 50.0 | 5.06 s |
| `minicpm_v4` | 57.5 | 76.7 | **0** | 55.6 | 0 | 0 | 83.3 | 0.84 s |
| *Shipped (LFM2.5 + OCR context)* | *81.2* | *83.3* | *75.0* | *61.1* | *72.7* | *77.8* | *83.3* | — |
| *Sonnet / Gemini* | *91.2 / 95.0* | *88.3 / 93.3* | *100 / 100* | *72.2 / 94.4* | *100 / 100* | *100 / 100* | *100 / 100* | — |

The candidates were asked without shipped's OCR context or presence check. `qwen3_vl_4b`'s text score (66.7) might rise with the OCR excerpt in front, but that was not measured. MiniCPM-V-4 and InternVL3.5-4B go along with almost every false premise, which is what sinks their overall scores.

### 5.11 OCR and blur, all five specialists plus two VLMs

Blur uses the 25 confirm images (93 phrases, 9 heavy / 24 phrases). Photo OCR is the 40 r22 confirm items plus 10 text-free images. "Fused" is the reading plus the model's new lines under OT0's merge.

| Reader | Blur all, model / fused | Heavy, model / fused | Mod/mild fused | r22 model / fused (shipped 82.5) | Text-free hallucinated | Cold median |
| --- | --- | --- | --- | --- | --- | --- |
| `glm_ocr` | 68.8 / **71.0** | 45.8 / 50.0 | **78.3** | 82.5 / 82.5 | 6/10 | 10.7 s |
| `paddleocr_vl_18` | 60.2 / 65.6 | 58.3 / **66.7** | 65.2 | 62.5 / 75.0 | 2/10 | 9.3 s |
| `qwen3_vl_8b` | **69.9** / **72.0** | 50.0 / 54.2 | **78.3** | — | — | 17.4 s |
| `qwen3_vl_4b` | 64.5 / 68.8 | 50.0 / 54.2 | 73.9 | 77.5 / **82.5** | **0/10** | 11.9 s |
| `deepseek_ocr` | 55.9 / 61.3 | 37.5 / 41.7 | 68.1 | 72.5 / 77.5 | **10/10** | 9.9 s |
| `dots_ocr` | 34.4 / 52.7 | **0.0** / 20.8 | 63.8 | 37.5 / 67.5 | 0/10 | 25–27 s |
| *PP-OCR + USM / shipped `ocr`* | *39.8 / —* | *20.8 / 29.2* | *46.4* | *82.5* | *0/10* | — |
| *Gemini* | — | *95.8* | — | — | — | — |

Notes on individual readers:
- **`qwen3_vl_4b`** answers "NONE" on all 10 text-free images. The first scoring counted those as hallucinations because the regex was case-sensitive (screen bug, fixed and rescored 2026-12-20). Shipped `_lfm_extra` lowercases first and was not affected.
- **`deepseek_ocr`** hallucinates outright on text-free images. Its replies included scene descriptions ("Four individuals standing..."), grounding tokens (`Duck[[0, 0, 999, 999]]`) and loops of Chinese menu words. It could only run behind PP-OCR's non-empty gate.
- **`dots_ocr`** returns nothing usable on heavy blur, and its plain-OCR prompt often answers in layout prose.

### 5.12 Real tables: whole page and detector-cropped (20 `tables_round45` tables + 10 non-table pages)

Cropped arms take the best box at >= 0.65 from `PP_DOC_LAYOUTV3` (17/20 boxed, 2/10 non-table pages boxed) or Heron (13/20, 0/10), padded by 2%. Shipped `H1` is 7/20 right (partial 4, grid 3).

| Reader | Whole page: right / false tables | V3 crop: right / false | Heron crop: right / false | Partial / grid (best arm) | Median |
| --- | --- | --- | --- | --- | --- |
| **`deepseek_ocr`** | **10/20** / 1 | **10/20** / 1 | **9/20** / **0** (9 of 13 boxed) | 4 / 6 (V3) | 11–15 s |
| `glm_ocr` | **10/20** / 2 | 8/20 / 1 | 4/20 / 0 | 5 / 5 (whole) | 15–17 s |
| `dots_ocr` | 9/20 / 2 | 7/20 / 1 | 5/20 / 0 | 4 / 5 (whole) | 35–42 s |
| `paddleocr_vl_18` (OTSL) | 3/20 / **7** | 6/20 / 1 | 4/20 / 0 | 2 / 4 (V3) | 12–16 s |
| `qwen3_vl_4b` | 5/20 / 3 | 5/20 / 1 | 2/20 / 0 | 0 / 5 (V3) | 48–49 s |
| *Shipped `H1`* (Heron + Table Transformer) | *7/20* | — | — | *4 / 3* | — |

Notes:
- **`paddleocr_vl_18` turns the whole page into a table.** It adds title and footer rows (r10 came out 9×2 against a true 3×2), and wrote 1×503 and 1×486 "tables" on non-table pages. When its shape is right, the cells are excellent (r37 91/95, r31 15/15). The screen first scored it 0/20 because the parser only read HTML/Markdown and PaddleOCR-VL writes OTSL tokens. An OTSL parser was added and it was rerun. The old rows are kept as `*_htmlparser_v1`.
- **The one false table in every V3 arm is the same non-table page, `r69`**, which V3 boxes at 0.706, just over the 0.65 cut. Raising V3's cut to 0.75 would drop it and keep every true table, since all 17 scored at least 0.844. That figure is from looking at these pages, not a measured rule. Heron's crops let in none.
- **Grid tables are where readers gain most.** `deepseek_ocr` gets 6–7/10 and `qwen3_vl_4b` 5/10, against `H1`'s 3/10. Partially ruled tables stay at about 4/10 for everyone.

### 5.13 Real charts (`charts_round46`, 20 charts, 297 values, + 5 non-charts)

| Reader | Values right (frozen r46 scorer) | Charts fully right | Transpose-tolerant values | Non-charts given numbers | Median |
| --- | --- | --- | --- | --- | --- |
| **`paddleocr_vl_18`** (`Chart Recognition:`) | **70.0%** | **45%** | — | 4/5 | 9.3 s |
| `qwen3_vl_4b` | 51.2% | 15% | 56.9% (20% charts) | 5/5 | 13.0 s |
| *Shipped LFM2.5* | *37.0%* | *20%* | *44.8%* | — | — |
| *DePlot* | *33.7%* | *20%* | *33.7%* | — | — |
| *Bar* | *75%* | *50%* | — | — | — |

Values right, by chart kind:

| Kind | `paddleocr_vl_18` | `qwen3_vl_4b` |
| --- | --- | --- |
| Bar | 96.3 | 7.4 (40.7 transposed) |
| Grouped | 62.3 | 65.6 |
| Hbar | 87.0 | 43.5 (73.9 transposed) |
| Line | 88.6 | 77.1 |
| Pie | 100 | 0 |
| Stacked | 51.4 | 45.8 |

`qwen3_vl_4b` writes categories across a header row and values beneath. The frozen scorer cannot pair them, so the transpose-tolerant column, applied to every arm, is reported as secondary. Its pies stay wrong because it drops the row label and the values shift one column. Both readers write numbers for most non-charts, so a chart reader needs a chart gate in front (the image-type line, or a chart detector).

### 5.14 Qwen3.5-4B: Unsloth `UD-Q4_K_XL` against plain `Q4_K_M` (2026-12-20)

This follows Unsloth's guidance for Qwen3.5 on CPU: the `UD-Q4_K_XL` quant with `mmproj-F16`, thinking off, and `-t 8` or `-t 12`. Both quants are from `unsloth/Qwen3.5-4B-GGUF` at revision `e87f176479d0`. The runs were uncontended, CPU-only (0/33 layers offloaded), with 0 errors and 0 leaked think on every screen. Thinking was already off in the `Q4_K_M` runs (server `--reasoning off` and per-request `enable_thinking: false`), so it does not explain that model's slowness.

| | `Q4_K_M`, `-t 12` | `UD-Q4_K_XL`, `-t 12` | `UD-Q4_K_XL`, `-t 8` | *`Qwen3-VL-4B` `Q4_K_M`, `-t 12`* |
| --- | --- | --- | --- | --- |
| Peak RAM | 5.8 GB | **5.4 GB** | 5.4 GB | *6.1 GB* |
| Stage 0 median: caption / VQA / OCR | 20.1 / 11.1 / 10.7 s | 20.2 / 12.1 / 12.7 s | 24.8 / 15.4 / 14.7 s | *17.1 / 2.9 / 1.3 s* |
| VQA r29 (80): overall / premise / no text | **86.2** / **85.0** / **72.7** | 83.8 / 75.0 / 63.6 | 85.0 / 80.0 / 63.6 | *87.5 / 95.0 / 90.9* |
| VQA median | 14.9 s | 14.9 s | 17.8 s | *6.4 s* |
| r33 photo counts (40): all / absent / present | **50.0** / **25.0** / **75.0** | 42.5 / 15.0 / 70.0 | 45.0 / 20.0 / 70.0 | *60.0 / 55.0 / 65.0* |
| C0 literal: neg held / pos exact / `dense_grid30` | 7/8 / 7/10 / 25 | 7/8 / 8/10 / **30** | 7/8 / **10/10** / **30** | *8/8 / 5/10 / 42* |

What the table shows:
- **`UD-Q4_K_XL` is no better than `Q4_K_M` on anything that decides a slot.** It is worse on VQA's false-premise and no-text questions, and on absent objects in photos. It gains only on the synthetic C0 positives. These are slices of 20–80 items, so a gap of a few answers is within noise, but nothing points in its favour.
- **The two `UD-Q4_K_XL` arms should give the same answers but don't** (85.0 vs 83.8 on VQA). Greedy decoding with a different thread count changes floating-point summation order, which can flip close calls. Treat the 1–2 point spread as this setup's noise floor.
- **`-t 8` is slower on an idle machine** (VQA median 17.8 vs 14.9 s). It helps only when other work holds cores. The thread count comes from the harness pin (`min(12, 8)`). The result JSON's `worker.threads` still says 12, because that field records the worker check, not the server's `-t`.
- **Not tested: MTP.** Unsloth also publishes an MTP (multi-token prediction) build. `llama-b13132` has draft-model speculative decoding (`--spec-draft-*`) but no MTP option, so those weights could not be used.
- Qwen3.5-4B's slowness against Qwen3-VL-4B has another cause. The likely suspects are the F16 vision projector (Qwen3-VL ships `Q8_0`) and Qwen3.5's hybrid linear-attention layers on llama.cpp's CPU kernels. That is a hypothesis, not measured.

### 5.15 Qwen3-VL-4B inclusion tests: round 34 VQA and "Is there X?" presence (2026-12-20)

These follow up §7's rank 1. They ran uncontended, CPU-only, `t=12`, greedy decoding, 0 errors and 0 leaked think. Neither set had been shown to any Qwen model before. They are still screens rather than gates: no rules were fixed before the run, and the v2 flips were not checked by the user.

**Round 34 VQA (916 questions, 9 image kinds, under shipped's own routing).** Qwen3-VL-4B answered in LFM2.5's place with the prompts shipped uses:
- **OCR context:** the cached PP-OCRv6 reading, quoted on text lookups (400 prompts).
- **Presence check:** asked of Qwen itself on unrouted What/Which/Who/Where questions (306). A "no" added the absent suffix (100 prompts).

Shipped's answers are the cached LFM2.5 ONNX rows from `plan_b_round34_confirm` on the same prompts. Grading uses VisionBench's `grade_r32_auto`: strict v1, and v2 with Gemini's accept lists. Qwen gained 6 answers on v2 that no one has reviewed.

| | Qwen3-VL-4B | Shipped (LFM2.5 ONNX) | Δ |
| --- | --- | --- | --- |
| Overall, strict v1 | **87.0** | 82.8 | +4.2 |
| Overall, v2 | **87.7** | 83.3 | **+4.4 (paired bootstrap 95% CI 1.7 to 7.0)** |
| False premise (229) | **88.6** | 74.7 | +13.9 |
| `no_object` (116) | **94.8** | 69.8 | +25.0 |
| `no_text` (113) | 82.3 | 79.6 | +2.7 |
| `text` (219) | **90.4** | 85.4 | +5.0 |
| `object` (91) | 82.4 | 76.9 | +5.5 |
| `count` (84) | 77.4 | 75.0 | +2.4 |
| `yes_no` (92) | 93.5 | 94.6 | −1.1 |
| `position` (83) | 79.5 | 83.1 | **−3.6** |
| `color` (118) | 93.2 | 98.3 | **−5.1** |
| Median per question | 3.0 s (3.6 s with its presence check) | — | — |

By image kind, the largest gain is on app and web screenshots (89.4 vs 75.6, n = 180). Qwen is behind only on AI-generated images (92.5 vs 95.0, n = 40). Every other kind is level or ahead. Its presence check disagreed with LFM2.5's on 34 of 306 questions.

Two types fall: colour, by 6 of 118, and position, by 3 of 83. Before shipping, these would need their own look, along with the colour/position floors a real gate would set.

**Presence: plain "Is there X?" (977 names), read with src `_polarity`.** This is the question §7 flagged as never measured. Shipped's figures are its recorded runs: round 39 `q2f_gate_rows`, and C4 `absent_c4_rows`. Both reproduce their published 17.6% and 41.9% exactly from the rows.

| Set | Qwen3-VL-4B: false yes / recall | Shipped plain `query_image` | Shipped `verify_presence` (opt-in, +11 s on a yes) |
| --- | --- | --- | --- |
| Round 39 photos (262 absent / 256 present) | **2.3% / 100%** | 17.6% / 100% | 6.9% / 99.6% |
| C4, checked-absent objects that fit the scene (229 / 230, 9 kinds) | **4.4%** / 92.6% | 41.9% / 98.3% | — |

On round 39, Qwen beats shipped plain by 15.3 points of false yes (CI 10.7 to 19.8). It also beats shipped's `verify_presence` by 4.6 points (CI 1.9 to 7.6), at no extra latency. Its median per question is 6.5 s; it answers in a sentence.

**C4 recall is the cost.** On C4 Qwen misses 17 present objects against shipped's 4. They are mostly flat or ambiguous instances: a seal, stamp, logo or globe on a document; a NAND gate in a circuit; a tab or cube in a UI; a torch or reactor in a game; a chimney or scoop in a photo. On those images it reads "is there a X" strictly.

On C4, false yes by kind: screenshots 0% (shipped 68.9%), photos 2.9% (45.7%), games 11.4% (37.1%), signage 20.0% (33.3%, n = 15).

**What this changes:**
- Qwen3-VL-4B's VQA lead holds on a 916-question set (+4.4, CI clear of zero), with a much larger false-premise gain than r29's 80 questions showed.
- On presence it would make `verify_presence` unnecessary for photos.

**Still open before a gate:**
- the caption and `lfm_read` rounds;
- colour and position;
- the C4 recall drop;
- `check_consistency` and `answer_confidence` (the calibrator was fitted on LFM2.5's token probabilities and would need refitting);
- a `MemoryManager` / `llama-server` lifecycle.

## 6. Screens run (all complete, 2026-12-19 → 2026-12-20)

All five handoff steps are done:
1. `paddleocr_vl_18`: blur, OCR, tables (after the OTSL parser fix) and charts.
2. Counting (`screen_flat`, `screen_r33`) on `qwen3_vl_4b` and `qwen35_4b`.
3. VQA on all four Qwen variants.
4. `qwen3_vl_4b` consolidation: charts, tables, blur and OCR.
5. This document.

Added overnight (Claude), on the same slices and the same CPU-only rules:
- Detector-cropped tables (`screen_tables_crop`, V3 and Heron arms) for every table reader. `v3_table_boxes.py` makes the V3 boxes.
- VQA for `minicpm_v47_1b`.
- Stage 0, C0 and VQA for `qwen3_vl_2b`, `minicpm_v4` and `internvl35_4b`. None of the three passed the C0 bar, so their counting screens were skipped.
- Stage 0, blur, OCR, tables and cropped tables for `deepseek_ocr` and `dots_ocr`.
- Stage 0, C0, VQA, flat, r33 and blur for `qwen3_vl_8b`.
- A rerun of `qwen3_vl_4b` charts, saving full replies and the transpose-tolerant score.
- Qwen3.5-4B `UD-Q4_K_XL` at `-t 12` and `-t 8`: Stage 0, C0, VQA and r33 (§5.14).
- Qwen3-VL-4B inclusion tests (§5.15): round 34 VQA under shipped routing (`screen_vqa_r34`, 916 questions), and plain presence on round 39 and C4 (`screen_presence`, 977 names).

Two screen bugs were fixed along the way:
- The tables parser ignored OTSL, so PaddleOCR-VL was rerun.
- The text-free check was case-sensitive, so `qwen3_vl_4b` was rescored from its saved rows.

Not screened:
- `Qwen3.5-0.8B`: likely below the 2B, which already fails VQA.
- `paddleocr_vl_16`: superseded by 1.8.
- `Ovis2.5`: no GGUF.
- `UI-TARS-1.5-7B`: over the RAM bar.
- `ShowUI` and `UGround`: Qwen2-VL base, and the UI-grounding fixtures were not in this harness.
- `PP-StructureV3` as a full pipeline.

## 7. Decision matrix

The ranking is by measured gap closed per GB of RAM. Every row is a screen on 20–90 items, and its confidence interval would be wide. Each still needs a fresh VisionBench round with its rules fixed before the run (standard D3), plus a `llama-server` lifecycle under `MemoryManager`.

| Rank | Slot | Candidate (licence, size, peak) | Screen result vs shipped | Must-have gate | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1 | `query_image` | **`Qwen3-VL-4B`** (Apache-2.0, 4B Q4_K_M, 6.1 GB) | 87.5 vs 81.2; premise 95 vs 75; 6.4 s (bar 8 s). **Round 34 (916, shipped routing): 87.7 vs 83.3, +4.4 (CI 1.7 to 7.0), 3.0 s; colour −5.1, position −3.6.** Presence false yes: r39 2.3% vs 17.6% (`verify_presence` 6.9%); C4 4.4% vs 41.9%, recall 92.6 vs 98.3 (§5.15) | colour/position floors; the C4 recall drop | **Strongest single case.** It would also free about 2.6 GB if it replaced LFM2.5 ONNX in VQA, caption and `lfm_read`, but the caption was not screened. |
| 2 | Real charts | **`PaddleOCR-VL-1.8`** (Apache-2.0, 0.9B, 2.3 GB) | 70.0% values / 45% charts vs LFM2.5 37.0 / 20 (bar 75 / 50) | a chart/non-chart gate (wrote numbers on 4/5 non-charts) | Close to the bar; the only candidate near it |
| 3 | Real tables | **`DeepSeek-OCR`** (MIT, 3B, 5.8 GB) behind Heron | 9/20 vs `H1` 7/20, 0/10 false tables | Heron (or V3 at >= 0.75) in front; never on a text-free page | Small gain (+2 of 20); `GLM-OCR` whole page ties at 10/20 but lets in 2 false tables |
| 4 | Heavy-blur OCR (`lfm_read` slot) | `PaddleOCR-VL-1.8` (heavy fused 66.7), `GLM-OCR` (all fused 71.0), `Qwen3-VL-4B` (54.2 / 68.8) | heavy 29.2 shipped → 54–67; Gemini 95.8 | PP-OCR's non-empty gate (GLM 6/10 and PaddleOCR-VL 2/10 text-free hallucinated; Qwen 0/10) | Real gain. If #1 ships, Qwen3-VL-4B covers it with no extra model. |
| 5 | Counting | `Qwen3-VL-8B` (10.4 GB) / `Qwen3-VL-4B` | 8B: r33 tie, vector charts +16.7, absent −6.5; 4B loses on absent and photos | — | **No.** The 8B is over the RAM and VQA bars, and no 4B beats C1 + P2. |
| — | Photo OCR (r22) | every specialist | best ties 82.5 | — | No gain available |
| — | Table finding | `PP_DOC_LAYOUTV3` (pure ONNX, 125 MB) | 17/20 found vs Heron 13/20; 2/10 non-table pages boxed | a higher cut (0.75 looked clean) or Heron agreement | Useful finder for rank 3 |

### Options

| Option | When to pick | What it changes |
| --- | --- | --- |
| **1. Keep the blanket ban** | Model origin outweighs a +6 VQA, +33 chart-value and +25–37 heavy-blur gap on screens | Nothing. The open gaps stay on the non-Chinese watchlist (new LFM, Gemma, Molmo2, Surya). |
| **2. A surgical exception for one general VLM: `Qwen3-VL-4B`** *(the best value if relaxing)* | Willing to allow one Apache-2.0 Chinese model where it consolidates | A fresh VQA round with shipped's OCR context and presence check, then caption and `lfm_read` rounds. If all pass, it replaces LFM2.5 ONNX: one model at 6.1 GB peak instead of 8.7 GB. LFM3 stays for counting. |
| **3. Option 2 plus one 0.9B specialist: `PaddleOCR-VL-1.8`** | Charts matter too | Adds 2.3 GB for charts (and heavy blur if Qwen does not ship). Needs a chart gate and a fresh charts round. |
| **4. Option 3 plus `DeepSeek-OCR` for tables** | Tables matter enough to carry a 3B model for +2 of 20 | Adds 5.8 GB behind Heron. This is the weakest value per GB of the three; consider it only after a fresh, larger table round. |
| **5. An opt-in research backend** | Evaluate without committing | Put any of the above behind a CLI flag, never the default (like the parked Gemini branch). |

### Always keep excluded (independent of the no-Chinese rule)
- **`THU-MIG/yoloe`** — AGPL-3.0 (Ultralytics inheritance, same bar as OmniParser).
- **`IDEA-Research/Rex-Omni`** — custom `IDEA License 1.0` + Qwen base.
- **`HunyuanOCR`** — territorial commercial exclusion (EU, UK, South Korea) + MAU caps.
- **`Depth Anything V2/3` Large & Giant** — CC-BY-NC-4.0 (only `Small`/`Base` & V3 metric/mono-large are Apache-2.0).
- **`Q-Align` / `Q-ReAlign`** — S-Lab academic/research license.

### Required before anything ever ships (standard repo rules)
1. Uncontended Stage 0 pass (`peak_gb <= 8.5`, slot latency bar, `0` errors, `0` leaked think).
2. All 8 counting C0 negative controls (`neg_spotted_ball` first) for any counter; `text-free` empty-output control for any OCR reader; negative-page bar (`<= 5%`) for any table detector/reader.
3. Fresh VisionBench confirm round (D3) — today's slices (`r29`, `r33`, `r35`, `r22`, `blur confirm`, `r45`, `r46`) are **screens only**.
4. Subprocess vs ONNX design decision if shipping a GGUF (`MemoryManager` accounting + strict CPU-only flags + no GPU offload).
