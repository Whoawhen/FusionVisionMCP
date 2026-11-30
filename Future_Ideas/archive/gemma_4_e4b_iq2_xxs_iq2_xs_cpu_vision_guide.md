# Gemma 4 E4B (`UD-IQ2_M` via `llama.cpp`) — FusionVisionMCP Evaluation & Consolidation Plan

> **Status: Closed / Retired (2026-11-24).** Stage 0 (`gemma4_e4b_stage0.py`) passed latency bars on CPU (`2.68 GB` resident / `3.1–3.2 GB` peak, `-t 18`, `temp=0.2`), **but quality screens failed cleanly:**
> - **Plan A1 (`caption` 120 tune, `edge=720`):** `67.1%` recall (**`-7.4` pts raw**, **`-13.2` pts matched-length**, CI `[-17.3, -9.2]`), **15/120 8-gram repetition loops** (12.5%), `11.61 s` median (`14.38 s` est. total).
> - **Plan C0 (`count_objects` 18 fixtures, `edge=1024`):** Failed controls (`3/8` fixture / `5/8` literal negatives, `1/10` / `0/10` exact positives, `dense_grid30 = 12/30`, `distractors` IoU `0.17`).
> - **Plan B1 (`query_image` 20-pair abstention sanity, `edge=1024`):** `50%` false presence (`5/10`), `70%` recall (`7/10`), `7/20` JSON parse errors, `7.98 s` median.
> Retired by the user on 2026-11-24 alongside `LFM3-VL-2B-ONNX` being faster on VQA (`4.00 s` vs `7.30 s`) and staying inside the existing ONNX stack.
> **Related live plans:** [Caption_Improvement_Plan_2.md](../Caption_Improvement_Plan_2.md), [Query_Image_Improvement_Plan_2.md](../Query_Image_Improvement_Plan_2.md), [Counting_Improvement_Plan_2.md](../Counting_Improvement_Plan_2.md), [Open_Ideas_By_Tool.md](../Open_Ideas_By_Tool.md)

---

## 1. Why evaluate Gemma 4 E4B here (and how it differs from Gemma 4 E2B)

- **Not previously tested:** Only `google/gemma-4-E2B-it` in `bf16` was screened in Caption Track 4 (`VisionBench/benchmarks/caption_track4.py`), where it failed the `deep` smoke gate at **11.17 GB** resident delta and **48.8 s** median latency. **Gemma 4 E4B** (in compact 2-bit GGUF) has never been tested here.
- **Origin & licence verified (2026-11-23):** Developed by Google (US — passes the no-Chinese-models rule). Both official Google (`google/gemma-4-E4B-it-qat-q4_0-gguf`) and clean community GGUF repos (`unsloth/gemma-4-E4B-it-GGUF`, `ggml-org/gemma-4-E4B-it-GGUF`) are ungated and licensed **Apache-2.0**.
- **Consolidation upside (`MODEL_MEMORY_GB` / `MODEL_RESIDENT_GB` in [`constants.py`](../../src/fusion_vision_mcp/constants.py)):**
  - Today the server keeps up to three separate VLMs in memory across tools:
    - **`LFM2.5-VL ONNX`** (`8.7 GB` peak / `7.7 GB` resident): `caption` default, `query_image`, `ocr(lfm_read=true)`, `count_objects` (`lfm_check`, `count_agreement`, `estimates.vqa`).
    - **`LFM2.5-VL` bf16** (`7.0 GB` peak / `6.6 GB` resident): `caption(deep=true)`.
    - **`Moondream2`** (`5.0 GB` peak / `4.1 GB` resident, plus pinned `trust_remote_code` and `pyvips[binary]`): `measure_framing` (`MAIN_SUBJECT_QUESTION`, `BUSY_BACKGROUND_QUESTION`, low-score prose) and `VQA_COUNT_QUESTION` fallback.
  - A single ~4.11 GB GGUF bundle (`UD-IQ2_M` **3.55 GB** + `mmproj-Q8_0` **0.56 GB**, plus KV/runtime overhead) is ~half of `LFM2.5-VL-3B` ONNX alone and ~5× smaller than the ~20.7 GB combined peak of all three resident VLMs if it clears each tool's VisionBench gate.
  - *Out of consolidation scope here:* `Florence-2` (2.9 GB: `verify_text`, `dense_region_caption`, flat detection/counting, `measure_framing` subject box, `process`), `SAM 3` (7.1 GB), `Grounding DINO` (2.1 GB), `SAM2` (1.5 GB), `CLIP/Aesthetic` (2.0 GB), `DINOv2` (1.4 GB), `PP-OCRv6` (0.5 GB), `EasyOCR` (1.7 GB), and `ImageQuality` (0.2 GB).

---

## 2. Quant choice for this project (verified HF inventory, 2026-11-23)

*HF check note:* Because Gemma 4 E4B has 4.5B effective / 8B total parameters with per-layer embeddings (PLE), the smaller ~2.3–2.55 GB `IQ2_XS`/`IQ2_XXS` numbers from Gemma 3/3n do not match clean non-abliterated HF repos (`unsloth`, `bartowski`, `giladgd`, `ggml-org`, `google`, `lmstudio-community`). None of those repos publish `IQ2_XS` or `IQ2_XXS` for Gemma 4 E4B; the smallest clean 2-bit quant is Unsloth's dynamic **`UD-IQ2_M` (3.55 GB)**, and the smallest non-abliterated `Q8_0` vision projector is `ggml-org`'s **`mmproj-gemma-4-E4B-it-Q8_0.gguf` (0.56 GB)**.

| Quant Format | Pinned HF Repo & File | Weight Size | Role in Stage 0 |
| :--- | :--- | :--- | :--- |
| **`UD-IQ2_M`** *(primary)* | `unsloth/gemma-4-E4B-it-GGUF` @ `bfc15c382204943c3a8fff0c750b94ae2364d7a3` (`gemma-4-E4B-it-UD-IQ2_M.gguf`) | **3.55 GB** | Smallest clean 2-bit quant for FusionVisionMCP's weak spots: small-text OCR (`ocr(lfm_read)`), spatial/false-premise VQA (`query_image`), short deterministic replies (`COUNT_CHECK_*`, `VQA_PRESENCE_CHECK`), and COCO CHAIR checks. |
| **`UD-IQ3_XXS`** *(optional quality step-up)* | `unsloth/gemma-4-E4B-it-GGUF` @ `bfc15c382204943c3a8fff0c750b94ae2364d7a3` (`gemma-4-E4B-it-UD-IQ3_XXS.gguf`) | 3.72 GB | Optional quality fallback only if `UD-IQ2_M` is fast enough on CPU but shows 2-bit degradation. |
| **`mmproj-Q8_0`** *(primary projector)* | `ggml-org/gemma-4-E4B-it-GGUF` @ `8903cb408c7df39cde2ed15fac397e6d7be92951` (`mmproj-gemma-4-E4B-it-Q8_0.gguf`) | **0.56 GB** | Smaller and faster x86 CPU vision patch encoding than `mmproj-F16.gguf` (0.99 GB fallback from `unsloth/gemma-4-E4B-it-GGUF`). |

---

## 3. Project-specific `llama.cpp` runtime rules (Windows)

Generic `llama.cpp` guides miss four critical rules established in this repo (`CLAUDE.md`, `docs/history.md`, `VisionBench/benchmarks/llama_cpu_retime.py`, `VisionBench/benchmarks/caption_default_lfm.py`):

1. **Force 100% CPU execution (not `-ngl 0` alone):**
   - The installed winget binary (`C:\Users\warre\AppData\Local\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\llama-server.exe`, build `10173 (e9fa0781f)`) bundles `ggml-vulkan.dll` and defaults to `--n-gpu-layers auto`, which silently offloads to the RTX 5060 Laptop GPU (as happened in Track 4's initial LFM GGUF runs).
   - Every benchmark and wrapper **must** set these environment variables (plus `--no-mmproj-offload`) and assert `-v` stderr contains `offloaded 0/` and never `assigned to device Vulkan`:
     - `LLAMA_ARG_N_GPU_LAYERS=0`
     - `LLAMA_ARG_DEVICE=none`
     - `LLAMA_ARG_MMPROJ_OFFLOAD=0`
   - **Verified on build `10173` (2026-11-23):** `llama-common.dll`, `llama.dll`, and `mtmd.dll` all contain `gemma4`, and `llama-server.exe --help` exposes `--reasoning [on|off|auto]`, `--reasoning-budget N`, and `--image-max-tokens N`.

2. **Hybrid Intel CPU threading (`-t 8` vs `-t 18`):**
   - This machine has an **Intel Core Ultra 9 275HX** (24 logical cores: 8 P-cores + 16 E-cores).
   - Current FusionVisionMCP / VisionBench runs use `18` threads (`CAPTION_ONNX_THREADS = 18`, `caption_default_lfm.py`). Stage 0 benchmarks **`-t 8` (P-cores only) vs `-t 18`** head-to-head and locks the faster setting.

3. **Do NOT use `--mlock`:**
   - The generic guide suggests `--mlock`. **Do not enable `--mlock` here.** FusionVisionMCP's [`MemoryManager`](../../src/fusion_vision_mcp/memory.py) relies on Windows virtual memory / working-set trimming and explicit idle releases across ~12 models on 31.5 GB RAM (`MEMORY_WATCH_CRITICAL_GB = 4.0`, `PagingMonitor`). Pinning non-pageable RAM with `--mlock` breaks memory-pressure management.

4. **Downloads, dependencies, and subprocess lifecycle:**
   - **No `pip install` into the live `.venv`, no `openai` package, no `./models/` inside the repo:** Use `huggingface_hub.hf_hub_download(repo, file, revision=<pinned_sha>)` (already installed) into the standard Hugging Face cache, matching `caption_default_lfm.py`.
   - **Zero-dependency HTTP client:** Talk to `llama-server` (`127.0.0.1`, `-np 1`) using Python stdlib `urllib.request` on `/v1/chat/completions` (as in `caption_default_lfm.py`), keeping the MCP server's dependency footprint minimal and preserving the **torch-free `import fusion_vision_mcp` invariant**.
   - **Process & crash handling:** If shipped via a managed `llama-server` subprocess (or `llama-cpp-python` in a separate test venv), `IdleReleased.release()` / `try_release()` must terminate the server process cleanly, restart on single-request failure (as `caption_default_lfm.py` had to add after `coco_211069`), and account for the child process's peak/resident GB in `MemoryManager` / `server_status`.
   - **Historical speed caution:** In Track 4 (`LFM2.5-VL-3B`), CPU `llama-server` Q8 took `25.6 s` median vs ONNX's `11.4 s`. Stage 0 must verify whether 2-bit `UD-IQ2_M` Gemma 4 E4B clears the CPU latency bars despite `llama-server` overhead.

### Stage 0 PowerShell smoke launch (`llama-server.exe`)

```powershell
$env:LLAMA_ARG_N_GPU_LAYERS = "0"
$env:LLAMA_ARG_DEVICE = "none"
$env:LLAMA_ARG_MMPROJ_OFFLOAD = "0"

$llama = "C:\Users\warre\AppData\Local\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\llama-server.exe"
# Replace $model and $mmproj with paths returned by huggingface_hub.hf_hub_download(..., revision=...)
& $llama -m $model --mmproj $mmproj -ngl 0 --no-mmproj-offload -t 8 -c 4096 -np 1 --host 127.0.0.1 --port 8794 --reasoning off --reasoning-budget 0 -v
```

*(Confirm `-v` output shows `offloaded 0/... layers to GPU` and CPU backend only before timing anything.)*

---

## 4. Prompting, resolution, and decoding adjustments for FusionVisionMCP

- **Input resolution (`720p` / `1024px` vs native):** Do **not** blindly downscale all images to 720p. Vision encoder latency scales with patch count, but downscaling can destroy small UI text (`query_image`), dense grids (`dense_grid30`), and blurred text (`ocr(lfm_read)`). Test `longest_edge` (`720`, `1024`, or native `0`) explicitly per tool on tune splits; `caption(region=...)` already crops at full resolution (`REGION_PAD = 0.15`).
- **Deterministic seeding & token caps:** Pass `"seed": seed` (`CAPTION_SEED = 0`, `VQA_SEED = 0`) on every `/v1/chat/completions` request for MCP reproducibility and parity checks. Align `max_tokens` to each tool (`768` for `caption`, `128` for `query_image`, `512` for `ocr(lfm_read)`, `8`–`16` for yes/no & count checks).
- **Temperature, decoding & thinking suppression:** Compare `temperature=0.0` (greedy) vs `0.2` (`repeat_penalty=1.05`) in Stage 0 `build`. Gemma 4 E4B's canonical chat template uses `<|think|>` / `<|channel>thought\n...<channel|>` when thinking is enabled; pass `--reasoning off --reasoning-budget 0` on `llama-server.exe` and strip/flag any accidental `<|channel>thought...<channel|>` span.

---

## 5. Staged VisionBench evaluation plan (no source edits until gates pass)

All runs happen in `C:\AI\Projects\VisionBench` (`benchmarks/gemma4_e4b_stage0.py`) with rules committed before running and nothing else heavy running on the machine.

### Stage 0 — Smoke, CPU speed, and memory (20 tune images)
1. **Verify runtime:** Confirm `llama-server.exe` loads pinned `UD-IQ2_M` + `mmproj-Q8_0` (`F16` fallback only if `Q8_0` fails) on CPU only (`0` GPU layers). Warm up once on `tests/sample.jpg` (not timed).
2. **Thread & sampling check (`build`, 3 stratified tune images):** Compare `-t 8` vs `-t 18` and `temperature=0.0` vs `0.2, repeat_penalty=1.05`.
3. **Sweep `N_SMOKE = 20` (same `lfm3_stage0.stratified_probe_items(20)` split):** Max image edge `720 px`, `1024 px`, and native (`0`), with monotonic pruning (`720 -> 1024 -> native`) if `caption > 35 s` and `question > 15 s`. Evaluate `caption`, `question`, and `ocr(lfm_read)` (on text-bearing items).
4. **Measure memory using `VisionBench/benchmarks/model_memory.py` rules:** Process tree (`python` + `llama-server.exe`) after-load resident GB and peak commit/working-set × 1.1 on `FusionVisionMCP-Dark.jpg` (`MODEL_RESIDENT_GB`, `MODEL_MEMORY_GB`).
5. **Split stop rules (fixed before running):**
   - **`caption` default:** stop if no arm achieves **≤ 13 s** median raw caption (so caption + ~2–3 s OCR stays ≤ 15 s).
   - **`caption(deep=true)`:** stop if no arm achieves **≤ 35 s** median caption.
   - **`query_image`:** stop if no arm achieves **≤ 8 s** median per answer.
   - **`ocr(lfm_read)`:** stop if no arm achieves **≤ 7 s** median per text-bearing page.

### Stage 1 — Tool-by-tool screens & gates (only for slots that pass Stage 0)

| Target Slot | VisionBench Screen & Gate | Key Pass Criteria & 2-bit Risk Checks |
| :--- | :--- | :--- |
| **`caption` (default & `deep`)** | Tune (120) + existing COCO CHAIR (300) → Fresh confirm (280) + `coco_chair2` (300) | Raw **and** length-matched key-fact recall gain (95% CI > 0) over shipped default (73.2% / CHAIR-i 12.4%) or `deep` (75.0% / CHAIR-i 16.5%); **CHAIR-i and CHAIR-s ≤ baseline + 1.0 pt** (critical test for `IQ2` hallucination); `region=` and `verify_text=true` non-regression. |
| **`query_image`** | Seen screen (3,789 questions, grader v2 + v1) → Fresh B-gate (~900 questions) | Overall CI > 0 (grader v2, beating 84.6% toward Sonnet's 91.3%), no question kind > 2 pts worse, false-premise (`no_object` / `no_text`) not worse, median ≤ 8 s. Recompute `QUERY_KIND_RELIABILITY`, `QUERY_NONE_ANSWER_*`, and `check_consistency` if shipped. |
| **`ocr(lfm_read=true)`** | `ocr_blur_lfm_confirm.py` non-inferiority gate | Match or beat LFM2.5-VL ONNX (real-blur 62.2%, Gaussian-2, TextVQA 68.5%) and preserve the **text-free empty invariant** (never invent text on blank/textless pages). |
| **`count_objects`** | **C0 controls first** (18 exact-truth fixtures) → `count_gate2_round26.py`, `step_c2_agreement.py`, `count_gate_vqa_estimate.py` | **All 8 negative controls (`neg_spotted_ball`, `neg_multicolour_logo`, etc.) must hold** under fixture and literal names before any photo benchmark runs; `count_agreement` gap ≥ 15 pts (`n >= 20` per bucket); non-inferiority on `estimates.vqa`. |
| **`measure_framing`** | **Gate K3** (`composition_{prose,subject,busy}_k3.py`) | Must match or beat Moondream2 (`2025-06-21`) on `MAIN_SUBJECT_QUESTION`, `BUSY_BACKGROUND_QUESTION`, and low-score prose; otherwise Moondream2 stays and full VLM consolidation waits. |

---

## 6. Shipping & verification checklist (only after gates pass and user approves)

1. Build wrapper (managed CPU-only `llama-server` subprocess or equivalent) behind `IdleReleased` / `IdleProxy` in [`src/fusion_vision_mcp/__init__.py`](../../src/fusion_vision_mcp/__init__.py) with `MODEL_MEMORY_GB` / `MODEL_RESIDENT_GB` in [`constants.py`](../../src/fusion_vision_mcp/constants.py) and CLI options (`--caption-model`, `--vqa-model`) in [`cli.py`](../../src/fusion_vision_mcp/cli.py).
2. Run VisionBench parity script comparing live MCP server responses against the winning gate's cached replies.
3. Verify `.\.venv\Scripts\python.exe -c "import sys, fusion_vision_mcp; assert 'torch' not in sys.modules"`.
4. Run `uvx ruff@0.16.1 check src tests`, `uv run --with mypy --with types-requests --with scipy-stubs mypy src`, unit tests (`--ignore=tests/test_server.py`), and `tests/test_server.py` (plus `server_status` memory check).
5. Update tool descriptions, `manifest.json`, `server.json`, `README.md`, `README_DETAILED.md`, `CLAUDE.md`, `docs/history.md`, and `Future_Ideas/frontier_capability_gaps.md`.
