# FusionVisionMCP

Originally derived from [jkawamoto/mcp-florence2](https://github.com/jkawamoto/mcp-florence2), renamed and
rebranded as **FusionVisionMCP** (and no longer a fork of it — see Remotes below) (Python package `fusion-vision-mcp`, module `fusion_vision_mcp`, binary
`fusion-vision-mcp.exe`), adding Moondream2 VQA and counting (`query_image`, `count_objects`), object grounding
(`detect_objects`, `dense_region_caption`), CLIP/LAION aesthetic scoring, batch analysis, and a `--memory-mode`
that controls how long models stay resident after use. See [README.md](README.md) for the tool and option
reference.

## Benchmarking and evaluation live in a separate project now

As of 2026-09-18, `benchmarks/` (the native Python harnesses, synthetic fixtures, JSON annotations,
COCO/Open Images directories, `run_visionbench.py`) moved to `C:\AI\Projects\VisionBench`, ported
verbatim (verified byte-for-byte identical at move time) and now developed independently there. This
repo keeps only what unit and smoke tests need: `tests/` still holds the fixture images
(`sample.jpg`, `defect_test6.jpg`, the `layout_*`/`spatial_*` synthetic PNGs, etc.) that the real unit
suite exercises. The three test files that depended on `benchmarks/` itself for ground-truth
evaluation (`test_coco_fixtures.py`, `test_inspection_coco.py`, `test_open_images_fixtures.py`) moved
with it — they live on in `VisionBench/tests` alongside the harness they test.

References to `benchmarks/` here and in [docs/history.md](docs/history.md) (constants tuning rationale,
the counting and spatial-relations records) describe *where a measurement was made*, not a path that still
exists in this checkout — treat them as historical citations pointing at VisionBench now.

## This is an editable install — checking out a branch changes the running server

`fusion-vision-mcp` is installed as an editable `uv` tool pointing at this checkout (`uv tool install --editable . --force ...`). The MCP server both Cline and Claude Code run **is whatever branch is checked out here**, live, with no reinstall needed to pick up source changes.

This bit us once already: checking out a branch without this fork's work silently removed the idle-release option and the Moondream tools from the running server, and it came back as `✘ Failed to connect` in both clients because that branch didn't accept the flag. The same trap applies to `--memory-mode`. Work lands on `main` now (see Remotes below), so the branch check that used to be needed no longer is — but the reinstall rule still holds: **re-run `uv tool install --editable . --force ...` after any change to `pyproject.toml`**. Source edits are live immediately; dependency and version changes are not until reinstalled.

Two practical notes from doing this in v0.8.2. The reinstall **deletes and recreates the tool's `Scripts`
directory, so it fails with `Access is denied` while any client still has a server running** — VS Code/Cline and
other agents hold `fusion-vision-mcp.exe` open. Stop those servers (or kill the `fusion-vision-mcp` processes)
first. And because `pyproject.toml` pins `torch>=2.13` with no upper bound, a reinstall can quietly move the
tool's torch (it went 2.13.0 → 2.14.0 in v0.8.2) while the project's own `.venv` — what the test suite runs
against — stays where it was. Run `uv sync --extra cpu --extra ocr-specialist --extra iqa` if you want the two environments on the same torch.

## `pyvips` is required transitively, not by this package directly

`moondream2`'s `trust_remote_code` module imports `pyvips`, which needs native libvips libraries that plain `pip install pyvips` does not provide. Without them the server fails at startup with `ModuleNotFoundError: No module named '_libvips'`, or `OSError: cannot load library 'libvips-42.dll'` if libvips isn't on `PATH`.

The fix already applied here: `pyproject.toml` declares `pyvips[binary]`, which ships the libvips shared libraries inside the wheel. No system libvips install and no `PATH` entry are needed. If you ever see either error, check that the dependency still reads `pyvips[binary]` rather than plain `pyvips` — this is exactly the failure that broke the upstream project's own test suite for anyone without a system-wide libvips.

## Commands

```powershell
# Reinstall after a dependency change (not needed for source-only edits)
# `[cpu]` is required: torch lives behind mutually exclusive cpu/cu130 extras, and naming
# neither installs no torch at all. The old --extra-index-url/--index-strategy flags are gone;
# pyproject's [tool.uv.sources] routes the index now, so every install path agrees.
# `--overrides` is required since 2026-12-17: `uv tool install` ignores [tool.uv] override-dependencies, and without
# it headless OpenCV 5.1 lands beside opencv-contrib-python in the same cv2 folder. Check afterwards that only
# opencv_contrib_python is in the tool's site-packages, and which torch it got (an unpinned reinstall moved it to 2.16;
# `--constraints` with torch==2.14.0 / torchvision==0.29.0 kept it where it was measured).
# Since 2026-12-21 constrain to the whole lock: `uv tool install` ignores uv.lock, and an unpinned reinstall that day
# took transformers 5.27.1, which broke every Grounding DINO call (pyproject now caps it <5.23 as well).
uv export --frozen --no-hashes --no-emit-project --extra cpu --extra ocr-specialist --extra iqa --no-dev -o $env:TEMP\fvm_lock.txt
uv tool install --editable ".[cpu,ocr-specialist,iqa]" --force --overrides scripts/tool_overrides.txt --constraints $env:TEMP\fvm_lock.txt

# Lint / format / type-check
uvx ruff@0.16.1 check src tests
uvx ruff@0.16.1 format src tests
uv run --with mypy --with types-requests --with scipy-stubs==1.18.1.1 mypy src

# Tests. `testpaths` is set, so bare `pytest` collects only tests/.
# Integration tests spawn the real server and download Florence-2-base on first run.
# Since 2026-10-23 they also load both LFM2.5-VL-3B copies (the ONNX default, ~8 GB at peak, and bf16 `deep`, ~6.4 GB),
# and the test server keeps every model loaded. Run the suite (and the pre-commit hook) only while no benchmark holds a
# model: on 2026-10-23 test_caption and test_caption_deep failed with is_error during VisionBench runs, then passed 502/502 alone.
uv run --with pytest --with anyio pytest tests -q

# Faster inner loop: skip the suite that loads real models (~ several minutes)
.\.venv\Scripts\python.exe -m pytest tests -q --ignore=tests/test_server.py

# The torch-free import invariant. This has broken twice; check it after touching imports.
.\.venv\Scripts\python.exe -c "import sys, fusion_vision_mcp; assert 'torch' not in sys.modules"
```

`uv run` and `uv tool install` can fail here in ways specific to the environment, not the code — see the OneDrive note below if this checkout is ever moved back under a synced folder.

## Remotes, and why attribution stays even though this is no longer a fork

`origin` is `https://github.com/Whoawhen/FusionVisionMCP` and `main` tracks `origin/main`. There is no
`upstream` remote and should not be: **this is no longer a fork.** The history was deliberately flattened (root
commit `44377fd`, "Flattened from v0.8.1") to sever the lineage from `jkawamoto/mcp-florence2`, which by then
meant nothing: 11 tools across five local models here against upstream's three on Florence-2 alone, and the
`mcp_florence2` package deleted outright early on and replaced by this repo's own `fusion_vision_mcp`.

**How that was done, because the obvious approach does not work.** Force-pushing flattened history does *not*
clear GitHub's fork flag — the fork relationship is repo metadata, not git history, so the "forked from" badge,
the fork network membership and the contribution-graph exclusion all survive it. What actually worked
(2026-09-16): rename the old repo to `Whoawhen/FusionVisionMCP-fork-archive`, create a fresh standalone repo
under the original name (so every URL in `manifest.json`, `server.json`, `README.md` and `_USER_AGENT` stays
valid), and push. The new repo verifies as `isFork: false` with no parent. Deleting rather than renaming would
work too but needs the `delete_repo` scope, which the local `gh` token does not carry.

The old 259-commit history survives in two independent places: the `FusionVisionMCP-fork-archive` repo, and a
verified bundle at `C:\AI\MCP\_backups\FusionVisionMCP-github-20260916.bundle`.

**Severing the fork relationship is not the same as dropping attribution, and the second one is not optional.**
Measured 2026-09-16 against upstream rather than assumed: `src/fusion_vision_mcp/florence2.py` still contains
**18 of upstream's 36 substantive lines byte-for-byte** — `ocr()` and `caption()` are character-identical, as is
the `AutoProcessor.from_pretrained(...)` call — and `src/fusion_vision_mcp/__main__.py` is a **verbatim copy**
apart from the import path. MIT grants everything else freely in exchange for exactly one condition: the
copyright notice travels with substantial portions of the software. Remove it while that code is present and
there is no license covering it at all.

So attribution is retained in four places, and none of them should be "cleaned up":

- `LICENSE` — byte-identical to upstream's, "Copyright (c) 2025 Junpei Kawamoto". **Do not let a repo-creation
  flow replace this with a fresh notice**; that is the single most common way this breaks.
- The MIT header at the top of `florence2.py` and `__main__.py` (restored 2026-09-16 after being lost in the
  flattening).
- The `authors` list in `pyproject.toml`.

`__init__.py` and `cli.py` share only two or three generic boilerplate lines with upstream (`import rich_click
as click`, a logger assignment) — not copyrightable expression, and they carry no header for that reason.

## Tools: what ships and the rules that hold it

What each tool runs today and what must not be changed without a fresh measurement. The dated record behind every
line (gate scripts, figures, what was tried and failed) is in [docs/history.md](docs/history.md); read the matching
section there before changing a tool. Two habits hold everywhere: a change that alters a measured output gets a
VisionBench gate with its rules fixed before the run, and a shipped wrapper is checked for parity with the gate it
passed (same prompts, same decisions on cached replies).

### `ocr`

- **PP-OCRv6 English through RapidOCR** (`ppocr_engine.py`, ONNX, no torch). The recognizer must be the English
  one (`LangRec.EN` + `PP-OCRv6`): RapidOCR's default Chinese/English model drops the spaces between English words.
  Detector `Det.box_thresh` is 0.4 (`OCR_DET_BOX_THRESHOLD`). **The 180-degree line classifier is off**
  (`Global.use_cls: False`, 2026-12-18): it turned upright lines over ("1996" -> "9661"); fresh confirm VisionBench
  `ocr_cls_confirm.py`: table cells +40 / -1, key phrases +8 / -7, text-free unchanged, ~1 s faster. It is engine-wide,
  so `caption`'s text line, `query_image`'s OCR context and table cells read without it too (not gated separately).
  Truly upside-down text now reads backwards; turning it back on needs a fresh round.
- **An image with no text returns empty, and that is correct.** The 0.75 floor (`OCR_MIN_CONFIDENCE`) is what keeps
  it empty; `tests/test_server.py::test_ocr_textless_image_returns_no_text` pins it. Never "fix" an empty result by
  asking a VLM. Because of the floor, `detail=true` is not a gibberish detector.
- **Every page is read twice more:** a sharpened reading (`analysis._sharpened_extra`, `OCR_SHARPEN_*`, spans of 3+
  characters not already read) and, on pages with text, LFM2.5-VL's transcription (`lfm_read`, `_lfm_extra`,
  `source: "lfm"`, no box). An empty page is never sent to LFM: that is what keeps text-free images empty.
  **`caption`'s text line and `query_image`'s OCR context pass `sharpened=False, lfm_read=False`**; using either
  there needs its own gate.
- **`_lfm_extra`'s merge is OT0** (Wave 1, 2026-11-28 gate, shipped 2026-11-29): a reply line is a repeat only when its
  words appear consecutively in the reading (`_word_run_in`), and lines of 2+ alphanumerics or all digits are kept
  (`OCR_LFM_MIN_CHARS` 2). It is a superset of the old letter-substring merge, so recall cannot fall. VisionBench
  `step3_ot_gate.py`; parity on all 625 cached replies (`tests/ot0_replay.json` keeps 30). Since Wave 0A (2026-12-02)
  `lfm_extra_lines` also drops a later line with the same words as one it already kept (28 lines on 15 of the 625
  pages, no score changed: VisionBench `wave0a_lfm_extra_dedup_replay.py`). Changing the merge means a fresh round.
- **Other `--ocr-languages` PP-OCRv6 covers read with it** (NEXT_GEN M-N6, shipped 2026-12-23 on the user's decision):
  its recognizer is one multilingual model, and a language set inside `constants.PPOCR_V6_LANGUAGES` (EasyOCR's codes
  for rapidocr 3.9.2's `PP_OCRV6_LANGS`; `tests/test_ppocr_engine.py` checks it against both libraries) gets
  `PPOCREngine(english_pipeline=False)`: the same reading, with `sharpened_pass` False, so no sharpened or LFM second
  reading, no `query_image` CJK-noise filter and no tables (all measured on English only). Gate VisionBench
  `ocr_mn6_multilingual.py` (rules `e786e66`, result `8f2e0dc`): 83.7% of 1,573 lines vs EasyOCR's 61.2% on 44 images
  (+22.5, CI +16.4 to +29.4; fr, de, pt, es, it, ja, nl, id, cs, pl; no Chinese in the set). Ship parity
  `ocr_mn6_ship_parity.py` (rules `63e4363`, result `fa84d4e`): the shipped `ocr_pages` path 83.7%, routed right on all 44. Turning a second
  pass on off English needs its own round.
- **EasyOCR stays installed.** `query_image(structured_analysis=true)`'s 0.20 gibberish threshold is calibrated to
  EasyOCR's scores, and a language PP-OCRv6 lacks (Korean, Cyrillic, Greek, Arabic, Devanagari, ...; EasyOCR read
  56.3% vs PP-OCRv6's 37.3% there) routes `ocr` to EasyOCR (no second passes there). easyocr
  needs `opencv-python-headless` and rapidocr `opencv-python`, so `[tool.uv] override-dependencies` drops
  `opencv-python`; keep that override.
- **Columns are split by geometry, not by prompting** (`layout.reading_blocks`, pure numpy/PIL). The page is cut
  into zones on blank rows; a line with more than two ink pixels inside a gutter is read full width; a zone is split
  only if some column in it has 3+ lines; a gutter must be at least the median line height wide (capped at 3% of
  the width). Load-bearing details, each from a regression: zone boundaries use any ink (rule lines excepted); lines
  are counted per column; a gutter's outer 2 px are not checked; a ruled divider of 3 px or less is bridged; a page
  with 2 lines is never split (`_count_line_bands`). `tests/test_layout.py` holds the fixtures, negative controls
  included. Small text still reads approximately.
- Cropping before OCR (`region`) made it worse (it cuts words at the edge); it was not shipped on `ocr`.
- **The `ocr` tool maps reading artifacts to plain characters** (`OCR_ASCII_MAP`, `ocr_pages(ascii_map=True)`, shipped
  2026-12-23 on the user's decision): ℃ / ℉ -> °C / °F, full-width ASCII forms and the ideographic space -> ASCII,
  Latin ligatures -> letters; nothing else (full NFKC was rejected: it flattens CO₂, a footnote "$40¹" to "$401", ½,
  ™). It is applied the way the gate wrapped it (`analysis._AsciiMappedApp`): both PP-OCRv6 readings span by span and
  LFM's reply before their merges, plus `read_tables(ascii_map=True)`'s cell spans; only on an engine with
  `sharpened_pass` (PP-OCRv6 English). The `ocr` tool, batch "ocr" and `query_image`'s cross-check set it; **`caption`'s
  text line and `query_image`'s OCR context do not** (the CJK-noise filter counts full-width forms as noise). Gate
  VisionBench `ocr_ascii_map_gate.py` (rules `9d192bb`, amended `a721642` before any run, result `5036e88`; found by
  `p3a_cell_loss_diagnosis.py` and `tables_nfkc_rescore.py`): fresh tables round 49, `aggressive` right 82 -> 91 of 93
  (+115 cells, CI 49 to 192), `tables=true` 52 -> 59 of 59, no cell or table lost; key phrases 874 = 874 of 1,150 (249
  pages). Real tables (seen round 45) unchanged. Parity `ocr_ascii_map_ship_parity.py` (`f89017e`): every code point,
  40/40 pages identical (and the 5 pages it changes). `tests/test_ocr_ascii_map.py` pins it, text-free pages included.
  Changing a code point or the scope needs the gate again.
- **`tables=true`** (opt-in, shipped 2026-12-17 on the user's decision; `tables.py`): img2table 2.0.0's ruled tables
  (in-process, `detect_rotation`, boxes mapped back) kept only where Table Transformer (detection + structure at
  pinned revisions, 0.5 floor) finds one of the same rows x columns at IoU >= 0.5 -- tables round 44's arm C. Cell text
  is one whole-page `ocr_engine.readtext` (not `ocr`'s column-split reading), made only when a table is kept;
  Table Transformer loads only when img2table found a table. Round 44 (VisionBench `tables_round44_gate.py`): right
  89.8% on rendered pages (59 of 59 on fresh round 49 with the ASCII map), 5 of 6 real, 0 of 110 table-free pages,
  but it finds 12% of real tables and no partly
  ruled one; the other arms (img2table alone, Table Transformer alone, the word check, confidence marks) failed.
  Parity: `tables_ship_parity.py`, 258/258 pages, 2,681 cells (`tests/tables_replay.json` keeps the 86 agreement
  decisions). img2table needs `cv2.ximgproc`, so `opencv-contrib-python==5.0.0.93` is the one `cv2` (the headless
  build is overridden away; same version, so OCR is unchanged). PP-OCRv6 only (EasyOCR engines get a note). Kept open
  as an idea: real tables' rows and columns are the unsolved part. A change is a fresh round.
- **`tables="aggressive"`** (opt-in, shipped 2026-12-18 on the user's decision; `tables.aggressive_tables`): IBM's
  Heron layout model (`HeronLayout`, docling-layout-heron at a pinned revision, Apache-2.0) finds tables, and each
  `table` detection scoring >= 0.65 (`HERON_TABLE_THRESHOLD`) is structured by Table Transformer's structure model
  alone (`TableTransformer.structure`); no img2table. Tables round 45's arm H1 (VisionBench `tables_round45_gate.py`
  rules `a6aef58`, fresh): found 63.0% of real tables, 14 of 29 returned right (48.3%; 15 of 29 with the classifier
  off), rendered 85.4% right (91 of 93 on fresh round 49 with the ASCII map), 1 of 108
  no-table pages given one. It **failed** that round's 80% bar and the user's ship-if-better rule; it ships as a
  separate mode the caller asks for when the text looks tabular, its figures stated in `TABLES_AGGRESSIVE_NOTE`. Round
  45 read cells with the line classifier on; cells read without it are at least as good. Parity
  `tables_aggressive_ship_parity.py`: 250/250 pages, 126 tables identical, 0.29 s a page. Heron 0.9 GB peak / 0.4
  resident (`model_memory.py --one Heron`). Its wrapper never calls Table Transformer; `read_tables` joins them.
  Changing the threshold, Heron's post-processing or the structure step is a fresh round.

### `caption`

- **Default: LFM2.5-VL-3B on ONNX Runtime** (`lfm_onnx.LfmOnnxCaptioner`, transformers.js export at `020f931`, CPU,
  one image of at most 256 tokens, "Describe only what is clearly visible in this image.", `CAPTION_SEED`).
  `--caption-model florence2` or a failed load falls back to Florence-2.
- **`Image type: <x>.`** comes first (`image_type`, CLIP ViT-L/14 over `CAPTION_IMAGE_TYPES`): a best guess, on the
  LFM default and, since 2026-12-04, LFM `deep` (Wave 1 CAP-4, `wave1_cap4_deep_type.py`: round 21, reused, 69.6 ->
  71.3%, CI 0.9 to 2.7, matched +1.3); not on `region`, the Florence-2 fallback or Moondream2's `deep` (not measured). A CLIP that can't load drops the
  line, never the caption.
- **`Visible text: "..."`** comes last (`read_text`, `visible_text_line`): the `ocr` engine's first reading, cleaned
  (repeated and one-character lines dropped), at most 400 words (`CAPTION_TEXT_WORDS`), a cut line saying how many
  words it left out. A text-free image gets no line. It is appended after any `verify_text` work.
- **The prose describes text, it does not transcribe it** (the banner came back "FusionVisionMP"). `verify_text`
  cross-checks the prose against the `ocr` engine's first-reading spans (`analysis.caption_parts_with_regions`, the
  reading the text line is built from; Wave 1 CAP-1, 2026-12-04: key phrases in the spans 54.9 -> 74.2% against
  Florence-2's `<OCR_WITH_REGION>`, correction precision level, 1.9 s vs 12.4 s; parity on the 62 screen items). The
  banner (`FusionVisionMCP` exact) and `sample.jpg` (no spans) are pinned in `tests/test_server.py`. Florence-2 no
  longer reads text anywhere except `process`.
- **`verify_objects`** (opt-in, Wave 1 CAP-3, shipped 2026-12-04; `analysis.verify_objects`): each COCO category
  `caption_objects.mentioned` finds in the prose (a verbatim port of VisionBench's CHAIR matcher) is queried by category
  name with SAM 3 at `LOCATE_BOX_THRESHOLD`; no box = `unverified_objects`. Screen `wave1_cap3_screen.py` (coco_chair,
  gap 73.4) and fresh confirm `wave1_cap3_confirm.py` (coco_chair3: invented 92.7% unverified vs 6.7% verified, gap CI
  76.9 to 93.4; 46.9% of inventions flagged, 0.5% of present objects). Photos only (flat images get
  `VERIFY_OBJECTS_FLAT_NOTE`: round 21 flagged a third of objects on charts, documents and signs, with no truth there);
  never Grounding DINO; SAM 3 gated -> `VERIFY_OBJECTS_UNAVAILABLE_NOTE`. Changing the matcher, the query name or the
  floor needs the confirm again.
- **`deep=true`** is LFM2.5-VL-3B in bf16 with 4 tiles (`lfm.LfmCaptioner`, revision `35a118d`, ~35 s): it adds
  detail, not accuracy per word. Seeded with `CAPTION_SEED` per image since 2026-12-02 (same sampling, now repeatable).
  Its Moondream2 fallback keeps the loop stop (`repetition.py`) and the crop rule. **Do not add `cut_loop` to the LFM
  captioners**: on ~2,100 cached shipped LFM captions it found no real loop, and all 7 hits it did find were documents
  whose rows legitimately repeat (a table, a form, a packing list), where it would cut real content (Wave 0A check).
- **`region=[x1, y1, x2, y2]`** crops before captioning (`images.crop_region`: 15% pad each side, at least 32 px).
  Changing the pad means re-running gate R on fresh questions.
- Florence-2 runs in bf16 on CPU for every consumer and still backs `dense_region_caption`, flat-image
  detection and counting, the composition subject box and `process`. Anything re-measured against an fp32 figure has
  to be re-measured in bf16.
- LFM weights are under the LFM Open License v1.0, downloaded on first use, not redistributed.
- **The ONNX decode uses IO binding and flushes denormals** (`lfm_onnx._step`, `denormal_as_zero`, Wave 0B `S1`,
  2026-12-02): 40/40 replies identical, speed level (7.64 -> 7.56 s median), not a gain. The export's KV cache grows
  each step, so a pre-allocated cache does not apply. Re-run VisionBench `wave0b_s1_iobinding.py` after changing it.
- **The ONNX captioner encodes each image once** (`lfm_onnx._features`, speed plan S3, 2026-12-16): the last image's
  vision tokens are kept, keyed by a digest of the exact processor tensors, so a second ask about one image (control
  question, `lfm_check`, `verify_presence`) skips the encode. 100/100 replies identical, repeat asks 4.10 -> 2.37 s.
  Re-run VisionBench `speed_s3_lfm_encode_cache.py` after changing the key or the processor call.
- **The ONNX captioner builds its sessions in parallel** (`lfm_onnx.LfmOnnxCaptioner(parallel_load=True)`, NEXT_GEN
  R2, 2026-12-22): the decoder, vision and embed sessions and the processor are built on a 4-worker pool, each session
  with its own `SessionOptions`. Load 8.72 -> 5.16 s on warm files (x0.59), replies 40/40 identical to the shipped
  serial build (VisionBench `speed_r2_parity.py`), `MODEL_MEMORY_GB` 8.7 -> 8.8 (+62 MB working set). A failed build
  re-raises its own exception type (`tests/test_lfm_onnx.py`), which the Moondream2 fallback depends on. Cold-file load
  is not measured. `parallel_load=False` is the serial build. `lfm3_onnx.Lfm3OnnxBoxCounter` does the same for its
  two sessions, tokenizer (the long pole, ~3.5 s) and image processor: 7.02 -> 3.64 s (x0.52), 20/20 box replies
  identical apart from their own `seconds` (`speed_r2_lfm3_parity.py`, amended after run 1 to leave that field out),
  peak with a call +17 MB, so `MODEL_MEMORY_GB` stays 4.5 (`tests/test_lfm3_onnx_load.py`).
- **llama-server runs on the GPU unless told not to.** The winget llama.cpp build defaults to Vulkan offload; any
  llama.cpp run here sets `LLAMA_ARG_N_GPU_LAYERS=0`, `LLAMA_ARG_DEVICE=none` and `LLAMA_ARG_MMPROJ_OFFLOAD=0` and
  checks `-v` for "offloaded 0/31 layers".

### `query_image`

Plan (done 2026-11-05): [Future_Ideas/archive/Query_Image_Improvement_Plan.md](Future_Ideas/archive/Query_Image_Improvement_Plan.md).

- **LFM2.5-VL-3B ONNX answers** (`analysis.vqa_answers`, `AppContext.answerer`, the default caption's proxy, so one
  loaded copy serves both). `--vqa-model moondream`, or a load failing with `OSError`, `ImportError` or
  `MemoryError`, falls back to Moondream2.
- **Text and name lookups get the `ocr` reading** in front: `VQA_TEXT_QUESTION` (text words, plus What/Which/Who/Where
  questions naming a name, number, price, sign, logo or UI element, not "what colour"), `VQA_OCR_PREFIX`, at most 160
  words (`VQA_OCR_WORDS`), `VQA_TEXT_SUFFIX`.
- **The OCR context is cleaned, then excerpted** (2026-11-04, `analysis.clean_ocr_page` then `smart_ocr_excerpt`, called
  by `lfm_vqa_prompt`): a reading under 2 word characters (kept for a letter/digit/number/numeral/initial question when
  ASCII) or, **from PP-OCRv6 English only** (`_english_ocr`: the engine sets `sharpened_pass`; EasyOCR readings keep
  their CJK), a CJK-only reading of 6 or fewer characters on a question that does not mention CJK, is treated as empty;
  a reading over 160 words keeps those and appends up to 2 `[-6, +18]`-word windows around question anchors found only
  past them, after " / ... / ". Quote it as **+17 of 3,789, screened on seen sets, not gated** (Gate V8 screen, arm NE:
  N +10, E +7, none lost), **confirmed on fresh questions by Gate V9** (round 31, 918 questions: +4 / 0 on the 55 it
  changes, 78.5 -> 79.0%). The prompts are frozen in VisionBench
  `vqa_gate_v8_screen.py`, checked by `vqa_v8_src_parity.py` (1,712/1,712 routed prompts identical); changing them needs
  a fresh round. The CJK rule is engine-specific noise: re-check it when `ocr` changes engine. `VQA_TEXT_QUESTION` is
  unchanged: the wider R regex (+13 / 0 on the seen sets) tied +5 / -5 on round 31 and does not ship (Track 11 closed).
- **Other What/Which/Who/Where questions get a presence check first** (`presence_check`, default on;
  `VQA_PRESENCE_CHECK`, a "no" adds `VQA_ABSENT_SUFFIX`). It failed one gate rule (-1.7 on other changed questions,
  limit -1.0) and shipped on the user's decision: quote -1.7 as the measured figure. Control questions start
  "Looking", so `check_consistency` never checks them.
- **`check_consistency`** asks a rephrased control question, sharing one OCR reading with the answer, and judges
  agreement by question kind (`analysis._answers_agree`, `VQA_AGREE_COVER`). The control is routed as the question it
  rephrases (`vqa_answers(route_as=question)`, Wave 0A 2026-12-02): before, a What/Which/Who/Where text lookup's control
  ("Looking carefully ...") missed the start-anchored lookup pattern and went without the OCR reading, in Gate V5 too.
  Re-measured on round 29 (`wave0a_consistency_ocr_control.py`, 89 controls re-asked): flags 12.1 -> 8.7%, quiet on
  right 92.5 -> 96.7%, catches wrong 30.8% (same), error ratio 3.2 -> 4.65x. It carries no signal on absent-object
  questions, and an unflagged answer is not a checked one.
- **`verify_presence`** (opt-in, Q2-F, shipped 2026-12-01; `analysis.verify_presence`): on a question
  `question.presence_target` parses ("Is/Are there X?", not one `VQA_TEXT_QUESTION` routes to OCR) answered yes,
  `detect_objects` runs at its defaults and, only if it boxes nothing, `count_objects` at its defaults (C1, `lfm_check`
  and C3 included); neither finding X turns the answer into `VERIFY_PRESENCE_NO`, the model's answer kept in
  `presence`. A failed check keeps the yes. It is Q2 arm B, which missed its re-score bars narrowly and was **waived
  by the user 2026-11-30 to one fresh round**; VisionBench `q2f_gate.py` passed on round 39 (false yes 17.6 -> 6.9%,
  drop CI 7.3 to 14.5; recall 100 -> 99.6%; scenes/materials 100%; +11.2 s median on a yes). Round 39 was easier than
  C4 (shipped 17.6% vs 41.9% false yes): quote the drop. The parser and decision are the gate's verbatim; parity on all
  518 recorded rows (`tests/q2f_replay.json`). Not measured with `check_consistency` or on flat images. With
  `check_consistency`, an overturned yes reports `consistent`/`confidence` for the answer given (re-judged against the
  control answer) and keeps the model's own agreement in `presence.model_consistency` (Wave 0A). After a SAM 3
  `detect_objects` miss, its `count_objects` step passes `sam3_count=0` to `crowd_range` instead of calling SAM 3 at 0.3
  (same output: the floor, NMS and envelope filter are monotone), saving ~7 s when `possibly_more.upper >= 3`.
  Changing the parser, order or either tool's defaults needs a fresh round.
- **`answer_confidence`** (default on, `confidence`, X1/X2, 2026-12-18; `vqa_confidence.py`, `data/vqa_calibrator.json`):
  a logistic calibrator over the answer's token probabilities (`LfmOnnxCaptioner.answer_with_probs`, read off the
  logits the step already computes; sampling untouched), the question kind, the OCR / absent-hint prompt route and a
  "there is none" answer. VisionBench `x1_vqa_calibrator_v2.py`: fitted on rounds 31+32 (1,834), cut 0.933 fixed out of
  fold. **`status` confirmed on round 34** (`x1_vqa_confirm_r34.py`, rules `d0d988f`, result `08a5cc7`; `confirmed: true`
  shipped on the user's decision): 194 of 916 unseen questions confident (21.2%), right 95.4% (Wilson 91.4 to 97.5), the
  rest 79.4%, reliability bins on the diagonal. The cut is the fragile part (without the type the round-31 cut failed). The image type was dropped (11% time, no ranking gain). Parity
  (`x1_vqa_confidence_parity.py`): 40/40 answers byte-identical, probabilities free (-0.16%). Not on Moondream2 answers,
  `structured_analysis`, or a yes `verify_presence` overturned (moved to `presence.model_answer_confidence`); not
  measured with `check_consistency`. `batch_analyze_images` does not add it. Changing a feature, the weights or the cut
  needs a fresh round.
- **`include_context`** (opt-in, Output_And_Ingestion_Plan step 2, 2026-12-07) adds `context_used` per image.
  - It is filled by `vqa_answers(context=...)`, only for the path that actually answered: LFM, or the Moondream2
    fallback.
  - `ocr.text` is `analysis.vqa_ocr_quote`, the same string `lfm_vqa_prompt` quotes. `lfm_vqa_prompt` is now built
    on it. VisionBench `vqa_v8_src_parity.py` still gives 1,712 of 1,712, and `tests/test_vqa_answers.py` checks that
    the reported text is the quoted text in each case.
  - It describes the main answer only, not the control question.
- The cross-check counts with `analysis.count_image`: `count_objects`' steps at its defaults **without** C1's LFM3 boxes
  or `count_agreement` (C1 was not measured inside `query_image`).
  `question.py` extracts count nouns (whole-word fillers; a verb that is also a noun ends the noun only before a
  preposition, article, quantifier or the end).
- Changing a routing regex, prompt, suffix or agreement rule means a fresh round. The prompts each gate measured are
  frozen in VisionBench (`vqa_shipped_20261024.py` for the pre-V5 ones), so older gates still measure their own
  baseline.
- Moondream2 stays loaded only for `measure_framing`'s two questions.

### `classify_image`

CLIP zero-shot over the caller's labels (`CLASSIFY_TEMPLATE` "a photo of {}", `Aesthetic.zero_shot`, the
`score_aesthetics` model). Gate Z2's 98.5% is an upper bound (famous Commons images); gate Z's everyday photos are
the realistic estimate. It always picks one of the labels. Routing `query_image` questions that list options to it
would need its own gate.

### `measure_framing`

Named `critique_composition` until 2026-11-03: it measures framing, it does not judge it, and every history entry and
VisionBench script before then uses the old name. Plan (done):
[Future_Ideas/archive/Critique_Composition_Improvement_Plan.md](Future_Ideas/archive/Critique_Composition_Improvement_Plan.md).
`background: {busy, reliability}` (`check_background`, off by default since 2026-11-03) is Moondream2's answer to `BUSY_BACKGROUND_QUESTION`, a hedged hint (69% agreement
with the user's blind calls). Moondream2's `query` is seeded per image (`MOONDREAM_SEED`, speed plan 2026-12-16), so its
three answers repeat on the same image; the re-score (`speed_seed_moondream.py`) left subject, busy and critique level.
Without `target_subject`, Moondream2 names the subject (`MAIN_SUBJECT_QUESTION`) and
Florence-2 boxes it; a box covering 95%+ of the frame (`_WHOLE_FRAME`) defers to the largest central dense region.
Background blur, subject focus and awkward crops are not shipped: nothing measured matched the user's calls.
`framing`'s `horizontal`/`vertical`/`size` (`geometry.placement`) are K1's bins exactly (five equal fifths per axis
on the box centre; size at 0.10/0.40/0.75), checked bin-for-bin against VisionBench's scorers on 448 cached boxes;
changing a bin means re-scoring. No `touching_edges`: edge contact did not mean "cut off" in K1. Gate K3 (2026-11-03)
tried LFM2.5-VL for all three Moondream2 questions and every swap failed (prose, naming −7, busy −20.5): Moondream2
stays, and a prose gain needs a different approach than re-prompting LFM.

### `detect_objects`

- **SAM 3 on photos and flat images** (`sam3.py`, `facebook/sam3`). Its post-processing is what the gates measured:
  processor at 0.05, top 300, floor 0.125 (`LOCATE_BOX_THRESHOLD`), class-agnostic NMS at IoU 0.5, then Grounding
  DINO's envelope filter. Change any step and re-run VisionBench `replacement_gate2.py`.
- **The image encode is cached for the last image** (`Sam3Detector._vision`, Wave 0B `S2`, 2026-12-02): keyed by a
  digest of the exact `pixel_values`, passed as `vision_embeds`. 80/80 identical, 4 names on one image 26.6 -> 8.9 s,
  235 MB held. A change to the processor call or the key needs VisionBench `wave0b_s2_sam3_cache.py` again.
- **bf16 on CPU** (speed plan Q3, 2026-12-16): loaded in bf16, the pixels cast at the encode (the cache key stays the
  float32 pixels), outputs cast back to float32 before the unchanged post-processing. Peak 6.4 -> 3.3 GB, resident
  4.5 -> 2.5, speed level. VisionBench `speed_q3_sam3_bf16.py` on the sets SAM 3 shipped on: detect recall 76.4 ->
  76.1% (CI -0.8 to +0.3), absent boxed unchanged, P2's zero decision changed on 1 of 174 round 40 rows; source parity
  40/40. Not re-run: `verify_objects`' coco_chair3 and Q2-F's round 39. Other devices stay float32 (not measured).
- **`object_names`** (2026-12-05, Structured_Output_Plan step 3) loops `_detect_one`, the single-name code, over the
  same image list, so each value is what a single-name call returns (live parity 88/88 on SAM 3, 88/88 on the
  fallbacks). Keep it calling that code; no merged tally or summary across names. Every result also carries
  `image_size` and `bboxes_norm` (`analysis.add_image_geometry`, additive, called last), as `count_objects` does.
- **The first box is the one to trust** (right 71-73%); the rest are candidates. Dropping boxes CLIP rejects cost
  too much recall.
- **SAM 3 is gated** on Hugging Face: without access the load raises an `OSError` subclass and
  `detection_policy._photo_detect` falls back to Grounding DINO at 0.35 (Florence-2 on flat images). The result's
  `detector` says which ran.
- "Flat" is the router's pixel test (under 10 colours per 1,000 pixels, not greyscale with tonal range), so most
  JPEG screenshots take the photo path.
- **SAM 3 needs transformers 5.** Moondream2 is pinned to `5d6c926` (the 2025-06-21 weights). The transformers 5
  fixes are load-bearing: `use_fast=False` in `aesthetic.py`, `florence2.py`, `grounding_dino.py` and `dinov2.py`;
  CLIP's `pooler_output` (`Aesthetic._projected`); Florence-2's `clean_up_tokenization_spaces` forced on; and two
  module-level Grounding DINO patches (phrase position ids, float position embeddings). Grounding DINO's scores
  still differ from 4.57 by up to 0.012 (Swin's arithmetic order); every replayed decision held. Meta's own `sam3`
  package is GPU-first and was not used.

### `count_objects`

The first plan is closed (archived); C1 and C2-under-C1 shipped from
[Future_Ideas/archive/Counting_Improvement_Plan_2.md](Future_Ideas/archive/Counting_Improvement_Plan_2.md) on 2026-11-27. What ships, in order:

- **Grounding DINO on photos at 0.425** (`COUNT_BOX_THRESHOLD`); `DEFAULT_BOX_THRESHOLD` 0.15 stays for every other
  Grounding DINO caller, which were not re-measured. **Florence-2 on flat images** (`drop_group_box=True`).
- Boxes dropped on both paths: the whole-group envelope (`geometry.envelope_indices`), then parts and
  near-duplicates (`geometry.nested_indices`: IoU >= 0.55 with a kept box; or 90%+ inside a larger kept box and
  under 0.85 of its area, unless that box holds 2+ barely-overlapping nested boxes, which makes it the group box).
- **`possibly_more`**: unreturned boxes in [`COUNT_RANGE_FLOOR` 0.18, threshold) that are neither on nor inside a
  counted box. It only ever points upward. It and `crowd_range` are computed against `detector_count` (the user's
  choice, 2026-11-27): they were calibrated on Grounding DINO, so never compare them with a count LFM3's boxes made.
- **`crowd_range`**: SAM 3 at `CROWD_RANGE_SAM3_FLOOR` 0.3 against Grounding DINO, shown when either is 4+
  (`CROWD_RANGE_SHOW`), run only when `possibly_more.upper` >= 3 (`CROWD_RANGE_RUN_UPPER`). With that run gate it holds
  the truth on about 80% of crowds (80.4% Gate K, 80.6% on fresh round 36); 86% was the always-on figure. Wave 1's
  2-of-3 display rule (C-Crowd) failed its confirm 2026-11-29 (80.6%, level with shipped): don't retry it; the misses
  are crowds every model undercounts. On generalist images it
  mostly marks an overcount of 1-3 objects, not a crowd. The 0.3 was picked by looking; changing it needs a fresh set.
- **`lfm_check`** (default on). Photos: a count of 1 whose box scores under `COUNT_CHECK_WEAK` 0.6 becomes 0 when
  LFM answers "no" to `COUNT_CHECK_PRESENCE`; a 0 with a candidate in [0.18, threshold) becomes 1 when LFM's count
  (`COUNT_CHECK_COUNT`) is 1+ and presence says "yes". Flat: any count becomes 0 on a presence "no"; a zero is never
  raised. The prompts, 0.6 and the reply parsing were fixed before the gates; changing any of them needs a fresh set.
  `estimates.vqa` (opt-in) asks LFM too.
- **C1, LFM3 box count** (2026-11-27, arm `gate_shipped0_lfm3_boxes`, `analysis.lfm3_box_count`): after `lfm_check`, on
  photos at the defaults and on flat images the router picked (not `clip_art` forcing Florence-2 onto a photo), a count
  of 1 or more becomes LFM3-VL-2B's box count (`lfm3_onnx.Lfm3OnnxBoxCounter`, ONNX `q8`, revision `66c9ffa`, cache name
  "LFM3-VL ONNX", 4.5 GB peak / 4.0 resident since speed plan M2 turned off its memory patterns; 12 threads since Q4) after the envelope and nested filters (`lfm3_boxes.parse_norm_boxes`).
  A 0 is never sent; an unparsed reply keeps the count; LFM3 unavailable keeps it with `box_check.skipped`. `bboxes`
  become LFM3's with `scores` null, `count_basis: "lfm3_boxes"`, `count_model`, and `detector_boxes` keeps the replaced
  ones. **The prompts, budgets (512 image / 1536 answer tokens), decoding and parser are VisionBench's verbatim**
  (`plan_c0_controls.py`, `lfm3_stage0.py` at `d2a30f4`); a paraphrase is a different arm. Parity: 231/231 and 300/300
  cached replies replay identically (`tests/c1_lfm3_replay.json` keeps 25), 3/3 live answers byte-identical
  (`plan_c1_src_parity.py`). Gates: photos round 33 44.6 -> 55.4% (+10.8, CI 6.5 to 15.6), flat round 35 62.0 -> 78.0%
  (+16.0, CI 11.0 to 21.3), flat absent 88.0% both. **Controls**: under the literal names 7/8 negatives,
  `neg_spotted_ball` ("ball") counting 19, **waived by the user 2026-11-26**; under the fixture names the flat presence
  check zeroes the "petal" negatives before C1 runs, as it did before (the 2026-10-29 amendment). `count_image` (the
  `query_image` cross-check) does **not** run C1: it was not measured inside `query_image`.
  **Re-measured on onnxruntime 1.32** (2026-12-21; 1.32 is the floor because 1.30 cannot load the LFM ONNX exports
  from huggingface_hub 2's shared blob store on Linux, macOS or Docker): LFM3's replies are not byte-identical to
  1.30's (101 of 231 photo and 95 of 202 flat replies differ in text), so both confirm gates were re-run live with
  their own `run`/`score`: photos round 33 55.0 -> 54.1% exact on the gate's own summary (paired +2 / -4), flat
  round 35 78.0 -> 78.7% (+4 / -2), every verdict rule still passing; the 18 C0 controls hold as before (8/8 and 7/8
  negatives, 9/10 positives). LFM2.5-VL, PP-OCRv6 and MUSIQ outputs were identical on the fixtures. VisionBench
  `results/*_ort132.*`.
- **C3, the crop check** (Wave 1, shipped 2026-11-29, `analysis.crop_check`, called last in `finish_count`'s photo
  branch): on a `grounding_dino` count of 1 or 2 with `count_agreement.agree is False`, each box is cropped, LFM3 asked
  `COUNT_CROP_CHECK_TEMPLATE` (`Lfm3OnnxBoxCounter.crop_check_reply`), and only on an explicit "NO: <other>" CLIP votes
  (`COUNT_CROP_CHECK_CLIP_PROMPTS`); a box is dropped when the name loses. `count` = boxes kept, never more than before;
  `count_basis` and `count_agreement` still describe the count before it; `crop_check` holds the replies. Prompts,
  budgets and `_parse_denial` are VisionBench `step3_c3_gate.py` verbatim; parity on all 242 cached items
  (`tests/c3_crop_check_replay.json` keeps 39). Gate: look-alike absent zero rate 43.5 -> 63.0% (CI 12.0 to 28.3),
  present 1-2 -1.4, no present object to 0. Latency 4.36 s median when it runs, over the 3.5 s budget (accepted by
  the user). Photos only (flat images lost presence on the screen); `count_image` does not run it; the C0 controls
  never trigger it, so test a change on round 38, not the controls.
- **P2, the crop check on agreeing counts** (Lagging_Tools Wave 1, shipped 2026-12-04, `analysis._agreeing_trigger`):
  the same check also runs on a `grounding_dino` count of 1 or 2 with `count_agreement.agree is True` when the highest
  Grounding DINO score among the counted boxes (`detector_boxes.scores` after C1, else `scores`) is under
  `COUNT_P2_SCORE_TRIGGER` 0.55, or SAM 3 at `LOCATE_BOX_THRESHOLD` boxes nothing (asked only when the score does not
  fire; SAM 3 unavailable leaves only the score half). `crop_check.trigger` says `disputed`, `agreeing_low_score` or
  `agreeing_sam3_zero`. Fresh gate on round 40 (VisionBench `wave1_p2_gate.py`, rules fixed before the run, owner
  blind-checked labels): look-alike absent zero rate 55.7 -> 72.9% (+17.2, CI 12.0 to 22.4) on 192, present 1-2 exact
  93.2 -> 92.4% on 118 (one tractor sent to 0); the SAM 3 half made 23 of the 33 fixes. Shipped on the user's
  decision (2026-12-04), its cost accepted: SAM 3 on most agreeing 1-2 counts. Parity: all 81 cached rows replay (`tests/p2_replay.json`),
  live source vs gate 71/71 (`wave1_p2_src_parity.py`: +14.8 s median where it did not fire, +12.4 s where it did). The gate used the score from a separate Grounding DINO detect after
  `drop_nested`; shipped reads it from the result (same boxes, same scores). Changing either trigger needs a fresh round.
- **`count_reliability`**: round 26's table for a count C1 did not make; `COUNT_RELIABILITY_LFM3` (round 33 photos,
  round 35 flat, present objects, `plan_c1_reliability.py`) for one it did.
- **`count_agreement`**: under C1 (`analysis.fused_count_agreement`), LFM2.5's `COUNT_CHECK_COUNT` reply (reusing the
  rescue's) against the reported count, on both paths, with `COUNT_AGREEMENT_FUSED` (VisionBench
  `plan_c2_fused_agreement.py`, the original C2 rule committed before the run: photos round 33 85.6% vs 29.8%, flat
  round 35 87.8% vs 44.9%, one set each). If LFM3 cannot load, photos fall back to step C2's original comparison with
  `detector_count` (`COUNT_AGREEMENT_EXACT`, rounds 26 and 27) and flat images get none. Metadata only, never changes
  `count`. `count_image` does not ask it. Changing the prompt or parser means re-running C2.
- `consensus` is opt-in; `separable` and the ambiguity fields were removed 2026-12-24 (see "The tool contract"). **`count` is never rewritten by the silhouette check**:
  `count: 1` beside `silhouette.lobes: 8` is two methods disagreeing, which is information. A low count on something
  expected to be many means "could not separate them".
- **Tune against VisionBench's counting fixtures, never one image, and hold all 8 negative controls.** Any idea that
  zooms in, matches appearance or reads interior contrast turns the spotted ball into many objects (interior colour,
  tiling, CountGD exemplars, LFM's own flat count all did). Test a new idea against `neg_spotted_ball` first.
- **Don't spend another pass on `tests/sample.jpg`'s flower**: every detector-side approach returns 1, and the contrast
  is not there (solidity 0.984, interior boundary strength 0.87). Also closed: CountGD (worse on every measure; also on real crowds, 2026-12-24: exact 40 -> 34 of 64), SAM 3 as a
  counter (returns 0 for "ball", "rod"), tiling, exemplars.
- Converting a checkpoint: safetensors deduplicates shared tensors, so restore the aliases from `__metadata__` and
  check substantive missing keys rather than trusting plausible outputs.
- Open gaps: hard negatives (a verified-absent object counted about 7 times in 10, measured before C1), patterned
  objects counted part by part by LFM3 (the spotted ball), and **C3 zeroing a present object on a flat-looking photo**:
  on onnxruntime 1.30 "petal" on `tests/sample.jpg` went 1 -> 0 (LFM3 called the flower a colour wheel, CLIP agreed;
  accepted by the user 2026-11-29). Since the onnxruntime 1.32 move (2026-12-21) that image no longer shows it: LFM3's
  petal reply parses (it looped to the token cap on 1.30), C1 counts 14 and C3 does not run, now pinned by
  `test_count_objects_lfm3_counts_the_sample_flowers_petals`. That is a numerical change in LFM3, not a C3 fix: the gap
  stays open for other flat-looking photos, and a fix still needs a fresh round. The collapse-estimate test passes
  `lfm_check=false` to stay on the detector's count.

### `spatial_relations`

It measures; the calling model judges (a small VLM's "is anything wrong" answers were defaults, not observations).
Grounding DINO boxes (best-scoring box per requested name, so **one instance per name**: give two same-class objects
distinguishing names), SAM2 masks, `geometry.py` measurements. It stays on Grounding DINO + SAM2: SAM 3 was shipped
here and reverted the same day (it matched the wrong instance and its masks stop short of a hand). Prefer aggregate
statistics over a mask (overlap fractions, distance transforms, band centroids) to skeleton-based ones, which
inverted on real photos, and validate every new metric against a negative control as well as a positive one.

**`boxes`** (opt-in, P6, shipped 2026-12-23 on the user's decision; `locate_related(boxes=...)`): one pixel box or null
per name says which instance is meant; a boxed name skips Grounding DINO and carries `box_source: "caller"` and a null
score. Oracle run VisionBench `p6_oracle_boxes.py` (rules `51df035`, result `8431035`; round 12, seen, labelled boxes):
contacts 88 -> 99 of 106 (CI 4.7 to 17.0 points), separate pairs called touching 23 -> 5 of 53 (exactly its limit).
Quote it only as "with the correct boxes supplied": whether callers pick the right box is not measured. Boxes 10% off
lost 6 of 37 contacts on one-of-each pairs, so it is for several instances only. `query_image`'s cross-check does not
pass it. Clipping is `segment`'s (`_clip_pixel_box`). Parity `p6_ship_parity.py` 159/159.

### Mask export (`masks=true` on `detect_objects` and `spatial_relations`)

Track N 1a, shipped 2026-12-19 on the user's decision (`masks.py`, `analysis.add_masks`). Both return **SAM2** masks as
COCO compressed RLE (`masks.rle_encode`, VisionBench `masks_export_gate.py`'s verbatim, byte-identical to pycocotools on
300 random masks; `tests/test_masks.py` pins its strings): `detect_objects` prompts SAM2 with each returned box as int
pixels (the RGB image), `spatial_relations` returns the mask it measured. Gate (rules `c2df303`, result `7f9fbc9`, 281
COCO photos): top-box IoU SAM2 0.808 / SAM 3's own 0.822 / box filled 0.609; spatial 0.803 / 0.599; M5 (masks >= 90%
inside their box, pooled) **failed at 88.4%** because SAM 3's own masks on candidate boxes spilled out (84% inside vs
SAM2's 98%, spatial 99.6%): the user waived M5 and chose SAM2 for both. Not measured on flat images or on fallback
detectors' boxes (masks are still returned there). Default output is unchanged; `max_boxes` cuts `masks` with the other
per-box fields. Parity: `masks_ship_parity.py`. Changing the prompt boxes, the mask source or the encoder means re-running
the gate.

### RGBA cutouts (`cutouts=true` on `detect_objects`)

Track N 1b, shipped 2026-12-20 on the user's decision (`cutouts.py`, `vitmatte.py`, `analysis.add_cutouts`). Each of the
first `CUTOUT_MAX` (10) boxes, after `max_boxes`, gets a transparent PNG in the annotator's temp folder (`cutout_*.png`,
pruned at 24 h like annotated images): the box's SAM2 mask (`add_masks`' own when `masks=true`, else SAM2 on the kept
boxes) with its edge refined by **ViTMatte-small** (hustvl, Apache-2.0, `VITMATTE_REVISION`; Chinese-developed, shipped
under the 2026-12-20 preference rule on a clear win). Gate VisionBench `cutout_matting_gate.py` (rules `df902d6`,
result `b828c82`; AIM-500 + alphamatting.com, non-commercial sets kept out of git, SAM2 on the truth's box): SAD raw
26.8, feather 30.0, pymatting 26.0 (failed, -3.2%), ViTMatte 23.7 (-11.8%, CI above 0; hard-edge tercile -21.8%); half
the error left is the mask's shape outside the band. The matting step is the gate's verbatim **at the gate's scale**
(`CUTOUT_SIDE` 1024, band `CUTOUT_BAND_PX` 10, crop padded 3k): the image and mask are resized to 1024 and the alpha
back. **Raw-mask fallback** (the user's rule): ViTMatte unavailable or raising, or a trimap with no foreground (mask
thinner than the band) or no background (mask fills its crop), the cases the gate did not score: `alpha: "raw_mask"`
with `fallback_reason`. RGB is the image's own (no foreground colour estimation: not measured). Default output is
unchanged. Parity: `cutout_ship_parity.py` (`ab88a3e`): 39 of 40 gate items identical, the 40th the designed fallback; the shipped path (SAM2 at the image's own size) scored SAD 28.7 vs the gate's 30.1 on 39. Changing the scale, band, crop, model or revision means re-running the gate.

### `segment` (prompted SAM2, no name)

Track N 1b's second half, shipped 2026-12-20 on the user's decision (`analysis.segment_prompted`, `Sam2.segment_prompt`):
a box and/or clicks (all on the object; no background clicks, not measured) give one SAM2 mask, the candidate SAM2
scores highest. Gate VisionBench `prompted_segment_gate.py` (rules `830fb83`, result `f0636fe`; 281 COCO photos, prompts
from the truth): IoU box 0.796 (box filled 0.616), one click 0.602 (**failed** its 0.65 bar), three clicks 0.718, box +
click 0.798. The user shipped boxes and **three or more clicks** (`SEGMENT_MIN_POINTS`; the 0.718 was read after the
verdict, no rule was set for it); fewer clicks without a box are refused. `predicted_iou` is SAM2's own estimate
(Spearman 0.77 box / 0.69 three clicks against the true IoU), not a probability; `reliability` quotes the gate means. The
box is clipped and floor/ceil'd to int pixels. `cutout=true` uses `make_cutout` (the ViTMatte path above). Parity:
`segment_ship_parity.py` 40/40 identical (`cd1ab49`). Changing the prompt handling, candidate choice or the minimum means
re-running the gate.

### `estimate_depth` (relative depth)

Track N item 4, shipped 2026-12-20 on the user's decision (`depth.py`, `analysis.depth_report`). **DPT-Hybrid**
(`Intel/dpt-hybrid-midas`, Intel, MiDaS 3.0, Apache-2.0, `DEPTH_REVISION` `11eaf7a`) on CPU since 2026-12-21; Depth
Anything V2 Small shipped first (`83da005`, the user overriding Stage 0's tie-break) and the user switched back after
round 47, two ties going to the non-Chinese model.
- **Stage 0** VisionBench `depth_stage0.py` (rules `51eea02`, result `46ca9c9`; DIODE val 771, MIT, laser truth): pixel
  pairs whose true depths differ 25%+ ordered right: DPT-Hybrid 89.7% (indoor 93.3, outdoor 87.0), delta1 0.724, 0.34 s;
  Depth Anything 90.3% (95.8 / 86.3), 0.744, 0.26 s (+0.66, CI 0.18 to 1.13).
- **Round 47** `depth_round47_gate.py` (rules `7d46e56`, DPT comparison arm added before any label `56f9080`, result
  `0e92702`): 128 Commons images, 233 object pairs labelled blind by Gemini, boxes checked by SAM 3 (52 flagged, the user
  dropped 2). Box ranking on 183 clear photo pairs: Depth Anything (then shipped, ruled) 96.2% (Wilson 92.3 to 98.1),
  PASS; DPT-Hybrid 97.3% (indoor 97.9, outdoor 96.6), paired DA minus DPT -1.1 (CI -4.4 to +1.6). DPT's figures are the
  comparison arm's, through the same code, not a ruled verdict. Misses were outdoor thin or open objects (an arch, a pole,
  a tree), whose box median takes in what is behind them: `DEPTH_NOTE` says so. Gemini chose the pairs, so these are
  pairs a person finds clear, not hard ones.
- **Memory** as the server budgets it: 1.19 GB peak commit, 0.53 held (table 1.4 / 0.6, cache name "DPT-Hybrid").
- `inverse_depth` is Stage 0's pipeline verbatim; `closeness` rescales it per image (2nd -> 0, 98th -> 1 percentile,
  clipped), boxes take the median over the box, points the pixel, each with `rank` (1 = nearest); the map is a greyscale
  PNG in the annotator temp folder (`depth_*.png`, 24 h). No metres, no cross-image comparison.
- Parity `depth_ship_parity.py` 40/40 (`ee16bed`, again `e87a077` after the switch, which also reproduced round 47's DPT
  rows). Changing the model, revision, resize or scaling means re-running Stage 0, and round 47 for box ranking.

### `query_image(structured_analysis=true)` and the defect probe

- The anomaly signal is a learned probe (`defect_probe.py`, `data/defect_probe.json`) on Grounding DINO `hand` and
  `face` crops (padded 20 px), embedded with **DINOv2-large** (`dinov2.py`: CLS + mean patch token). The part count
  only reports an over-count as a `detector` observation.
- **Feature parity is load-bearing:** the slow `AutoImageProcessor` in float32. Don't switch to the fast processor or
  fp16 without re-checking. A CLIP probe file uses the unnormalised `image_embeds`.
- Rollback is a data-file change: `inspection._probe_features` reads the probe file's `backbone`.
- Round 7 (and the user's crop calls) is training data; measure the shipped tool on VisionBench `ai_defect_e2e.py`'s
  unseen images. More labels of the same kind made it worse; specificity is the open gap. DINOv2-base waits on a
  fresh test set.

### Other parts that carry rules

- **The tool contract** (2026-12-24, `Future_Ideas/archive/Release_Tool_Contract_Plan.md`): the server reports evidence and
  how reliable it is; the calling model judges. `analysis.*` keeps every internal (VisionBench reads them); what leaves a
  tool passes through `present.py` once, in `tools/__init__.py`: diagnostics dropped, floats rounded, compact text. To see
  raw output, register the modules on a bare `MCPServer`. `instructions.py` is what clients read at connect time. Limits
  and the ban on internal references ("round N", gate scripts) in any string a result can carry are pinned by
  `tests/test_tool_descriptions.py`: descriptions 2,000 characters, parameters 400, the list 50,000. **Figures that do not
  change what a caller does belong in `README_DETAILED.md`, not in a description.** `separable` was removed because it was
  a verdict on weak evidence ("no" wrong for 17 of 23 checked counts); `_separability` stays for VisionBench.
- **`score_aesthetics` is photography-biased**: blur lowers the score on a photograph, not on a flat graphic (that
  test was invalid, not a bug).
- **Opt-in flags surface unreliability rather than hiding it** (`verify_text`, `check_consistency`, `consensus`,
  `style_context`). A flag meant to catch a known failure must be tested against that exact failure: two shipped
  wrong once because their tests only checked the value's shape.
- **`batch_analyze_images` shares the tools' code** (Wave 0A, 2026-12-02): "caption" calls `analysis.caption_parts` /
  `caption_with_text` (the `caption` tool's default), "count" calls `analysis.count_report` (`count_objects` up to the
  silhouette), "detect" adds `add_box_trust`. Change the tool through those helpers, or the batch drifts again.
- **A tool's error text reaches the client only through `register_all`'s wrapper** (2026-12-24): mcp 2.4 replaces every
  exception but `ToolError` with "Error executing tool X", which hid the `--allow-urls` advice and memory refusals.
  `tools._EXPLAINED` (`ValueError`, `OSError`, `ModelMemoryError`) is passed on with its message; anything else stays
  hidden. Test an error as a client sees it (`tests/test_tool_errors.py`), not only the exception.
- **Tool results pass through `jsonsafe.finite_json`** (Output_And_Ingestion_Plan step 8, 2026-12-07): `tools.register_all`
  wraps every tool so a non-finite float leaves as `null`, never a bare `NaN` (which `pydantic_core.to_json` writes and
  strict JSON clients reject). Keep registering tools through `register_all`; `nan` stays valid inside the server.
- **The reasoner is retired** (2026-11-06, Tool_Assertions_Plan step D): `reasoner.py`, `--reasoner-provider` and
  `score_aesthetics`' `artistic_judgment` are gone. Interpreting a measurement is the calling model's job.
- **Every tool description opens with what it can and cannot assert**, with a figure (step A, 2026-11-06). A change
  that moves a measured figure updates that opening, `manifest.json` and the README's "What this server is" tiers.
- **Domain routing is a pixel test, not CLIP** (SigLIP2 called photos clip art). `adaptive_threshold` is on by default; its
  known failure is in the archived risk analysis.
- Technical IQA is MUSIQ via ONNX behind the `[iqa]` extra.
- Granite-Docling and `auto_verify_text` are gone; any reference to them is stale.

## `count_lobes` splits a silhouette, and the pixel floor is what makes it safe

`geometry.count_lobes` estimates how many repeated parts compose one mask, for when a detector collapses a group
into a single region. Two estimators, reported side by side and never reconciled: a distance-transform level
sweep that requires a count to hold across a *contiguous run* of levels (persistence without a merge tree), and
a hull-residual angular harmonic that only speaks for rosettes and returns `0` for *not measured* otherwise.

The hull step is not decoration. A raw radius profile reports a **square as four lobes** and a rod as two,
because those shapes are genuinely non-circular; dividing by the convex hull's radius measures *concavity*
instead, so every convex shape scores zero by construction and the negative controls pass structurally rather
than by tuning a threshold.

The constant that actually matters was found by sweep, not judgement: `_SMOOTH_FLOOR_PX`. A rod with ±2px edge
jitter — standing in for a photographic silhouette — **splits into 8 spurious lobes at a floor of 1.0px** and
holds at 1 from 2.0px upward, at every sigma tried. The scale-relative `_EDT_SMOOTH` term cannot defend against
this, because a tenth of a thin object's inradius is under a pixel. Raising sigma instead of the floor breaks
the positives: 8 discs at 40% overlap collapse to 1 at sigma 0.25. If you touch either constant, re-run the
whole case table, negative controls included.

## Where things live

`__init__.py` was 1,952 lines with all eleven tool definitions and their helpers inline. It is now ~250 and
holds only the entry point: `server()`, `app_lifespan`, and the per-model lazy factories.

- `tools/` -- the MCP tool definitions, grouped by domain (`text`, `detection`, `vqa`, `aesthetics`). Each
  module exposes `register(mcp)`; `tools.register_all` fixes the declaration order, which is the order a client
  sees the tools listed. Adding a tool means adding it to one of these, not to `__init__`.
- `protocols.py` -- the structural types the tools are written against (`Processor`, `VqaProcessor`,
  `Segmenter`, `AestheticScorer`, `InstanceDetector`) plus `AppContext`. They are `Protocol`s specifically so
  the tools can be type-checked without importing a torch-importing wrapper.
- `analysis.py` -- the cross-checks and measurements shared by tools (`_vqa_cross_check`, `_enrich_aesthetics`,
  `_separability`, the aesthetic comparison, the dispatch table).
- `images.py` -- `get_images`, the one place that knows a PDF becomes one image per page. A PDF is recognised by
  extension, Content-Type (parameters ignored) or the `%PDF-` signature; `pages` (1-based, every tool's `params.Pages`)
  renders only those pages; URL bodies stop at `MAX_DOWNLOAD_BYTES` (100 MB). Each rendered page carries its number and
  the page count in `Image.info` (`PAGE_NUMBER_KEY`, `PAGE_COUNT_KEY`); `images.page_scope` turns them into the
  `assessed_page*` / `reference_page*` fields, emitted only for PDFs of more than one page. No page limit, by the user's choice
  (2026-12-07). `tests/test_images.py` pins all of it without network or models.
- **Input limits** (2026-12-24, the owner's decision; all in `images.py`): `IMAGE_FORMATS` is the only list of decoders a
  file may reach, and adding one needs a reason; `MAX_PDF_PIXELS` (500 million) is checked from page sizes before
  rendering; a single image keeps Pillow's own 178-million refusal (its 89-million warning stays a warning, so 108 MP
  phone photos open). `question._short_gaps` shortens whitespace runs because `_SPATIAL_PATTERN` is cubic on them; the
  pattern itself is gate-frozen. `tests/test_images.py` and `tests/test_question.py` hold the attacks.
- **Images are read as a person sees them** (2026-12-24 code review; `images._as_seen`): turned upright by EXIF, 16-bit
  scaled to 8, transparency put on white, or on black when the pixels bordering it are mostly near white and under 20%
  near black (`_backdrop`; a table with pale cells and black text went 323 -> 0 characters without the second half).
  The user waived the VisionBench gate for this (94 of 9,733 benchmark images change noticeably; OCR sample only, counts
  and captions not checked). Upright opaque 8-bit images are untouched. A multi-page TIFF works like a PDF. PDFium is not thread-safe: every call to
  it, closing included, holds `_PDFIUM_LOCK`.
- **Fallbacks catch `memory.MODEL_UNAVAILABLE`** (`OSError`, `ImportError`, `MemoryError`), never `OSError` alone: a model
  that does not fit raises `ModelMemoryError`, and the fallback has to run then too. `tests/test_model_unavailable.py`.
- **Several pages are routed page by page** (`detection_policy.execute_detection`), not all by the first page.
- **Arguments are checked before a model runs** (2026-12-24 code review; `params.require_text`, `tests/test_tool_inputs.py`):
  blank names and questions are refused, and `structured_analysis` refuses `check_consistency` / `verify_presence`, which
  it never ran. A text check that could not run says so in `text_check.skipped`. `spatial_relations` and
  `measure_framing` render one page (`images.first_page`); one name in `spatial_relations` is measured, with a `note`.
- **CI runs the tests on Linux**: a Windows path form needs a platform check in its test, and results are rounded to 0.1
  pixel, so compare coordinates with a tolerance.
- **Test fixtures are described in `tests/README.md`**: update it with any fixture added or changed.
- **Release pipeline** (2026-12-24): actions are pinned to commits and `mcp-publisher` to a version and hash; `mcpb` comes
  from `.github/mcpb/package-lock.json`, in a job with no write access. Check edits with `uvx zizmor .github`. The bundle
  runs `uv run --frozen` with every extra, so it uses `uv.lock` and the OpenCV override (`uvx` ignored both);
  `tests/test_bundle.py` pins that. A non-loopback `--host` needs `--allow-remote`.
- `access.py` -- where images may come from (2026-12-24, the user's decision): local files only, unless the installer adds
  `--allow-urls` or `--allow-local-network` (independent; also `FUSION_VISION_ALLOW_*` for the `.mcpb` switches). It
  refuses a UNC path before any filesystem call (merely stat-ing one signs in to the host), and checks a URL's resolved
  addresses, every redirect hop and the connected peer. Any new way to load an image goes through `get_images`, or it
  bypasses this. `tests/test_access.py` holds the attacks.
- **Model pins** (2026-12-24): every `from_pretrained` / `hf_hub_download` / `snapshot_download` names a revision. Default
  models take theirs from `constants.MODEL_REVISIONS` through `model_revision(model_id)` (`main` for a repository the user
  chose). Only `moondream.py` may pass `trust_remote_code`; Florence-2 is built into transformers and must not. Changing a
  pin is a model change: check outputs first. `tests/test_model_pins.py` reads the source for all of it.
- `params.py` -- the `Annotated` parameter types. Their `Field(description=...)` text is what a calling agent
  reads at tool-selection time, so it is public contract, not decoration.

**`protocols`, `analysis`, `images`, `params` and `detection_policy` are all on the eager import path**, so the
torch-free rule below applies to them too: take constants from `constants`, never from a model wrapper.

## The idle timer measures completed calls, not attribute lookups

`IdleProxy.__getattr__` runs on every *attribute lookup*, and `get()` used to cancel and recreate a
`threading.Timer` — a fresh OS thread — on each one. A loop touching a proxy per page or per part paid that many
times over; `inspection._check_anatomy` alone does six lookups.

Worse, the countdown measured time since the last lookup, not since the call *returned*. Any inference longer
than the timeout was released while still running: `_value = None`, then `gc.collect()` and a Windows
`SetProcessWorkingSetSize` trim executing while torch was mid-forward-pass. The live local reference prevented a
use-after-free, but the working-set trim during inference is a real stall.

What ships now (`idle.py`): one self-rearming timer instead of one per lookup, `_last_used` updated when a call
*completes*, and an in-flight counter so `release()` defers while any call is running. `gc.collect()` moved
inside the lock — it was outside, so a concurrent `get()` could rebuild the model while the old one was still
being collected, briefly doubling resident memory on the exact path that exists to reduce it. `IdleProxy` also
grew its own `release()`: `proxy.release()` previously went through `__getattr__` and therefore *loaded* the
model in order to release it.

Regression tests in `tests/test_idle.py` cover all three: a call outlasting the timeout, thread count across 25
lookups, and `proxy.release()` on an unloaded proxy.

Since 2026-12-24 the timer waits only the time that is left and releases while still holding the lock, so a call that
starts as the timer fires cannot lose its model.

## A load has to fit: `MemoryManager` releases idle models first (2026-10-25)

The 2026-10-24 test-server deaths were **commit exhaustion**: Windows logged a low-virtual-memory condition with one
python.exe at 26.8 GB of commit, and two earlier crashes were access violations in torch's allocator (`c10.dll`).
`memory.MemoryManager` (torch-free, on the eager path) is shared by every `IdleReleased`. Before a factory runs it
reads live free RAM and commit (`GlobalMemoryStatusEx`; free RAM + swap on Linux), compares them with the model's
`constants.MODEL_MEMORY_GB` estimate plus `MEMORY_RESERVE_GB`, and releases least-recently-used idle models
(`try_release`, never mid-call, never blocking on another model's lock) until it fits. Still short on commit: it
raises `ModelMemoryError`, a tool error rather than a dead server. Short on RAM alone: it loads with a warning.
`--memory-budget GB` adds a soft cap. Loads are serialised. This runs in `persistent` mode too, which is what lets the
session-scoped test server pass (523 of 523, 25 releases to make room; `Future_Ideas/archive/memory_manager.md`).

Two things to know. **The cache name is the table key**: a new `_lazy(factory, "Name")` in `app_lifespan` needs a
`MODEL_MEMORY_GB` entry (measure it with VisionBench `model_memory.py`) or it is estimated at 1 GB. And **the table is
peaks, measured** (2026-10-25, one fresh process per model, one call): the private-bytes delta the server logs after
each load misses what a call adds (SAM 3 +3.2 GB loaded, 6.5 GB peak; Grounding DINO 0.7 / 1.9; SAM2 0.2 / 1.3) and
reads ~0 for PP-OCRv6, EasyOCR and ImageQuality, which load on first call, so a logged size only ever raises a figure.
`constants.MODEL_MEMORY_GB` / `MODEL_RESIDENT_GB` are the current figures (Moondream 5.0 / 4.1, LFM2.5-VL bf16 7.0 / 6.6,
LFM2.5-VL ONNX 8.7 / 7.7, LFM3 ONNX 4.5 / 4.0 since M2, SAM 3 3.8 / 2.4 in bf16 since Q3, 2026-12-16); the 4.5 / 6.4 / 7.9 GB quoted here before were earlier readings. Everything loaded at once would peak near 45 GB.

**Heavy calls are checked too, not only loads.** `MODEL_RESIDENT_GB` is what a model holds between calls; a call needs
`MODEL_MEMORY_GB` minus that on top, on every call. A call adding at least `CALL_CHECK_MIN_GB` reserves its extra
while it runs (`MemoryManager.calling`, entered by `IdleProxy` around each method call): calls run side by side when
they fit, wait for each other when they don't, and with nothing running a call releases idle models or is refused.
Reservations are per thread and a thread never waits on its own, so a model method that calls another proxy cannot
deadlock; keep it that way if a wrapper ever starts calling proxies.

**A release has to hand memory back to the OS, on Linux too** (2026-12-21). `idle.trim_working_set` runs after every
release: `SetProcessWorkingSetSize` on Windows and, since that date, glibc's `malloc_trim(0)` on Linux. Without it a
released ONNX model mostly stayed in the process (LFM2.5-VL ONNX kept 4.65 of 8.0 GB, LFM3-VL ONNX 2.51, Grounding
DINO 0.94; torch's bf16 LFM only 0.2), so on CI's 16 GB runner the manager released every idle model and still
refused LFM2.5-VL ONNX. Measured one model at a time in a Linux container (`scripts/release_probe.py`); with
the call, each release returns to within ~0.75 GB of the process's start. macOS is not trimmed (not measured).

**A watcher releases idle models between calls too.** `app_lifespan` starts `MemoryManager.start_watcher` (every 5 s,
in every memory mode): free commit under 4 GB releases any idle model, free RAM under 4 GB those idle 30 s+, free RAM
under 25% of the total those idle 2 min+ (`MEMORY_WATCH_*` in `constants.py`). So a model can be gone well before its
idle timer when other processes squeeze the machine; that is the point, and the next call reloads it.

**It also watches paging, because free RAM alone misses Windows' answer to a squeeze.** M3's S3 (2026-10-25) pushed
free RAM to 3.05 GB; within 5 s Windows paged other programs out and held ~4.6 GB free, above the 4 GB critical level,
while 10 GB of idle models stayed loaded. `memory.PagingMonitor` reads `\Memory\Pages Output/sec` through pdh.dll
(ctypes, English counter name; 0 at idle here) or Linux's `/proc/pressure/memory`; high on two checks in a row with
RAM under the tight level is a burst, remembered 60 s (`MEMORY_WATCH_PAGING_MEMORY_S`): while it is, one model is
released per check as it passes 30 s idle ("paging: N pages out/s Xs ago"). The S3 re-run showed why: the burst
lasted ~10 s, right after the models were used, so requiring both at once never fired. Not Pages Input/sec:
it counts memory-mapped file reads, which every model load here is.

**`server_status` reports all of it** (`tools/status.py`, `MemoryManager.status()`): models loaded and what they hold,
live free memory, heavy calls running, and the last 20 loads, releases with their reason, and refusals. It loads no
model. Any new release or refusal path should `record()` an event, or the tool will not explain it.

**`--transport streamable-http` shares one server between clients** (`docs/shared_server.md`; opt-in, stdio stays the
default for everyone who downloads this). The SDK's streamable-HTTP manager enters `app_lifespan` **once** for all
sessions (`mcp/server/streamable_http_manager.py`), so every client shares one `AppContext`, one copy of each model
and one `MemoryManager`; `tests/test_http_transport.py` pins that (a second session sees the model the first loaded),
plus the SDK's loopback DNS-rebinding protection and the non-loopback warning. There is no authentication, so it
listens on 127.0.0.1 unless told otherwise. `scripts/run_shared_server.ps1` restarts it on Windows, where Task
Scheduler does not.

## Package import must stay torch-free, or MCP clients time out on connect

**This invariant has now been broken twice and restored twice. Check it before assuming it holds** — there is a
regression test (`'torch' not in sys.modules` after `import fusion_vision_mcp`) precisely because a prose note
here was not enough to hold it. The second break was found in the v0.8.2 review, with two causes beyond the
obvious one: `detection_policy.py` (on the eager path) imported `DEFAULT_BOX_THRESHOLD` from `grounding_dino`
rather than `constants`, and `EasyOCREngine.__init__` took a `torch.device`, forcing `__init__.py` to import
torch just to construct one. It now takes a device *string*, like every other wrapper.

`__init__.py` used to import `Aesthetic`/`Florence2`/`GroundingDino`/`Moondream`/`Sam2` at module
level, purely to get their names for use inside lazy `IdleProxy(IdleReleased(lambda: ...))` wrappers in
`app_lifespan`. Every one of those five wrapper modules does `import torch` (and `transformers`) at its own top
level, so the package import paid that cost regardless of whether any model was ever actually used — 4.5s warm,
and a measured 14.1s cold under memory pressure (5.2GB free of 31.5GB, 62 other `python.exe` processes). Real
successful connects in this project's own history ranged from 4.2s to 21.2s; several genuinely timed out against
Claude Code's 30s `CONNECT_TIMEOUT`, logged as zero `Server stderr:` output in 30 seconds — not a hang, just an
import that hadn't finished.

Fixed by moving every constant/enum `__init__.py` needs as a function-signature default (`DEFAULT_*`,
`MASK_DECODE_RESOLUTION`, `CaptionLevel`) into a new `constants.py` with no torch dependency, and deferring the
six heavy imports entirely. Each wrapper module still imports its own constant(s) back from `constants.py` and
re-exports them, so `from fusion_vision_mcp.grounding_dino import DEFAULT_BOX_THRESHOLD` (used by
`tests/test_grounding_dino.py`) keeps working unchanged. **Anything on the eager import path must take that
constant from `constants` instead** — importing it from `grounding_dino` drags torch in, which is exactly how
the invariant broke the second time.

**The first attempt at deferring the six class imports was wrong, and it is worth recording why.** Hoisting them
from module level to the *top of `app_lifespan`* measurably made no difference — `initialize` still took 15s.
`app_lifespan` runs as part of server startup, before the MCP handshake is answered, so anything unconditional
there is exactly as blocking as a module-level import; only the log line's timing moved. The fix that actually
worked: move each import *inside its own lazy factory function* (`_florence2`, `_moondream`, etc.), so it only
runs when `IdleReleased.get()` calls the factory on first real tool use (see `idle.py`) — matching the laziness
the `IdleProxy` wrapper already claimed to provide. Verified end-to-end against a real subprocess driving the
actual MCP wire protocol (not a direct Python import): `initialize` now returns in ~1.05s warm (down from 4.5s;
14.1s cold), with no `torch`/`transformers` appearing anywhere in `python -X importtime -c "import
fusion_vision_mcp"`'s trace. A subsequent real tool call (`caption`) still logs `Loading Florence-2` and pays the
full model-load cost, just deferred to when it's actually needed rather than at connect time — nothing about
model behavior changed, only when the cost lands.

Since return-type annotations on those per-model factory functions (e.g. `def _florence2() -> Florence2:`) are
evaluated at `def` time (this file has no `from __future__ import annotations`), and the six class names only
exist under a `TYPE_CHECKING` guard now, the annotations have to be quoted forward references (`-> "Florence2"`)
— ruff's `TC004` catches the unquoted form as "used at runtime" and it would otherwise be a `NameError` the
first time `app_lifespan` runs.

Historical note, since it explains a mode that no longer exists: there used to be a `Florence2SP` subprocess
path (`--cache-model` / `subprocess=True`) in which every model call ran in a spawned child process that
reimported `fusion_vision_mcp` from scratch and reloaded the full model *per call*. It was selected only when
`idle_timeout == 0`, i.e. `--memory-mode persistent` — so the mode documented as fastest was the one reloading
Florence-2 on every request. `Florence2SP`, `subprocess.py`, the `dill` dependency and the `--cache-model` flag
were all removed in v0.8.2; `IdleReleased` with a timeout of 0 already gives a persistent in-process model.
Use `--memory-mode persistent` where `--cache-model` used to appear.

## A note on where this lives

This checkout used to live under OneDrive. `uv tool install` failed there with a hardlink error, and `uv run`/`uv sync` separately failed removing a `.dist-info/licenses` directory that OneDrive had turned into a cloud placeholder — neither error message mentions OneDrive. Moving the checkout to `C:\AI\MCP\FusionVisionMCP` (a plain local path, renamed from `C:\AI\MCP\mcp-florence2` on 2026-08-20) resolved both. Keep it out of any synced folder.

## Files moved to D: or deleted to free C: (2026-12-04 and 2026-12-05)

`D:\AI-Data` is a USB drive that may not be plugged in. It holds models and archived data, never anything this
checkout needs in order to run or be tested. Its layout is described in `D:\AI-Data\Migration-Notes.md`, and the
cleanup that is still in progress is in `D:\AI-Data\Storage-Plan-2-20261205.md`.

- **`.venv-cuda` was deleted.** It was the CUDA build that VisionBench uses for GPU phases. Its exact package list
  is in `D:\AI-Data\Archive\venv-freezes\MCP__FusionVisionMCP__.venv-cuda.txt`. To rebuild it:
  `UV_PROJECT_ENVIRONMENT=.venv-cuda uv sync --frozen --extra cu130 --extra ocr-specialist --extra iqa`. VS Code's
  Python extension had auto-selected it as this workspace's interpreter, so if a terminal still has
  `.venv-cuda\Scripts` on its PATH, select `.venv` again.
- **The `FusionVisionMCP-v0.8.1-dev` worktree is archived.** That September worktree's link to git was already
  broken. Everything in it except its venv and caches is in `D:\AI-Data\Archive\FusionVisionMCP\v0.8.1-dev`.
- **VisionBench data.** Moved benchmark folders are at
  `D:\AI-Data\VisionBench\<checkout>\<same relative path>` and listed in
  `D:\AI-Data\VisionBench\ARCHIVE_INDEX.csv`. Each emptied folder holds a `MOVED_TO.txt`. To use one, copy it
  back to the same path on C: (`robocopy <D: path> <C: path> /E`), because scripts look for their data under the
  checkout. Speed is not the reason: on D:, warm reads match C: and cold reads are about 1.3x slower. The full note
  is in VisionBench's README under "Archived data on D:".
- **Hugging Face models that this code does not load** are in `D:\AI-Data\Models\hf-archive\hub\`. The models
  the server uses stay in `%USERPROFILE%\.cache\huggingface` on C:.
- **Deleting a uv venv frees almost nothing by itself.** uv hardlinks package files from
  `%LOCALAPPDATA%\uv\cache`, so the space comes back only after `uv cache clean`. Run that with every Claude
  session closed, because the DuckDB `uvx` servers lock the cache.
