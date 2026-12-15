# Output and ingestion plan (code-only)

Status (2026-12-08): **done. Steps 1-3 and 6-16 shipped (commit `21176ca`). Steps 4, 5 and 17 were measured and
not shipped: 4 kept 72 dpi, 5 and 17 failed their screens.** Steps 6-16 ran in one night session on the user's
instruction to continue without stopping; the summary to the user lists the judgement calls made.

Steps 1-3 were done 2026-12-07, with no page limit, by the user's choice.
- **Step 4 ran clean on 2026-12-08 and keeps 72 dpi.** VisionBench `pdf_render_scale_screen.py` (rules `3b03c01`),
  `pdf_round42`: 31 PDFs, 58 pages, 174 rows, after ComfyUI was closed. See the step's outcome below.
  - The 2026-12-07 night run had stopped after 19 rows on a refused load (another session's ComfyUI held about
    24 GB); those rows stay set aside as `results/pdf_render_scale_rows.partial_20261207_contended.jsonl`.
  - Re-run when no other heavy process is running.
- **Step 5 failed its screen (5a) on 2026-12-07, so 5b will not run.** The result is at the end of step 5.
- **Steps 6-17 (added 2026-12-07) were reviewed the same day and amended (rule exception, steps 7, 10, 14, 16, 17).
  They run one at a time in this order: 8, 6, 9, 7, 10, 11, 12, 13, 15, 16, 14, 17.**
- **Step 8 done 2026-12-07:** every tool result passes through `jsonsafe.finite_json`, applied in
  `tools.register_all`. That covers every tool, not only the two places this step named. The live `spatial` and
  `framing` server tests could not run that night, because another project held the memory; they run with the
  commit's full suite.
- **Step 6 done 2026-12-07:** `analysis.answer_metadata`. A Moondream2 answer gets `model` / `fallback` / a note in
  place of LFM's figures, and batch `"query"` returns `query_image`'s dicts. The parity test is in the existing
  `tests/test_batch_parity.py`.
- **Step 9 done 2026-12-07:** `florence_ocr` is renamed `ocr` (no VisionBench reader), `text_consensus` is now the
  first differing quote, and `text_matches` is added.
- **Step 7 done 2026-12-07, as amended:** when the crop check lowers a count, it reports `boxes_dropped`, adds a
  `count_agreement` note and withholds `count_reliability`. `count_basis` is unchanged. An explicit `vqa_estimate=true`
  is always answered.
- **Step 10 done 2026-12-07:** `analysis.locate_related` is shared with the `query_image` cross-check, which now uses
  the tool's generic-name guard as well. Added: `not_found`, `truncated_objects`, `score`, `box_norm`, the
  `*_diagonal_share` fields and `assessed_page`.
- **Step 11 done 2026-12-07:** `caption(structured=true)` and `verified_object_boxes`. With `region`, the boxes are
  in page pixels (a choice made during the build: one coordinate system with `crop_box`).
- **Step 12 done 2026-12-07:** each `ocr` span has a `source`, and each page has `image_size` and `rotated_degrees`.
  `dense_region_caption` has `points` and `image_size` (`analysis.dense_regions`).
- **Step 13 done 2026-12-07:** the reference looks for `target_subject` too, and falls back to auto-pick with
  `target_subject_not_found`. Added: `subject_source`, `subject_box_norm` and `framing_diff`.
- **Step 15 done 2026-12-07:** `detect_objects(max_boxes=N)`. The per-box fields are cut together, `total_candidates`
  and `boxes_truncated` are added, and `count` is untouched.
- **Step 17 failed its screen 2026-12-07 and did not ship.** VisionBench `diff_images_screen.py` (rules `dcc210d`,
  result `b993ce6`): no noise floor separates JPEG and resize noise from real edits. The module is kept as
  `image_diff_17.py`.
- **Step 16 done 2026-12-07:** a null `annotated_image_path` when nothing was boxed, and the description is fixed.
  The drawing scales with the image, labels read `#i label (score)`, the first box is cyan and candidates are amber,
  and files older than 24 hours are pruned.
- **Step 14 done 2026-12-07:** `box` / `part` on `Observation` / `Anomaly`, `image_size`, and the metadata check now
  reads generators' own records (A1111/Forge, ComfyUI, InvokeAI, XMP trained-algorithmic-media) and whole-word
  generator names. Negative controls are in `tests/test_forensics.py`. C2PA manifests are not read: that would need a
  new dependency.

Steps 1-5 come from an outside plan, "FusionVisionMCP Code-Only Output and MCP Quality Enhancement Plan" (Downloads,
2026-12-07), reviewed against `main` at `e41aada`. That plan was written against the 2026-12-05 snapshot. Section 18
says which of its items are kept, which are dropped, and why. Steps 6-17 extend the plan with further code-only
output, honesty, schema, and capability enhancements audited against `main`.

**Rules for every step:**
- Run one step at a time, and stop for the user's go-ahead after each.
- No model, prompt or threshold changes. Step 4 is the one exception and has its own measured gate.
- Default outputs stay byte-identical on the replay files (`tests/*_replay.json`). New output fields are opt-in, or
  appear only where a tool quietly used part of the input.
  - **One exception (added 2026-12-07 with steps 6-17):** a default output may change to remove a figure, key or
    value that is wrong for the path it appears on. Steps 6, 7, 8, 9 and 13 use it. Each such change is named in
    `docs/history.md` and checked against the VisionBench scripts that read the changed key.
- The torch-free import test passes after each step.
- Each step adds a dated entry in `docs/history.md`, and updates the tool description, README and `manifest.json`
  wherever a parameter or key is named.

## Step 1: image loading fixes, and `pages=` (Sonnet 5.5)

**What's wrong now** ([images.py](../../src/fusion_vision_mcp/images.py)):

- `res.headers["Content-Type"] == "application/pdf"` has three problems:
  - It raises `KeyError` when a server sends no Content-Type.
  - It misses `application/pdf; charset=...`.
  - It sends a PDF served as `application/octet-stream` to Pillow, which fails.
- Every page of a PDF is rendered and processed. A 100-page PDF sent to `caption` takes about 25 minutes, with no way
  to ask for part of it.
- The whole response body is read, with no size limit.

**The change:**

1. **Detecting a PDF.** Parse the media type with `.get()` and drop its parameters. Also treat the file as a PDF when
   its body starts with `%PDF-`.
2. **A `pages` parameter on every tool that takes `src`.** It takes 1-based page numbers (a list). One shared type
   goes in `params.py`, and `get_images(src, pages=None)` renders only the pages asked for.
   - A page number out of range is an error that states the PDF's page count.
   - `pages` on a non-PDF image accepts only `[1]`.
   - Results come back in the order the pages were asked for.
3. ~~A page limit.~~ **Not added: the user's choice (2026-12-07).**
4. **A download limit.** Stream the response and stop at 100 MB (shipped as the constant `MAX_DOWNLOAD_BYTES`, not a
   CLI flag). The error says so.

**Check (no gate):**
- Unit tests with mocked HTTP: no Content-Type, a charset parameter, an octet-stream PDF, an oversized body, a page
  out of range, and `pages` on a PNG.
- `tests/sample.pdf` and the PNG/JPEG fixtures render to identical pixels before and after.
- `batch_analyze_images` takes `pages` too, and applies it to every source.

**Step 1 result (2026-12-07):** shipped as above. 16 new unit tests; fast suite 707/707; ruff, mypy and the torch-free
import test pass; all 12 tools list `pages`. Gemini is not needed for step 4 (the PDFs' own text layer is the truth),
and the user has agreed to the PDF collection there.

## Step 2: `query_image(include_context=true)` (Opus 5.5)

**What's missing now:** a text or name question gets the `ocr` reading in its prompt, but the result doesn't say what
reading was used. So when an answer quotes text, the caller can't tell whether that text was on the page or made up.

**The change:** an opt-in `include_context` that adds `context_used` to each page's result. It holds only facts about
what was sent to the model:

- `ocr`:
  - `routed`: whether the question was routed to the OCR context;
  - `text`: the exact cleaned and excerpted reading inserted into the prompt, or `""` when it was treated as empty;
  - `words`;
  - `excerpted`: true when the 160-word cut plus key-word windows applied.
- `presence_check`, for What/Which/Who/Where questions that are not text lookups:
  - `asked`;
  - `reply`: the model's yes/no to the presence question, which is what decides whether `VQA_ABSENT_SUFFIX` is added.
- With `check_consistency`, the control question shares the reading, so the reading is reported once.
- On the Moondream2 fallback, the same fields describe what that path sent.

It does not expose prompt templates.

**Check (no gate; the answer path is unchanged):**
- With `include_context=false`, the output is byte-identical on the replay files.
- VisionBench `vqa_v8_src_parity.py` still finds 1,712 of 1,712 prompts identical.
- A new test asserts that the reported `ocr.text` is the exact substring of the prompt `lfm_vqa_prompt` built, on
  cached questions that cover each case: routed, empty reading, excerpted, CJK noise dropped, and not routed.

**Step 2 result (2026-12-07):** shipped as above. The field names are slightly different from the draft:
- `route` is one of `ocr_text`, `presence_check` or `question_only`.
- There is no `routed` flag, because `route` already says whether the question was routed.
- `ocr.text` uses the same function as the prompt.

Checks: prompt parity 1,712 of 1,712; fast suite 716 of 716; the new wire test passes.

## Step 3: say which page was used when a tool uses only part of the input (Sonnet 5.5)

These tools already use part of their input without saying so:

- `measure_framing` assesses page 1 only.
- `score_aesthetics(compare_with=...)` compares each page with the reference's page 1.

**The change:** add `pages_assessed: [1]` and `page_count: N` to `measure_framing`, and `reference_page: 1` with
`reference_page_count: N` to the comparison. Both are added only when the PDF has more than one page, so single images
are unchanged. Once step 1 ships, `pages` can pick a different page for either tool.

**Check:** a unit test on a 2-page PDF, and default outputs unchanged on single images.

**Step 3 result (2026-12-07):** shipped with these field names: `assessed_page` and `assessed_page_count` on
`measure_framing`, and `reference_page` and `reference_page_count` on `compare_with` entries. They come from page tags
that `get_images` sets in `Image.info`. 2 unit tests and 2 wire tests pass.

## Step 4: PDF render scale (Opus 5.5, measured)

PDF pages are rendered with `page.render()` at pdfium's default scale, which is 72 dpi. That makes a Letter page
612×792 px, small for body text. It also shrinks scanned PDFs below the resolution of the scans inside them. Rendering
at about 2× (144 dpi) should read PDFs better, but it changes what every tool sees, so it is measured first.

- **Data.** About 30 born-digital PDFs (forms, papers, reports, slides; public domain or CC BY). Their own text layer
  (pdfium `get_textpage`) is the ground truth, so no labelling is needed. Only `tests/sample.pdf` exists locally. **The user agreed
  to collecting them on 2026-12-07.**
- **Arms.** Scale 1, 2 and 3. The metric is `ocr` word recall against the text layer, per page, paired. Latency and
  peak memory are reported too.
- **Rule, fixed in the script before the run.** Ship the smallest scale whose recall gain over scale 1 is at least +5
  points with a CI above 0, and whose median per-page latency is at most 1.5× scale 1's. Otherwise keep 72 dpi and
  record the result.
- The scale applies to every tool, because it is the same page at higher resolution. Caption and detection models
  resize to their own input sizes, so expect little change there. As a check, caption and detect outputs on 5 pages
  are compared at the chosen scale and reported, without a gate.

**Outcome (2026-12-08): keep scale 1 (72 dpi).** The shipped `ocr` already found 98.6% of the text layer's words at
scale 1; scale 2 gained +0.05 (CI -0.72 to 0.81) and scale 3 +0.17 (CI -0.53 to 0.97), far from the +5.0 rule.
Latency was level (median 33.3 s per page at scale 1, 0.96x at scale 3; peak working set 8.3-8.5 GB). Reported, not
gated: the first reading alone (what `caption`'s text line and `query_image`'s context use) went 93.7 -> 95.7% at
scale 3 (+1.96, CI 0.56 to 3.55), and token precision rose 68.2 -> 72.0%. The second and LFM readings already recover
what 72 dpi loses. No code change; the caption/detect side check applies only to a shipped scale and was not run.
Result: VisionBench `benchmarks/results/pdf_render_scale_screen.json`.

## Step 5: OCR reading order and groups from the OCR boxes (Opus 5.5)

The 12-05 attempt grouped spans with `layout.reading_blocks`, which zones by ink, so its zones followed pictures. It
failed your review (VisionBench `ocr_blocks_review.py`). This attempt groups the OCR spans by their own boxes and
uses no image pixels.

**Method (pure Python/numpy, a post-processing step):**
1. **Spans into lines.** Join spans that overlap vertically by at least half the smaller height and are within one
   line height of each other horizontally.
2. **Lines into paragraphs.** Join consecutive lines whose gap is at most 1.5× the median line height, whose left
   edges or extents line up, and whose heights are similar.
3. **Paragraphs into columns.** Only when 2 or more paragraph stacks sit side by side with an empty gutter between
   them, each 3 or more lines tall.
4. **Output.** Each boxed span gets `line`, `paragraph` and (when found) `column` in `ocr(detail=true)`. LFM's
   unboxed lines get none.
   - The plain `text` order is **unchanged**: reordering it would need a second review.
   - When the layout is ambiguous, there are no group fields at all, rather than a guess.

The thresholds above are written into the code before the screen and are not tuned on the screen pages.

**5a. Screen on existing images, to decide whether a fresh set is worth building.**
- **Images:** the same 43 pages as the 12-05 review (seed 20261205 and its top-up), which you have already seen and
  judged under the old method, plus the `tests/layout_*` fixtures as automatic checks. The column fixtures must give
  the columns their tests expect, and the negative controls one column.
- **Review page:** the `crops_serve.py` card style. Each card shows the page with each paragraph's boxes in one colour,
  numbered in reading order, and asks one question: "Do these groups and this order read the text sensibly?" (g, b,
  or u for can't tell).
- **Rule, fixed before the look:** the same bar as 12-05.
  - At most 3 b among the cards with 2 or more paragraphs or columns.
  - At most 1 b among the rest.
  - OCR text byte-identical on all 43 pages, and the layout fixtures pass.
- **Pass:** go to 5b, after your go-ahead. **Fail:** stop, and record it in Open_Ideas.
- You saw these pages on 12-05, so a pass is a screen result, not evidence.

**5b. Fresh confirm (only if 5a passes, and only after asking about new images).** About 40 fresh pages, none used in
VisionBench before: forms, resumes, multi-column documents, sparse screenshots, signs in photos, charts and flat
graphics. They are judged blind on the same card page, with the same rule. Ship the group fields only if it passes.
Reordering `text` by these groups would be a later, separate decision with its own review.

**Step 5a result (2026-12-07): failed, nothing shipped.** VisionBench `ocr_groups_review.py`: rules committed in
`61839a3` before any card was drawn, with the module pinned by sha1 `d72700473df7`; result in `e699520`.

| Check | Rule | Result |
| --- | --- | --- |
| Cards with 2+ groups | at most 3 b | **16 b**, 18 g, 2 u, of 36 |
| Cards with one group or none | at most 1 b | 1 b, 6 g, of 7 |
| Layout fixtures | 2 / 2 / 3 columns, and none on the paragraphs | all pass (the table read as 4 columns, reported only) |
| OCR text | unchanged | 43 of 43 |

That is worse than the 12-05 ink-based zones on the same pages (6 b of 24 there). Box geometry finds the columns of
clean documents but misgroups photos, screenshots and flat graphics.

The module and its tests were removed from FusionVisionMCP. It lives on as VisionBench `text_groups_5a.py` (same sha1),
so the screen can be re-run. 5b (fresh pages) does not run.

## Step 6 (Phase A, Sonnet 5.5): Fallback honesty in `query_image` and `batch_analyze_images(operation="query")` parity

**What's wrong now** ([analysis.py](../../src/fusion_vision_mcp/analysis.py), [tools/vqa.py](../../src/fusion_vision_mcp/tools/vqa.py)):

- When `--vqa-model moondream` is set or LFM2.5-VL ONNX falls back to Moondream2 on `OSError`, `ImportError`, or `MemoryError`, `query_image` still attaches `answer_reliability(question, a)` -- quoting LFM2.5-VL's round-32 figures (`text: 75.1%`, `"there is none": 93.0%`) on a Moondream2 answer that received no OCR routing and no presence check (where Moondream2 scored 13.3% on `no_text`). Without `include_context=true`, the caller is not even told Moondream2 answered.
- Wave 0A brought `"caption"`, `"detect"`, and `"count"` in `batch_analyze_images` up to parity with their named tools, but missed `"query"`: `_dispatch(..., operation="query")` still returns bare `list[str]` instead of `query_image`'s `{answer, kind, kind_reliability, note?}` dicts.

**The change:**

1. Have `vqa_answers` report which backend answered; when Moondream2 answered, add `model: "Moondream2"` (and `fallback: true` on an error fallback) to the result dict, and omit LFM's round-32 `kind_reliability` and `93.0%` `"none"` note (replacing with a clear note that Moondream2 answered without OCR routing or presence check).
2. Update `_dispatch(..., operation="query")` in `analysis.py` to wrap each page answer with `answer_reliability` (and the same fallback handling) so batch `"query"` matches `query_image`'s default shape.

**Check (no gate):**
- Unit tests in `tests/test_vqa_answers.py` asserting that a simulated `MemoryError` fallback reports `model: "Moondream2"`, `fallback: true`, and does not quote LFM round-32 reliability figures.
- Parity test in `tests/test_batch_parity.py` asserting `operation="query"` matches `query_image`'s default per-page dict shape.

## Step 7 (Phase A, Opus 5.5): `count_objects` post-`crop_check` provenance and `vqa_estimate` row-collapse fix

**What's wrong now** ([analysis.py](../../src/fusion_vision_mcp/analysis.py), [tools/detection.py](../../src/fusion_vision_mcp/tools/detection.py)):

- When C3/P2 `crop_check` drops 1 or 2 boxes, `result["count"]` drops (e.g. `2 -> 1` or `1 -> 0`), while `count_basis` stays `"lfm3_boxes"` and `count_agreement` still says `{"reported_count": 2, "agree": true}`. Worse, `count_report` runs `count_reliability(result)` *after* `crop_check`, attaching untouched-C1 figures (e.g. `COUNT_RELIABILITY_LFM3[detector]["1"]`) to a count altered by `crop_check`.
- In `tools/detection.py`, `estimates` (including `vqa_estimate`) is nested inside `if result.get("separable") == "no":` **and** `if by_radial > 1:`. When `_separability` returns `"no"` via the row/distance path (`elongation > 1.6` sets `by_radial = 0`, `by_distance > 1` with `distance_support >= 0.5`), neither `estimates` nor `estimates.vqa` is emitted. And when a caller explicitly passes `vqa_estimate=true` on a non-rosette or convex collapse (`separable != "no"`), it silently produces nothing.

**The change:**

1. When `crop_check` drops at least one box (`len(keep) < len(boxes)`): record `crop_check["boxes_dropped"] = len(boxes) - len(keep)`, add `"note_after_crop_check"` to `count_agreement` explaining the pre-drop `reported_count`, and replace `count_reliability` with a note that no figure was measured for a crop-checked count. **`count_basis` is not renamed** (review 2026-12-07): it is documented as the count before the crop check, and VisionBench `plan_c1_src_parity.py`, `step3_c3_gate.py` and `wave1_p2_gate.py` read it.
2. When the caller explicitly passes `vqa_estimate=true`, always emit `estimates.vqa`, and update the parameter's description to say so. **No `estimates.outline` from `by_distance`** (review 2026-12-07): that would present an unvalidated number as a count estimate; `silhouette` already reports `by_distance`, and the two estimators stay side by side, never reconciled.

**Check (no gate):**
- Replay parity on `tests/c1_lfm3_replay.json`, `tests/c3_crop_check_replay.json`, and `tests/p2_replay.json` (decision logic and counts untouched).
- New unit tests in `tests/test_crop_check.py` and `tests/test_analysis_helpers.py` covering post-drop provenance and row-collapse `estimates` / explicit `vqa_estimate=true`.

## Step 8 (Phase A, Sonnet 5.5): Eliminate non-standard `NaN` floats in JSON outputs

**What's wrong now** ([geometry.py](../../src/fusion_vision_mcp/geometry.py), [analysis.py](../../src/fusion_vision_mcp/analysis.py), [tools/detection.py](../../src/fusion_vision_mcp/tools/detection.py)):

- `geometry.py` (`elongation`, `width_profile`, `straightness`, `relation`, `count_lobes`) returns `float("nan")` for unmeasurable quantities (e.g. `radial_strength` on convex or elongated masks, `width_profile`/`straightness` on masks under 50 px, `relation` on empty masks). Python serializes these as bare `NaN`, which violates RFC 8259 JSON, breaks strict JSON parsers in MCP clients, and gives the calling model `NaN` instead of `null`.

**The change:**

- Keep `float("nan")` inside internal numpy/math helpers (where `np.isfinite` guards depend on it), and sanitize non-finite floats (`nan`, `inf`) to `None` (`null` in JSON) at the tool output dict boundaries (`_add_silhouette` and `spatial_relations`).

**Check (no gate):**
- Unit tests in `tests/test_geometry.py` and `tests/test_server.py` asserting `json.dumps(..., allow_nan=False)` succeeds on convex, elongated, tiny (<50 px), and empty-mask results.

## Step 9 (Phase A, Sonnet 5.5): `caption(verify_text=true)` stale `"florence_ocr"` key and multi-span consensus contradiction

**What's wrong now** ([ocr_fusion.py](../../src/fusion_vision_mcp/ocr_fusion.py)):

- Wave 1 CAP-1 (2026-12-04) moved `verify_text` off Florence-2 onto PP-OCRv6 (`app.ocr_engine`), yet `TextConsensus.as_dict()` still emits `"florence_ocr"`.
- `fuse_caption_ocr` computes `caption_text_warning` across *all* matched candidates (`any(c.caption != c.florence_ocr for c in consensuses)`), but returns only `consensuses[0]` in `text_consensus`. When candidate 1 agrees and candidate 2 disagrees without triggering auto-substitution, the tool returns a contradictory payload: `caption_text_warning: true`, `corrections: []`, and `text_consensus` showing `agreeing_sources: 2`.

**The change:**

1. Check `C:\AI\Projects\VisionBench` for any caller reading `"florence_ocr"`; add `"ocr"` (keeping `"florence_ocr"` only if VisionBench requires it).
2. Add `"text_matches": [c.as_dict() for c in consensuses]` so every matched quote is auditable, and pick the first disagreeing consensus (if any) for `text_consensus` so `caption_text_warning: true` always points to the mismatch that triggered it.

**Check (no gate):**
- Unit tests in `tests/test_ocr_fusion.py` covering a two-quote caption where quote 1 agrees and quote 2 mismatches.

## Step 10 (Phase B, Sonnet 5.5): `spatial_relations` multi-page PDF `page_scope`, `not_found`, Grounding DINO `score`, and scale-free `gap`

**What's wrong now** ([tools/detection.py](../../src/fusion_vision_mcp/tools/detection.py), [geometry.py](../../src/fusion_vision_mcp/geometry.py)):

- Step 3 added `assessed_page` / `assessed_page_count` to tools that quietly use `images[0]` of a multi-page PDF, but missed `spatial_relations`.
- Requested object names that Grounding DINO fails to box, or names past `_MAX_RELATED_OBJECTS` (12), are silently dropped from the result.
- Grounding DINO's confidence score on the winning box is discarded, and `gap` / `embed_depth` are returned only in raw pixels (`18.0 px` means opposite things on a 256 px icon vs a 4000 px photo).

**The change:**

0. First make the tool and `batch_analyze_images` share one locating helper: the object loop and `_MAX_RELATED_OBJECTS`
   exist twice (`tools/detection.py` and `analysis.py`), and the fields below must not drift between them.
1. Unpack `**page_scope(image, "assessed_")` on `spatial_relations` return dicts (emitted only when PDF page count > 1).
2. Add `"not_found": [...]` and `"truncated_objects": [...]` (when `len(objects) > 12`).
3. Add `"score": round(float(detected["scores"][best]), 4)` and `"box_norm"` (0-1000) to each entry in `objects`.
4. Add `"gap_diagonal_share"` and `"embed_depth_diagonal_share"` (normalized by `hypot(width, height)`, matching `rule_of_thirds`) alongside pixel `gap` and `embed_depth`.

**Check (no gate):**
- Unit tests on a 2-page PDF, a partially-missing object list (`["circle", "nonexistent"]`), and scale-invariance on 2x-resized synthetic masks.

## Step 11 (Phase B, Sonnet 5.5): `caption` free SAM 3 boxes in `verify_objects=true`, `Image type` probability, and `region` crop metadata

**What's wrong now** ([analysis.py](../../src/fusion_vision_mcp/analysis.py), [tools/text.py](../../src/fusion_vision_mcp/tools/text.py)):

- In `verify_objects=true`, SAM 3 already detects each named COCO noun and discards the boxes and scores, keeping only `count > 0`.
- In `image_type_lines`, CLIP already computes the full 24-class probability distribution and discards the winning probability (left open in `Tool_Assertions_Plan` because default `caption` returns `list[str]`).
- When `caption` falls back to Florence-2/Moondream2 or widens/clips a `region=[x1, y1, x2, y2]` box (+15% pad, 32 px minimum), dict-mode outputs never report which model ran or what padded box was captioned.

**The change:**

1. Keep default `caption(src)` returning byte-identical `list[str]`.
2. In `verify_objects=true`, add `"verified_object_boxes": {noun: {"top_box": [...], "top_box_norm": [...], "top_score": ..., "candidate_count": ...}}` and `"image_size": [w, h]` at zero extra model cost.
3. Add an opt-in `structured: bool = False` parameter on `caption` (and include these fields in dict-returning modes `verify_text=true` / `verify_objects=true`): `caption_model`, `image_type_detail: {"label": ..., "probability": ...}`, `visible_text_info: {"words_shown": ..., "words_omitted": ...}`, and (when `region` is set) `crop_box: [x1, y1, x2, y2]` + `image_size: [w, h]`.

**Check (no gate):**
- Default `caption(src)` output unchanged; unit tests verifying `verified_object_boxes`, `image_type_detail.probability`, fallback `caption_model`, and `crop_box` coordinates.

## Step 12 (Phase B, Sonnet 5.5): `ocr(detail=true)` span provenance & geometry + `dense_region_caption` `image_size`

**What's wrong now** ([analysis.py](../../src/fusion_vision_mcp/analysis.py), [tools/detection.py](../../src/fusion_vision_mcp/tools/detection.py)):

- In `ocr(detail=true)`, `lfm_read` lines carry `"source": "lfm"`, while spans from the unsharp-mask pass (`_sharpened_extra`, appended out of column reading order) carry no `source` tag. `ocr(detail=true)` also omits `image_size: [w, h]` and does not say when `_read_upright` rotated a sideways page 90° or 270°.
- `dense_region_caption` is the one box-returning tool without `image_size: [w, h]` (or `points` centers).

**The change:**

1. In `ocr(detail=true)`: tag every span in `text_regions` with `"source": "ocr" | "ocr_sharpened" | "lfm"`, add `"image_size": [image.width, image.height]`, and include `"rotated_degrees": 90 | 270` when `_read_upright` chose a rotated read (`ocr(detail=false)` stays `list[str]`, untouched).
2. In `dense_region_caption` (and `batch_analyze_images` `"dense_caption"`): attach `image_size: [w, h]` and `points` centers per image.

**Check (no gate):**
- `tests/test_ocr_orientation.py` and `tests/test_layout.py` confirm plain `text` is byte-identical while `detail=true` carries `source`, `image_size`, and `rotated_degrees`.

## Step 13 (Phase B, Sonnet 5.5): `measure_framing(compare_with=...)` subject symmetry, `subject_source`, and `framing_diff`

**What's wrong now** ([tools/aesthetics.py](../../src/fusion_vision_mcp/tools/aesthetics.py), [analysis.py](../../src/fusion_vision_mcp/analysis.py)):

- In `measure_framing(compare_with=..., target_subject="the dog")`, `target_subject` is passed for `image` (`_framing_one(..., target_subject, ...)`) while `""` is hardcoded for `reference` (`_framing_one(app, ref, "", ...)`). On a like-with-like comparison, this loads Moondream2 unnecessarily on the reference and risks boxing a different subject.
- `_framing_one` silently falls back from Moondream2's named subject to `_pick_primary_subject` when a box covers >= 95% of the frame, setting `subject: None` without saying how the box was chosen (`subject_source`), and omits `target_subject` from soft-failure notes.
- `measure_framing(compare_with=...)` only computes aesthetic `delta` / `preferred`, with no comparison of the framing measurements themselves.

**The change:**

1. Pass `target_subject` to `ref_result` in `compare_with` mode (falling back to auto-pick if unlocated on the reference).
2. Add `"subject_source": "caller" | "moondream_named" | "dense_region_fallback"` and `"subject_box_norm"` to `_framing_one`, and include `"target_subject"` in the soft-failure dict when locating a caller-named subject fails.
3. In `compare_with` mode, add `"framing_diff"` when both sides located a subject: `area_share_delta`, `thirds_offset_delta`, `center_offset_delta`, and `placement_changed` (`horizontal`, `vertical`, `size`).

**Check (no gate):**
- Unit tests verifying `compare_with` passes `target_subject` to both sides without calling Moondream2, `subject_source` reflects whole-frame fallback, and `framing_diff` computes exact deltas.

## Step 14 (Phase C, Opus 5.5): `query_image(structured_analysis=true)` machine-readable boxes, `image_size`, and modern generator metadata

**What's wrong now** ([tools/vqa.py](../../src/fusion_vision_mcp/tools/vqa.py), [inspection.py](../../src/fusion_vision_mcp/inspection.py), [forensics.py](../../src/fusion_vision_mcp/forensics.py)):

- `structured_analysis=true` embeds bounding boxes only inside English prose (`"Flagged for a look: the hand at [412, 608, 530, 740]..."`), with no `image_size` on the result and no machine-readable `box` field on `Anomaly` or `Observation`, forcing callers to regex-parse coordinates before chaining into `caption(region=...)`.
- `forensics.py` only checks EXIF/info `Software` against 5 keywords, missing explicit positive generator metadata that PIL already loads into `image.info`.

**The change:**

1. Add `"image_size": [image.width, image.height]` to each `structured_analysis` entry, and optional structured fields (`box: list[int] | None`, `part: str | None`) on `Anomaly` and `Observation` dicts (`as_dict()` omits them when `None`).
2. Expand `forensics.py` — strictly preserving its explicit-positive-signature-only rule (never flagging missing EXIF) — to check Automatic1111/Forge PNG `parameters` chunks (`Steps:` + `Sampler:`/`CFG scale:`), ComfyUI `prompt`/`workflow` JSON chunks with `class_type` nodes, InvokeAI/NovelAI tags, XMP/C2PA `trainedAlgorithmicMedia` / `compositeWithTrainedAlgorithmicMedia` assertions in `image.info`, and modern generator `Software` strings (`flux`, `firefly`, `imagen`, `ideogram`, `recraft`, `grok`, `gpt-image`).

**Check (no gate):**
- Unit tests in `tests/test_forensics.py` (synthetic PNG `tEXt` chunks for A1111, ComfyUI, XMP `trainedAlgorithmicMedia`, plus real camera/edited PNG/JPEG negative controls returning `[]`) and `tests/test_inspection.py` (structured `box` and `image_size`).
- The expansion changes what `defect_status` flags on images whose metadata names a generator, which is its purpose, but
  it is a change in detection: the negative controls must include real camera JPEGs and edited PNGs with ordinary
  `Software` tags (Photoshop, GIMP, Lightroom, a phone camera app), and the history entry says the flag set changed.

## Step 15 (Phase C, Sonnet 5.5): Crowded-scene payload cap on `detect_objects` (`max_boxes`)

**What's wrong now** ([tools/detection.py](../../src/fusion_vision_mcp/tools/detection.py)):

- On crowded scenes or busy screenshots, SAM 3 can return 50-163 candidate boxes per name (`bboxes`, `bboxes_norm`, `points`, `labels`, `scores`, `trust` repeated per box, up to 12 `object_names`), flooding the calling model's context even though only box 0 (`trust: "top"`) is calibrated for localization.

**The change:**

- Add `max_boxes: Annotated[int | None, Field(...)] = None` to `detect_objects` (validated `>= 1` when set; default `None` byte-identical). When set, slice index-aligned arrays to `:max_boxes` (already sorted highest score first) and add `"total_candidates"` and `"boxes_truncated"` (documenting that `total_candidates` is raw candidates, not an object count).

**Check (no gate):**
- Unit tests verifying default `None` is byte-identical, `max_boxes=3` keeps all 6 arrays index-aligned, works under `object_names=[...]`, and rejects `max_boxes < 1`.

## Step 16 (Phase C, Sonnet 5.5): `return_annotated=true` visual readability, schema consistency, and temp-dir hygiene

**What's wrong now** ([annotator.py](../../src/fusion_vision_mcp/annotator.py), [analysis.py](../../src/fusion_vision_mcp/analysis.py), [tools/detection.py](../../src/fusion_vision_mcp/tools/detection.py)):

- When `return_annotated=true` and `bboxes` is empty, `_attach_annotated_images` omits `"annotated_image_path"` completely instead of setting `None`, and `detect_objects`' docstring still claims `return_annotated` turns the return type into a top-level dict.
- `annotator.py` draws every box in identical 3 px red with PIL's 10 px default bitmap font, no box index (`#0`, `#1`), no confidence score, no color distinction between `"top"` and `"candidate"` boxes, label boxes that clip off the top edge at `y1 == 0`, and never prunes `%TEMP%\.fusion_vision_temp`.

**The change:**

1. Always set `"annotated_image_path": None` when `return_annotated=true` and `bboxes` is empty, and fix `detect_objects`' docstring wording.
2. In `annotator.py`: scale line width and font size (`ImageFont.load_default(size=...)`) to `max(image.size)`; label boxes `#i label (score)`; draw `"top"` (`i == 0` in `detect_objects`) in high-contrast green/cyan and `"candidate"` boxes in amber/red; flip label placement inside the box when `y1 < label_height`; opportunistically prune `.fusion_vision_temp` files older than 24 hours (the `return_annotated` description says a returned path lasts at least 24 hours).

**Check (no gate):**
- Extend `tests/test_annotator.py` for 0-box `annotated_image_path: None`, top-edge clamping (`y1 = 0`), high-res font scaling, and stale-file pruning.

## Step 17 (Phase D, Opus 5.5, measured): `diff_images` tool — Structural & regional visual comparison (no new model)

**What's wrong now** ([Open_Ideas_By_Tool.md](../Open_Ideas_By_Tool.md), [frontier_capability_gaps.md](../frontier_capability_gaps.md) item #3):

- `compare_with` compares aesthetic/framing scores only; callers have no local tool to ask where image B differs from image A or whether an edit changed pixels outside a target region.

**The change:**

- Add a pure PIL + numpy + `scipy.ndimage.label` tool `diff_images(src_a, src_b, pages=None, noise_floor=12, return_annotated=False)` (torch-free, no new model):
  - Reports `size_a`, `size_b`, `identical_pixels`, `resized_to_compare`, `changed_pixel_share`, `mean_abs_diff`.
  - Extracts connected components of changed pixels (morphologically closed to merge adjacent glyph/edge pixels), sorted largest change first and capped at top 20 regions: `{box, box_norm, area_share, max_channel_diff, mean_channel_diff}` ready to pass directly into `caption(region=box)` or compare against `ocr(detail=true)` boxes.
  - With `return_annotated=true`, writes a diff-highlighted image to `.fusion_vision_temp`.

**Measured first (review 2026-12-07).** `noise_floor` and the closing kernel are new thresholds, and a new tool's
description opens with a measured figure. Before shipping, a small VisionBench screen with rules fixed before the run:
real image pairs re-saved as JPEG at several qualities and re-scaled (must report no regions), and pairs with known
edits (the edited box must be found). The defaults come from that screen, not from this plan.

**Check:**
- Pure numpy/PIL unit tests (`tests/test_diff_images.py`): identical images (`changed_pixel_share == 0.0`, `regions == []`), JPEG re-save under `noise_floor`, single localized UI button change (exact box recovered), and mismatched aspect ratios.

## 18. What was dropped from the outside plan, and why

| Its item | Decision | Reason |
| --- | --- | --- |
| Full `image_context` block (`image_id`, `source_kind`, page fields on every result) | Reduced to step 3 (and step 10 for `spatial_relations`) | It describes the call the caller made. Only quietly using part of the input needs saying. |
| Normalized boxes on OCR, dense regions, framing | Dropped (kept on `detect_objects`, `count_objects`, `spatial_relations`, `measure_framing` subject, and `diff_images`) | The one place a caller reuses an OCR/dense box, `caption(region=...)`, takes pixels. More payload on every OCR span, no mistakes saved. |
| Batch `mode="full"` | Dropped (fixed for `"query"` in step 6) | Wave 0A (2026-12-02) already made the batch share the tools' code. The one difference left, the count silhouette, is documented. |
| `response_detail` compact mode | Deferred; narrowed to step 15 (`max_boxes`) | Only `detect_objects` on crowded scenes is large. Capping candidate boxes addresses it directly without a multi-tool compact mode. |
| Per-call diagnostics, error codes | Dropped | They suit automated pipelines. `server_status` covers a single user. Step 1's errors already say what went wrong. |
| Trimming `tools/list` descriptions | Dropped | Claude Code loads these tools on demand, so the 18K tokens are not paid every session. Trimming risks losing caveats. |
| Record-shaped regions | Dropped | The outside plan itself says the benefit is unproven, and it duplicates payload. |
