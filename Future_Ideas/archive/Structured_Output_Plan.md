# Structured Output Plan

> **Status:** DONE 2026-12-05 (see the step notes below). Approved by the owner 2026-12-05, including the step 3 recommendation (`count_objects` stays single-name). Implementation started 2026-12-05 with step 1.
> **Step 1:** implemented 2026-12-05 (`analysis.add_image_geometry`; unit tests, fast suite 686/686, ruff, mypy, torch-free
> import all pass); shipped in `754dd07`.
> **Step 3:** implemented 2026-12-05 (`detect_objects(object_names=...)`). Live parity 88/88 on SAM 3 and 88/88 on the
> forced fallbacks; the gain is round trips, not compute (SAM 3's cache already serves consecutive single calls on
> one image); shipped in `754dd07`. Step 2 dropped, step 5 measured: see their sections.
> **Step 4: failed the owner's look 2026-12-05; nothing shipped, code reverted.** 6 b of 24 cards with text in 2+
> blocks (limit 3), 8 b of 19 with one text block or none (limit 1); the owner's calls were mostly low-confidence, but
> neither group was close. Text was identical to the code before it on 43/43 pages, so the zoning, not the reading,
> is what failed. Recorded in `Open_Ideas_By_Tool.md`. **The plan is done**: steps 1 and 3 shipped, 2 dropped, 4
> failed, 5 measured.
> **Replaces:** the external spec "FusionVisionMCP Structured Output Enhancements" (Downloads, reviewed 2026-12-05).
> **Goal:** give the calling LLM outputs it can reason over more easily, **without changing any measured output**
> and without turning candidates into verdicts.

## 0. Why not the external spec

Most of it already ships: `detect_objects` returns scored boxes, centres and `trust`; `spatial_relations` returns
mask-measured contact, gap and containment; `ocr(detail=true)` returns `{text, confidence, box}` spans in column
reading order. The rest conflicts with standing rules:

| Spec item | Decision | Reason |
| --- | --- | --- |
| `summary` line ("Detected 3 items: 2 chairs, 1 table") | **Rejected** | Turns `detect_objects` candidates into a tally (163 boxes for 8 apples). The calling model reads the summary and skips the caveats. |
| `on_top_of` / `left_of` / `inside` predicates | **Rejected** | "It measures; the calling model judges." `on_top_of` is a physical claim boxes cannot make; `left_of` is trivial from coordinates once `image_size` is given (step 1). |
| OCR block `type: heading` | **Rejected for now** | Needs a layout classifier, i.e. a new model and a VisionBench gate. Not a schema change. |
| `{"xmin":…}` dict boxes | **Rejected** | More tokens than `[x1, y1, x2, y2]`, against the spec's own goal. |
| Wrap every tool in `{summary, structured_data}` | **Rejected** | Breaks every caller, the VisionBench harnesses and the parity replays (`tests/*_replay.json`). |
| YOLO / OpenCV pipelines | **Not applicable** | Not in this stack. |

What survives is below. Steps run one at a time, each waiting for the owner's go-ahead.

## 1. `image_size` and normalised boxes on box-returning tools

**What.** Add `image_size: [w, h]` to each per-image result of `detect_objects` and `count_objects`, and
`bboxes_norm` (0-1000 integers, index-aligned with `bboxes`) beside the pixel boxes. Today `spatial_relations` and
`measure_framing` carry `image_size`; the detection results do not, so a caller cannot tell whether x=900 is left or
right. Additive keys only; no existing key changes.

**Where.** One helper (e.g. `analysis.add_image_geometry`) called from the tool and from `batch_analyze_images`'
`detect`/`count` paths, so the batch does not drift (CLAUDE.md: batch shares the tools' code).
`count_objects`' `detector_boxes` (C1) get the same treatment.

**Check.** Unit tests: keys present, index-aligned, null-score paths (Florence-2 fallback, LFM3 boxes) still
serialise. Parity: every existing key byte-identical on the `tests/` fixtures before and after. No gate (nothing
measured moves).

**Model:** Sonnet 5.5, new session + handoff.

## 2. Typed output schemas (`outputSchema` that says something)

> **Dropped 2026-12-05 (Claude's recommendation, owner asked for it; overrule here if wanted).** The calling model
> never sees `outputSchema`: Claude Code hands it each MCP tool's description and `parameters` only (checked on
> `server_status`'s loaded definition), and the Anthropic tool format has no output-schema field, so Cline is the
> same. The schema only serves programs reading `structuredContent`, and none here do. Against that, the SDK
> validates every return through Pydantic, so a typed schema risks tool errors on rare paths, silently dropped keys
> and coerced values. Today's `Any` schemas cannot drift from the text copy, so no guard test either.

**What.** The MCP SDK (`mcp` 2.0.0) already derives an `outputSchema` from each tool's return annotation and sends
`structuredContent`. Today the annotations are `dict[str, Any]` / `list[dict[str, Any]]` / `list[Any]`, so clients
get an empty object schema. Replace them with `TypedDict`s describing the shapes that already ship.

**Risk this step must handle.** `func_metadata.convert_result` **validates the return value against the schema and
dumps it through Pydantic** (`.venv/.../mcpserver/utilities/func_metadata.py`). So:
- a schema stricter than reality turns a rare path (fallback detector, `return_annotated`, `verify_text` dict mode,
  PDF pages) into a tool error;
- a key missing from the `TypedDict` may be silently dropped from `structuredContent` while still present in the
  text content.

So: every optional key is `NotRequired`; tools with a union return shape (`detect_objects`
`list | dict`, `caption` `list[str] | list[dict]`, `ocr` `list[str] | list[dict]`) get a union type; and the
check below is mandatory.

**Check.** A test that drives every tool through the MCP wire (`tests/test_server.py` already does) on every
documented mode and asserts `structuredContent == json.loads(text content)` (unwrapped from `{"result": ...}` where
the SDK wraps). Run it on the fallback paths too (SAM 3 forced off, `--caption-model florence2`,
`--vqa-model moondream`). Also confirm the torch-free import invariant: the `TypedDict`s live in a torch-free module
(`protocols.py` or a new `schemas.py`).

**Model:** Opus 5.5 to write the shape inventory (one table: tool x mode x keys, from reading each tool), then
Sonnet 5.5, new session + handoff, to implement against it.

## 3. Several names in one `detect_objects` call

**What.** Optional `object_names: list[str]` (mutually exclusive with `object_name`, capped like
`spatial_relations`' `_MAX_RELATED_OBJECTS`). Returns one result per name per image, keyed by name, each exactly
what a single-name call returns (`trust`, `top_box_reliability`, `detector`, `_routing`). **No merged tally, no
summary.** The SAM 3 image-encode cache (Wave 0B `S2`) already makes this cheap: 4 names on one image took
26.6 s -> 8.9 s.

**Check.** Parity, not a gate: for N names on the `tests/` fixtures plus ~20 VisionBench photos and flat images,
each per-name result is identical to a separate single-name call (boxes, scores, order), on the SAM 3 path and on
the Grounding DINO / Florence-2 fallbacks. Report the latency per path. If the encode cache misses between names on
any path, say so rather than claim the speed-up there.

**Decided (owner, 2026-12-05): `count_objects` stays single-name.** Its per-name pipeline is much heavier (C1, C3,
P2, `crowd_range`), so the saving is smaller and the parity check bigger.

**Model:** Opus 5.5 (parity design and the latency read), implementation in the same session (small).

## 4. Block ids on `ocr(detail=true)` spans

**What.** `analysis._read_page` already reads the page block by block (`layout.reading_blocks`). Add `block: int`
to each `text_regions` span (the index of the zone/column it was read in) so a caller can tell which spans belong
together (a column, a sidebar). Text and order do not change.

**Edge cases to settle in the handoff.** Sharpened-pass spans (appended at the end; take the block whose crop holds
their box centre, else `null`); `lfm` lines (no box: `block: null`); rotated pages (`_unrotate_box`: block index
from the reading that was kept); the EasyOCR route for non-English `--ocr-languages`.

**Check.** Text and order byte-identical on the `tests/test_layout.py` fixtures and a replay of cached pages. Then
**an owner look** before it ships, because a block id invites the caller to trust the zoning: ~30 real pages
(documents, forms, screenshots, multi-column) with zones drawn, in the card-grid review UI (`crops_serve.py`
pattern), one question per card: "do these blocks group the text sensibly?" If a meaningful share is wrong, ship
nothing and record it in `Open_Ideas_By_Tool.md`.

**Model:** Opus 5.5 for the edge-case design and the review page; Sonnet 5.5, new session + handoff, for the code.

## 5. Measure the tool-list cost (measure only)

> **Measured 2026-12-05:** the full `tools/list` reply is 71,768 characters (about 18K tokens), sent in every
> session. Descriptions: `count_objects` 12,293, `caption` 5,315, `query_image` 4,831, `detect_objects` 3,968,
> `measure_framing` 3,396, `ocr` 3,222, `score_aesthetics` 2,921, `spatial_relations` 2,783, the rest under 1,400
> each; the parameter descriptions make up the remainder. Trimming is a separate plan, the owner's call.

**What.** The spec's real token concern is mostly elsewhere: every session pays for `tools/list`, and the
descriptions here are long. Count the tokens of the full `tools/list` reply (and per tool) once. No change in this
plan.

**Why separate.** Trimming descriptions collides with step A of the Tool Assertions plan (every description
opens with what it can and cannot assert, with a figure). If the number is large, a follow-up plan can move detail
from the docstring into the parameter descriptions or the README while keeping each opening. That is the owner's
call, after seeing the figure.

**Model:** Sonnet 5.5 or this session, a few minutes.

## Order and cost

1 -> 2 -> 3 -> 4, with 5 anytime. Steps 1 and 2 are additive and gate-free. Step 3 needs a parity run. Step 4 needs
a parity replay and one owner review page. None needs a VisionBench accuracy gate, because none changes what a
model reads, counts or answers. If any step turns out to move a measured output, it stops and becomes a gated item.

When a step ships: update the tool's description, `manifest.json` if a key is named there, the README, and a dated
line in `docs/history.md`.
