# Release plan: tool descriptions and outputs

**Status: implemented 2026-12-24, all four decisions in section 5 approved by the user.** Results: `docs/history.md`, last
entry. The text below is the plan as approved; the shipped wording is in `src/`.

Goal: a calling model picks the right tool from what it can actually see, and gets facts it can reason with. The server
measures and says how reliable the measurement is; the caller interprets. No new models, tools or accuracy work.

## 1. What was checked

- The served `tools/list` (15 tools, built with `register_all` on a bare server).
- 22 live calls to the shared server on the `tests/` fixtures. Two were mistakes in the call list (a fixture that does
  not exist); the other 20 returned results or the expected error.
- Claude Code's published limits for MCP servers (<https://code.claude.com/docs/en/mcp>, read 2026-12-24).
- VisionBench's cached C4 rows (`absent_c4_rows.jsonl`) for the `separable` figures. No benchmark was run.

## 2. Findings: descriptions

**D1. The longest descriptions are cut in some clients.** Claude Code cuts a description at 4,096 characters when the
tool loads upfront and at 16,384 through tool search. Before v2.1.295 every description was cut at 2,048.

| Tool | Description (chars) | Over 4,096 | Over 2,048 |
| --- | --- | --- | --- |
| `count_objects` | 12,511 | yes | yes |
| `query_image` | 5,407 | yes | yes |
| `caption` | 5,315 | yes | yes |
| `detect_objects` | 4,671 | yes | yes |
| `measure_framing` | 3,985 | no | yes |
| `ocr` | 3,799 | no | yes |
| `spatial_relations` | 3,579 | no | yes |
| `score_aesthetics` | 2,921 | no | yes |

At 2,048 characters `count_objects` is cut inside its crop-check statistics, before "use this, not `detect_objects`"
and before its return fields. All definitions together are about 93,000 characters (roughly 23,000 tokens at 4
characters each), which a client without tool search pays in full.

**This reopens R6.** The user dropped a trim on 2026-12-22 because it was offered as a speed gain and the reliability
statements matter. Truncation is a different reason: today those statements are what gets cut. This plan keeps the
statement a caller acts on and moves the evidence behind it to `README_DETAILED.md`.

**D2. The server sends no `instructions`.** `initialize` returned `None`. With tool search on, Claude Code loads only
tool names and server instructions at session start, so this is the main text that tells a model to search here.

**D3. No tool annotations.** Every tool has `annotations=None`, so clients assume the spec's defaults (not read-only,
possibly destructive).

**D4. `batch_analyze_images.operation` is a free string.** An invalid value returns `success: false` for every image,
not one argument error. It should be an enum in the schema.

**D5. Statements that are wrong, stale or in conflict**

| Where | Problem |
| --- | --- |
| `count_objects.adaptive_threshold` | Says it raises the floor "while preserving real detections". The archived risk analysis shows it can drop a real, weaker second instance |
| `CLAUDE.md`, `Open_Ideas_By_Tool.md` | Call `adaptive_threshold` opt-in / default off. It defaults to **true**, and the count gates ran with it on |
| `count_objects` | Quotes flat-image accuracy as 78.7%, 68.4% and 34.8%; the last two predate LFM3's boxes |
| `query_image` | Says yes/no is right 92% and, two paragraphs later, 94.4% |
| `query_image.check_consistency` | Its "default false returns" shape omits `answer_confidence`, which is on by default |
| `ocr` | "58.5% of images" on TextVQA is the figure before `lfm_read`; the same text later says 68.5% and 78.6% |
| `detect_objects` | Says `count_objects` "adds" consensus; that has been opt-in since 2026-10-27 |
| `detect_objects.cutouts` | "518 photos"; the manifest, README and history give 492 for the 12% figure |
| `batch_analyze_images` | Says `query` returns `query_image`'s default dicts; it omits `answer_confidence` |
| `spatial_relations` | Does not say that an absent object is often "found" (see O2) |

## 3. Findings: outputs

**O1. `count_objects` states verdicts the evidence does not support.** `separable`, `semantic_ambiguity`,
`count_semantics` and `ambiguity` interpret the outline measurement. On the non-zero counts in
the cached C4 rows:

| Field value | What it claims | Measured |
| --- | --- | --- |
| `separable: "no"` | Several objects collapsed into one | 17 of 23 were truly one object |
| `separable: "yes"` | "The count is a real tally" | Count right 60 of 79; `"unknown"` was right 85 of 101 |
| `count_semantics: "measured_tally"` | Confirmed tally | Also given to 31 of 68 non-zero counts of **absent** objects |

Live example: `tests/sample.jpg`, asked for "flower", correctly counts 1, then reports "Detector collapsed overlapping
instances". The outline has eight petal notches, but the question was about flowers. The outline check cannot know what
was asked, and the caller can. Limits: one image set, small numbers, collected before LFM3's boxes shipped. `"no"` comes
only from counts of 1, and that code has not changed since.

**O2. `spatial_relations` can measure something that is not there, silently.** Asked for "flower" and "zebra" on
`sample.jpg`, it returned a zebra (score 0.68) on the same box as the flower, and reported them fully overlapping.

**O3. `photographic_aesthetic_applicable` is `true` when nothing was checked.** On one image it was `true` by default and
`false` with `style_context=true`. `photographic_aesthetic` only repeats `score`.

**O4. `structured_analysis` overclaims on text.** An EasyOCR span under 0.20 is reported as "Generative text
hallucination detected". The evidence is low OCR confidence.

**O5. Internal references reach the caller.** `basis` fields say "round 33", "phase 11 photos",
"VisionBench depth_round47_gate.py". Nobody outside this project can look those up.
`test_tool_descriptions.py` guards descriptions only.

**O6. Bulk that does not help a decision.** One `count_objects` call on one flower returned 3,661 characters.

- Results are sent as JSON indented by 2, so each coordinate takes a line. The ruled-table fixture was 7,823 characters
  as text and 3,793 as the same call's structured content; `ocr(detail=true)` was 2,956 and 1,688.
- Diagnostics are always included: `_routing` pixel statistics, the `adaptive_threshold` block, raw model replies.
- Fixed notes repeat on every image: `presence_note`, `estimate_depth`'s `reliability` and `note` (about 1,200
  characters together).
- Pixel values carry up to 15 digits.

**What is already right, and stays:** `answer_confidence`, `kind_reliability`, `count_agreement`, `count_reliability`,
`trust`, `possibly_more`, `crowd_range`, `image_size` with `bboxes_norm`, `not_found`, per-image batch errors, and clear
argument errors.

## 4. Steps

Pause after each step. Steps 1 to 3 are needed for release; step 4 is recommended; step 5 checks the result.

### Step 1. Correct false statements (Sonnet)

Fix every row of D5 and the wording in O4. For `query_image`, quote the figure `kind_reliability` returns.
Done when: each number in a description matches `constants.py` or `README_DETAILED.md`.

### Step 2. Rewrite the descriptions (Opus)

1. Add `instructions` and `version` to `MCPServer(...)` (draft in 6.1).
2. Rewrite the eight long descriptions to one template, at most 2,000 characters each:
   what it does and when to use it; which tool to use instead; how far to trust it (one or two figures); what it
   returns; the known failure that would mislead a caller. Draft for the hardest one in 6.2.
3. Cut parameter descriptions to at most 400 characters: what it does, when to set it, its cost. Allow `ocr.tables`
   and `query_image.structured_analysis` 700.
4. Make `operation` a `Literal`; add annotations. Tools that write PNGs to the temp folder are not marked read-only.
5. Before deleting a figure, confirm it is in `README_DETAILED.md` or `docs/history.md`; if not, move it there.
6. Shorten `manifest.json` to one or two sentences per tool.

Tests: description and parameter length limits, instructions present and under 2,000 characters, annotations on every
tool. Expected total: about 93,000 characters down to under 50,000.

### Step 3. Make outputs report evidence, not verdicts (Opus)

1. `count_objects`: remove `separable`, `semantic_ambiguity`, `count_semantics`, `ambiguity` and `estimates.outline`
   (a copy of `silhouette.by_radial`). Keep `silhouette`, described as "notches in this region's outline; for a flower
   these may be petals". **`count` does not change.** (Decision 1)
2. `spatial_relations`: add `same_box: true` to a pair whose two names landed on nearly the same box (IoU 0.9 or more),
   and say in the description that a located name is not proof of presence. It is a fact about the boxes; nothing is
   dropped.
3. `score_aesthetics`, `measure_framing`: remove `photographic_aesthetic`; return `photographic_aesthetic_applicable`
   only when the style was checked.
4. `batch_analyze_images`: add `answer_confidence` to `query`, through the same helper `query_image` uses.
5. Rewrite `basis` strings in plain words ("144 photo counts of objects that were present") and extend the
   internal-reference test to them.

These remove or rename fields, so they belong before the first public release, with a changelog entry. Check VisionBench
scripts that read the removed fields over MCP: `run_visionbench.py` phase 12 reads `separable`.

### Step 4. Shrink the outputs (Sonnet)

1. Send compact JSON. The SDK (mcp 2.0.0) hard-codes the indent, so this goes in `tools/__init__.py`'s wrapper. First
   confirm that structured content and the declared output schemas stay identical; if they cannot, drop this item.
2. Round pixel coordinates to 1 decimal and ratios to 4, at the tool boundary only, so measurements and VisionBench
   parity are untouched.
3. Leave `_routing` statistics, the `adaptive_threshold` block and raw replies out of tool results. Keep `detector` and
   every `skipped` reason, because those change how a caller reads the result. (Decision 2)

### Step 5. Check it (Opus)

1. **Tool choice, old against new descriptions.** About 40 written requests with the right tool and key arguments fixed
   beforehand, given to a fresh model that sees only the tool list. Pass: no fewer right than the old descriptions, and
   none of these wrong: count vs detect, read text vs ask, touching vs boxes, presence, listed options.
   (Decision 3: it uses Claude allowance)
2. **Same measurements.** Replay the fixture calls before and after: every kept field equal, apart from rounding.
3. **Tests.** Run the fast suite in parallel parts. Run the model-loading tests in `test_server.py` in small groups,
   one at a time: the full run has coincided with three system crashes.
4. Restart the shared server, then list and call the tools from a new session.
5. Update `README.md`, `README_DETAILED.md`, `CLAUDE.md`, `CHANGELOG.md` and the routing notes in the user-level
   `CLAUDE.md`.

## 5. Decisions for the user

1. **Remove the four verdict fields from `count_objects`?** Recommended. The alternative is to keep `separable` and quote
   its measured accuracy beside it.
2. **Drop diagnostics from results?** Recommended. The alternative is a `diagnostics=true` argument on two tools.
3. **Run the tool-choice check?** Recommended, because descriptions change caller behaviour and nothing else here tests
   that.
4. **Turn off `measure_framing`'s Moondream2 critique by default?** Recommended. It is prose opinion, runs unasked when
   the score is under 5, and its own description calls it weak. It would stay available through `low_score_threshold`.

## 6. Drafts

### 6.1 Server instructions

<!-- draft:instructions -->
Local computer vision on this machine; images are not sent to a cloud service. Use these tools to read text in images
or PDFs, describe an image, answer a question about it, find, count, outline or cut out objects, measure whether objects
touch or contain each other, rank depth, and score or measure a photo.

Pick by question:
- What does the text say? `ocr`
- What is in the image? `caption`; one part of it: `caption(region=...)`
- A specific question: `query_image`; if you can list the possible answers: `classify_image`
- Where is X? `detect_objects`. How many X? `count_objects`
- Do X and Y touch, or is X inside Y? `spatial_relations`. Which is nearer? `estimate_depth`
- Outline a place you already know: `segment`
- Many images, one operation: `batch_analyze_images`

The tools report measurements and small models' answers with their measured reliability. You make the judgement. No tool
proves that something is present or absent. Boxes are [x1, y1, x2, y2] in pixels and can be passed from one tool to
another. The first call to a tool loads its model and is slow; `server_status` explains a slow or refused call.
<!-- end -->

### 6.2 `count_objects`

<!-- draft:count -->
Count how many of a named object an image shows. Use this, not `detect_objects`, for "how many".

How far to trust it: exact on 54% of fresh photo counts and 79% of flat-image counts (clip art, charts, screenshots).
`count_agreement` is the best guide for one result: when a second model's count agreed, the count was exact about 86% of
the time, when it differed 30% (photos) or 45% (flat). Re-check a count that disagrees.

- Crowds: report `crowd_range` rather than `count` when it is present; it held the true count for about 80% of crowds.
  If you expect only one or a few objects, its presence suggests `count` is too high.
- Presence: 0 is the best local sign that something is absent, not proof. A count of 1 or more is not proof that it is
  there: look-alikes are often counted.
- Known failures: overlapping objects merge into one; a patterned object can be counted part by part (a spotted ball
  asked for as "ball" came back 19).

Returns per image: `count`; `bboxes`, `points` and `labels` (index-aligned pixels) with `bboxes_norm` (0-1000) and
`image_size`; `scores`, null when the counting model gives none; `count_basis`, the step that set the count;
`detector_count`, the first detector's number, which `possibly_more` and `crowd_range` refer to; `count_agreement`; and
`count_reliability`, how often a count of this size was exact. A count of 1 may add `silhouette`, the notches in that
region's outline, which can be parts of one object (petals) or merged objects. A `skipped` note means a checking model
could not load.

Takes about 20 s on CPU once its models are loaded; `lfm_check=false` is faster and less accurate.
<!-- end -->
