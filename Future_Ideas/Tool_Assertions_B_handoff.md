# Handoff: Tool_Assertions_Plan step B (reliability travels with the output)

**For:** Claude Sonnet 5.5, new session. **Written:** 2026-11-06 by Opus 5.5. **Read first:**
[Tool_Assertions_Plan.md](Tool_Assertions_Plan.md) section 2 B (including "Round 32 checks" and "Round 32 result"),
and this repo's `CLAUDE.md`. Stop and report when a rule below can't be met. Don't bend the rule to fit.

## The rule for the whole step

Step B adds **metadata only**. No answer, count, box or caption text changes. Each figure an output quotes comes from
a named VisionBench script you write or extend. Put each figure in `constants.py` with a comment naming that script
and its output file, so it can be refreshed when a tool changes. These are measurements of the shipped tools, so
they need no new gate, but each new field gets a test for its exact value on a stub, not just its shape (see
CLAUDE.md, "A flag meant to catch a known failure must be tested against that exact failure").

Repos: FusionVisionMCP (this one, `main`) and VisionBench `C:\AI\Projects\VisionBench` (`main`). Labels and question
files live in the worktree `C:\AI\Projects\VisionBench-labels` (branch `data/vision-labels`). Stage by path, never
`commit -a`, because another chat may be editing these repos. The pre-commit hook runs the full suite, which loads
real models (10+ minutes), so run the commit in the background. Push only when the user asks.

## Decisions already made (don't reopen them)

1. **`query_image` always returns a dict per image** (user, 2026-11-06), even without `check_consistency`:
   `{answer, kind, kind_reliability, note?}`. `check_consistency=true` adds its fields to the same dict.
   `structured_analysis=true` keeps its own shape but gains the defect-probe fields (item 6). `batch_analyze_images`
   `query` stays raw (its docstring already says batch results are raw).
2. **`ocr_match` does not ship.** It failed round 32's check 4.
3. **The "none" note ships at round 32's figure.** When `kind` is not yes/no and the answer matches
   `\b(none|no text|there is no|not visible|cannot|no visible)\b` (lower case; the regex in VisionBench
   `vqa_round32.py`, `NONE_RE`), `note` says an answer saying there is none was right 93.0% of the time (186 of
   200 fresh questions). Copy the regex exactly. Don't widen it.
4. **`kind_reliability` is by the classifier's kind, not the labelled type** (fixed by Opus 5.5, 2026-11-06, before
   anything was scored). It is round 32's v2 rate over the questions the classifier gives that kind, because that
   is what a caller sees. False-premise questions are included in those rates (the tool can't tell them apart), but
   left out of the precision check (item 2). A kind with n < 30 on round 32 quotes round 31 + 32 pooled, and the
   field says so (`basis`).

## Work, in order

### 1. The kind classifier (FusionVisionMCP, then VisionBench check)

`question.py` gets `question_kind(question) -> "yes_no" | "colour" | "count" | "position" | "text" | "object" |
"other"`: deterministic, built from `VQA_TEXT_QUESTION`, `question.py`'s count nouns, and colour and position words.
- **Write it and tune it only on the five seen sets:** p11, r23, r29, r30, r31. VisionBench `vqa_rescore_v2.py`
  shows where each set's questions live. Each question carries a labelled `type` (`yes_no`, `color`, `count`,
  `position`, `text`, `object`, `no_text`, `no_object`).
- **Don't open round 32's questions while writing it.**
- Report the confusion table per set, excluding `no_text`/`no_object`.

### 2. Round 32 check 1 (VisionBench `vqa_round32.py`, new `kinds` subcommand)

- Import the src classifier unchanged and score its precision per kind on round 32 (false-premise questions left
  out).
- A kind's figure is quoted only if its precision is at least 90%. Otherwise those questions report
  `kind: "other"` with the pooled "other" figure.
- In the same subcommand, write the rate per classifier kind (item 4 above) with n and `basis` to
  `results/vqa_round32_kinds.json`. Use the user's flip verdicts already in `benchmarks/vqa_round32_verdicts.json`,
  the same way `score()` does.
- Commit, then record the result in the plan under "Round 32 result".

### 3. `query_image` fields

- `kind`, `kind_reliability: {pct, n, basis}` and `note` per decision 3, wired in `tools/vqa.py` / `analysis.py`.
- Update the docstring and its opening lines, plus `manifest.json` and the README tier text if a figure changes.
- **VisionBench:** find every script and test that calls `query_image` through MCP and reads the reply as plain text
  (`rv.call_text`; `absent_c4.py` is one), and parse the dict's `answer` there through one shared helper. Most
  VQA gates call the model directly (`v9._call`) and are unaffected. Check that.
- `absent_c4.py score` must still reproduce 41.9% / 98.3% for `query_image` from its cached rows. Make its parser
  accept both the old text replies and the new dict.

### 4. `count_objects` reliability by reported count (offline, then fields)

- Section 1's figures (1: 97.7%, 2: 64.5%, 3: 43.5%, 4-5: 38.1%) are by *true* count. The caller sees the
  *reported* count.
- Recompute exactness by reported count (0, 1, 2, 3, 4+) from round 26's cached rows (VisionBench
  `count_gate2_round26.py` and its results; find the rows that match the shipped defaults, `lfm_check` on).
- Write the recompute as a script with its output file in `results/`.
- Ship `count_reliability: {reported, exact_pct, n}` on photos.
- Flat images use their own figure if round 28 has one by reported count. If it doesn't, leave the field off and
  report that.
- The presence note: `count` 0 vs 1+ with C4's figures (29.7% false "present" on 229 absent scene-fitting objects,
  94.8% found on 230 present; 69.1% on look-alikes). Phrase it exactly as the docstring opening does.

### 5. `detect_objects` trust

`trust`, index-aligned with `bboxes`: `"top"` for the first box and `"candidate"` for the rest, with
`top_box_reliability` quoting 71-73% from the docstring's source. Find which script produced 71-73% (CLAUDE.md
cites the 2026-10-16 measurement) and name it in the constant's comment. If you can't find it, stop and report.

### 6. `caption` image-type probability, and the defect probe

- **`caption`:** the `Image type` line gains CLIP's probability in a separate field. **Not in the caption text**,
  because a changed caption string changes caption scores. The default caption returns strings today. If the
  probability can't travel without changing that shape, stop and ask the user. Don't pick a shape yourself.
- **Defect probe** (`structured_analysis=true`): each anomaly carries the probe probability and the two operating
  figures (round 10 unseen generators: caught 44.8% of defective images, left 84.1% of clean ones alone; VisionBench
  `ai_defect_e2e.py`). The wording becomes "flagged for a look", and an image with no anomaly says "not flagged
  (misses about half)", not a verdict.

## Done means

- Fast tests and ruff/mypy pass, the torch-free import check passes, and the full suite passes (via the commit hook).
- Every new figure names its script in `constants.py`. `vqa_round32.py kinds` and the count recompute are committed
  in VisionBench.
- The plan's step B section records what shipped, any kind that fell to "other", and anything you stopped on.
- The shared HTTP server is restarted: kill the port-8765 listener and the supervisor brings it back. Confirm with
  `server_status`.
- The global `CLAUDE.md` routing section mentions the new fields (`kind_reliability`, `count_reliability`, `trust`)
  in one line each.
