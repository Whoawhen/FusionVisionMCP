# Handoff: ship C1 (LFM3 box fusion) in `count_objects`

**For:** a fresh Opus 5.5 session doing the `src/` integration. **Written:** 2026-11-27, by the Option B reviewer.
**Status (2026-12-07):** run; C1 shipped 2026-11-27 (`630f55f`, `4102ea4`); archived. **Original status:** C1 is approved by the gates and by the user. `query_image` is **not** changing (ROUND34 failed: v2 +1.6,
CI [-0.3, 3.6]; second grader -0.3). Nothing in this handoff touches `query_image` routing.

Read first: [Counting_Improvement_Plan_2.md](Counting_Improvement_Plan_2.md), this repo's `CLAUDE.md` (the
`count_objects` section, the torch-free import rule, the MemoryManager section), and the VisionBench files named below.

## 1. What ships

Arm `gate_shipped0_lfm3_boxes`, on **both** the photo (Grounding DINO) and flat (Florence-2) paths:

1. Run today's `count_objects` exactly as now, `lfm_check` included. Call its final count `shipped`.
2. If `shipped == 0`: return it unchanged. **Do not call LFM3.**
3. Otherwise ask LFM3-VL-2B (ONNX, `q8`) for boxes, and the count becomes the number of boxes left after the
   envelope and nested-box filters.
4. If the reply does not parse: keep `shipped` and its boxes (the harness's fallback, `fuse_count` with `box_count=None`).

The source of truth is VisionBench at commit `d2a30f4` or later:

| What | Where |
|---|---|
| Fusion rule | `benchmarks/plan_c1_gated_fusion.py::fuse_count` |
| Prompts | `benchmarks/plan_c0_controls.py::GROUND_SYSTEM_PROMPT`, `GROUND_USER_TEMPLATE` (`{target}` = the caller's object name) |
| Reply parser | `plan_c0_controls.py::parse_norm_boxes` (`xyxy`, 0-1000 normalised → pixels, then `envelope_indices`, then `nested_indices(scores=None)`) and its `extract_json_array` |
| The call | `plan_c1_confirm_gate.py::_run_lfm3_box_item` and `plan_c0_controls.py::run_lfm3_prompt`: system + user messages, `enable_thinking=False`, `think_cap=0`, `max_image_tokens=512`, `max_answer_tokens=1536`, `seed=VQA_SEED` (0) |
| Runtime | `benchmarks/lfm3_stage0.py::Lfm3OnnxRunner`: repo `LiquidAI/LFM3-VL-2B-ONNX`, `ONNX_REVISION = 66c9ffac70c3d986fe762cb59fb82372c58e97a9`, bundle `q8`, `threads=18`, `share_kv=True`, two ONNX graphs, `CachedDecoder`, decoding settings as in the file |

Port these **verbatim**: the prompts, the parser and the decoding settings. A paraphrase is a different arm.

## 2. What it measured (quote these figures, no others)

| Set | Today | C1 | Difference (95% CI) |
|---|---|---|---|
| Photos, round 33 (n=231, truth-free 512/1536) | 44.6% exact | 55.4% | +10.8 (+6.5, +15.6) |
| Flat, round 35 (n=300) | 62.0% | 78.0% | +16.0 (+11.0, +21.3) |
| Flat, round 35, absent objects (n=100) | 88.0% | 88.0% | 0.0 |

- Results files: `results/plan_c1_confirm_gate_truthfree.json` and `results/plan_c1_flat_confirm.json`.
- User blind checks: round 33 29/38, round 35 27/30. The gains survive both.
- **Controls:** all 8 negatives hold under the fixture names. Under the literal names, `neg_spotted_ball` ("ball")
  counts **19**. **The user waived this on 2026-11-26.** Say so in the docs and in `docs/history.md`; don't hide it.
- Latency: an LFM3 box call takes about 4-5 s (median 5.17 s on photos, 5.38 s on flat), and runs only when `shipped > 0`.

## 3. Decisions to take to the user before coding

**(a) `count_agreement` (C2).** Today it compares LFM2.5's count with `detector_count`. Under C1 the reported count
can come from LFM3, so the shipped `COUNT_AGREEMENT_EXACT` figures no longer describe the count the tool returns.

- **Option 1:** compare an LFM3 direct-think count with the fused count. This is measured on round 33: present
  objects were exact 86.0% when they agree (n=86) vs 37.5% when they disagree (n=56). Cost: a second LFM3 call,
  about 5.5 s with thinking (`DIRECT_PROMPT` in `plan_c1_seen_screen.py`).
- **Option 2:** keep LFM2.5's count (already asked, so no extra latency), but compare it with the fused count. This
  is unmeasured. It needs a VisionBench re-measure on rounds 33 and 35, with the C2 bar committed before the run.
- **Reviewer's lean:** Option 2 if the user accepts the re-measure (about an hour of runs); otherwise Option 1.
  Do not ship C2 against the fused count without one of these two.

**(b) `possibly_more` and `crowd_range`.** Both were calibrated against Grounding DINO's count, so "`upper` >
`count`" means nothing when `count` came from LFM3. Reviewer's default, which needs no new measurement: keep both,
compute them against `detector_count` exactly as now, and say so in the field description and tool text ("relative
to the detector's count"). Do not compare them with the fused `count`.

## 4. Invariants to hold (each one gets a test)

- `count == len(bboxes)`. When the count comes from LFM3, `bboxes` are LFM3's filtered pixel boxes, with scores
  `None`. `detector_count` stays the GD or Florence-2 count. `count_basis` says which one produced the count
  (for example `"lfm3_boxes"`), and a new field names the model.
- `shipped == 0` never calls LFM3 and never changes.
- **LFM3 unavailable** (load raises `OSError`, `ImportError`, `MemoryError` or `ModelMemoryError`): return today's
  result, with a note in `count_basis` or a warning. It is never a tool error.
- **`analysis.count_image`** (the `query_image` cross-check) stays on today's path, because C1 was not measured
  inside `query_image`. Update the CLAUDE.md sentence saying they share steps.
- `lfm_check` and its prompts are unchanged, and still run on LFM2.5.
- **Torch-free import:** construct the runner inside a lazy factory in `app_lifespan`, with every import (onnxruntime,
  transformers, the runner module) inside that factory. Check with
  `python -c "import sys, fusion_vision_mcp; assert 'torch' not in sys.modules"`.
- **MemoryManager:** add the cache name to `MODEL_MEMORY_GB` and `MODEL_RESIDENT_GB`. Use the larger measured
  pair: **5.0 peak and 4.4 resident** (Stage 0; the count-budget measurement read 4.4 and 3.8). `server_status`
  should list it. Any new release or refusal path calls `record()`.
- Per-call reliability: refresh `count_reliability` (by *reported* count) for the C1 path. The photo table is in
  `plan_c1_confirm_gate_truthfree.json` → `reliability_by_reported.gate_shipped0_lfm3_boxes`. Compute the flat
  table from the round 35 rows in VisionBench, and commit the script there.

## 5. Parity tests (before any doc change)

1. **Offline replay:** feed the cached raw LFM3 answers through the `src` parser and fusion. Expect 231/231 round 33
   counts identical (`results/plan_c1_confirm_r33_lfm3_truthfree_rows.jsonl`) and every round 35 count identical
   (`results/plan_c1_flat_r35_lfm3_boxes.jsonl`). Put a small fixture of those rows in `tests/`.
2. **Live:** run 3 items through the real `src` runner. The raw answers must match the cache (the harness ran the same
   determinism check before round 33).
3. **Controls:** the 18 C0 fixtures through the shipped tool, under both name sets. Expect exactly the
   `plan_c1_controls_prod.json` results for `gate_shipped0_lfm3_boxes`: fixture names 8/8 negatives held; literal
   names 7/8 with only the spotted ball failing; `dense_grid30` zeroed under the fixture names, as it is today.

## 6. Docs and metadata

- The `count_objects` tool description opening (what it can and cannot assert, with the figures from section 2).
- `manifest.json`, the README's tool reference and "What this server is" tiers, this repo's `CLAUDE.md`
  `count_objects` section, `docs/history.md` (with the waiver).
- Mark the C1 step done in `Counting_Improvement_Plan_2.md`, and ROUND34 failed in `Query_Image_Improvement_Plan_2.md`
  (if the worker hasn't already).
- The LFM3 weights' licence goes into the README next to LFM2.5's: downloaded on first use, not redistributed.
- The user's global `~/.claude/CLAUDE.md` describes `count_objects` too. **Ask the user before editing it.**

## 7. Working rules

- Work on a branch, and stage by path (other chats edit these repos).
- The pre-commit hook runs the full test suite with real models, so don't commit while a benchmark is running.
- `pyproject.toml` changes need `uv tool install --editable ".[cpu,ocr-specialist,iqa]" --force`, with the
  servers stopped first.
- The shared HTTP server on 127.0.0.1:8765 runs this checkout. Restart it (kill the listener) after the change lands,
  and check `server_status`.
- Check `origin/main..HEAD` before pushing.
- Hand back to the reviewer before merging, with the parity results, the control results and the diff.
