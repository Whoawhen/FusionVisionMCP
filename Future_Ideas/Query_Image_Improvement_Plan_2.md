# `query_image` Improvement Plan 2

> **Status:** Stage 0, Plan B0, and `ROUND34` complete (2026-11-26). Path B (`hybrid_cp_text_guarded`) passed `mixed_round31` (`+2.8 pts` `v2_auto`), then **FAILED** its frozen single-shot B-gate confirm on `mixed_round34` (`n = 916`, `v2_auto` `+1.6 pts`, 95% CI `[-0.3, +3.6]`; blind second frontier grader `-0.3 pts`, 95% CI `[-2.3, +1.6]`). Recorded as a **failed confirm with no re-tuning**; **`query_image` stays on `LFM2.5-VL-3B-ONNX`**.
> **Target tool:** `query_image` ([`src/fusion_vision_mcp/tools/vqa.py`](../src/fusion_vision_mcp/tools/vqa.py)), [`src/fusion_vision_mcp/analysis.py`](../src/fusion_vision_mcp/analysis.py), [`src/fusion_vision_mcp/question.py`](../src/fusion_vision_mcp/question.py), [`src/fusion_vision_mcp/lfm_onnx.py`](../src/fusion_vision_mcp/lfm_onnx.py)
> **Companion plans (share Stage 0):** [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md) (Plan A), [Counting_Improvement_Plan_2.md](Counting_Improvement_Plan_2.md) (Plan C)
> **Prior record & scoreboard:** [frontier_capability_gaps.md](frontier_capability_gaps.md), [archive/Query_Image_Improvement_Plan.md](archive/Query_Image_Improvement_Plan.md)

---

## Context

On the scoreboard ([frontier_capability_gaps.md](frontier_capability_gaps.md)), `query_image` is behind a frontier model:

| Tool | Now | Frontier | Gap | Where the gap is |
| --- | --- | --- | --- | --- |
| `query_image` | 84.6% (grader v2, 240 round 29 questions) | 91.3% measured (Sonnet 5.5) | -6.7 (grader v2) | Strict v1 breakdown: count -20, object -16, text -11, absent things -15; `"is there X?"` says yes to 41.9% of C4's 229 absent objects |

*(Keep strict v1 and grader v2 figures labeled separately when comparing against the 240-question frontier baseline.)*

All three earlier plans (`caption`, `query_image`, `count_objects`) closed with the same finding: **the answering model is the limit**, not prompts or routing. This plan leads with `LFM3-VL-2B` ONNX (including selective thinking by question kind), replaces the yes/no presence check with grounding, and tests multi-sample voting on the weakest kinds.

---

## Research summary & Stage 0 (shared with Plans A and C)

See [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md) for the full `LFM3-VL-2B` / `LFM3-VL-2B-ONNX` summary and Stage 0 runner design (2-graph ONNX interface, `Qwen2VLImageProcessor` on `transformers 5.19.0`, `max_image_tokens` sweep `256 / 512 / 1024`, `top_k=50` decoding, `enable_thinking` toggle, forced `</think>\n` continuation for capped thinking, and `MODEL_MEMORY_GB` + `MODEL_RESIDENT_GB` measurements). (`Gemma 4 E4B` `UD-IQ2_M` was tested at Stage 0 and retired 2026-11-24 after failing caption/counting quality and JSON parsing; see [archive/gemma_4_e4b_iq2_xxs_iq2_xs_cpu_vision_guide.md](archive/gemma_4_e4b_iq2_xxs_iq2_xs_cpu_vision_guide.md).)

**Stage 0 stop rule for Plan B (fixed before running):** if no `LFM3-VL-2B` ONNX arm answers a question in a median of **≤ 8 s** on CPU (matching B-gate's latency bar; shipped `LFM2.5-VL-3B` ONNX is ~4.9–6.4 s), the LFM3 model arms in Plan B stop and only non-model steps (if any remain) continue.

---

## Plan B: `query_image`

| Step | What | Why it is new | Rule (fixed before the run) |
| --- | --- | --- | --- |
| B0 | LFM3 on the 3,789 cached questions (p11, r23, r29, r30; r31/r32 as extra context) with shipped prompts frozen, scored under **grader v2** (v1 also reported): no thinking, thinking only on `count`, `text`, `position` (`question.question_kind`), thinking on all (run `no_think` first, then selective subset, then all only if warranted) | New model; thinking by question kind has never been available | Screen only. An arm goes forward if it is ahead overall and no kind is > 2 pts worse |
| B1 | Presence by grounding: for `"is there X?"` and `presence_check`, ask LFM3 to box `X`; no box means absent, with a defined 3-signal or explicit decision rule with SAM 3 | Today's check is a yes/no question, which is where the 41.9% false yes comes from | 20-pair abstention sanity check first; then on C4's 229 absent / 230 present objects (seen), then fresh: false yes ≤ 20% with ≥ 85% of present objects found (C4's rule) |
| B2 | Three samples and a majority vote on the kinds with the lowest `kind_reliability` (`text`, `count`, via `question.question_kind`) | Affordable only with a 2B model; `check_consistency` flags but does not fix | Screen: gain on target kinds with 95% CI > 0; median latency within B-gate's ≤ 8 s limit |
| B3 | Count questions answered by Plan C's counter once it passes C1 (skip if Plan C's winner is direct-count-with-thinking) | Earlier hint (-0.4) used Grounding DINO's count | Audit `question.names_for("count", q)` qualifier loss first; re-run count arm of `vqa_gap_screen.py` |
| B-gate | One fresh round (~900 questions) for the winning combination, plus a second frontier model on the same questions (or stratified 240 slice, fixed up front) | The -6.7 rests on one frontier model and 240 questions | Overall CI > 0 (grader v2), no kind worse than -2, false-premise not worse, median ≤ 8 s |

### Implementation & pre-registration details

- **B0 classifier & chart questions:** Plan B0 routes via [`question.question_kind`](../src/fusion_vision_mcp/question.py#L355-L380) (`yes_no`, `colour`, `count`, `position`, `text`, `object`, `other`), **not** [`question.classify`](../src/fusion_vision_mcp/question.py#L136-L151) (which only handles `check_consistency` cross-checks: `count`, `spatial`, `ocr`, `size`). Note that neither function has a `chart` class — `chart` is an image kind, not a question-wording class. Either add a pre-registered chart-wording regex (e.g. axis/legend/bar/line/plot/series terms) or keep B0 routing purely question-wording-based without pulling CLIP into `query_image`.
- **B0 compute budget & prompt clarity:** Running all 3,789 questions × 3 arms is 11,367 CPU VQA calls (~25–30+ hours). Run `no_think` first, then run thinking only on the selective-kind subset (~50–60% of questions), and run full `think_all` only if the gap justifies it. Clarify up front that the screen holds the shipped prompts/suffixes frozen (including `VQA_ABSENT_SUFFIX` where already triggered), while the winning arm re-runs `presence_check` live with LFM3 before B-gate.
- **B1 grounding presence details:**
  - First test on ~20 absent/present pairs whether `LFM3-VL-2B` actually emits an empty box list (`[]` / none) when an object is absent rather than forcing a box.
  - C4 supplies clean `{name}` strings, whereas `query_image`'s general `presence_check` receives arbitrary `What/Which/Who/Where` questions ([`constants.VQA_PRESENCE_CHECK`](../src/fusion_vision_mcp/constants.py#L343)). Pre-register the target-noun extraction step (for both LFM3 grounding and SAM 3).
  - Specify the exact decision rule when LFM3 grounding and SAM 3 disagree (with only 2 voters, "SAM 3 votes when the two disagree" has no third voter — either combine LFM3 yes/no + LFM3 box + SAM 3 box as a 3-way vote, or fix an explicit AND/OR rule).
  - Specify behavior when gated `facebook/sam3` cannot load (~7.1 GB model) and check B1's latency impact against B-gate's ≤ 8 s median.
- **B2 multi-sample voting details:**
  - Route using `question.question_kind` (not `QUERY_KIND_REPORTED`, which folds `count` into `"other"` in [`constants.py`](../src/fusion_vision_mcp/constants.py#L493-L507)).
  - Default `temperature=0.1` will produce near-identical samples; test a higher temperature for sample diversity.
  - Reuse the `vision_encoder` output once across all 3 decode passes so vision encoding is not paid 3×.
  - Pre-register answer-equivalence clustering for free-form `text` sentences (e.g., via [`analysis._answers_agree`](../src/fusion_vision_mcp/analysis.py#L269-L295)) and a 1–1–1 tie-breaker (e.g., sample 1 / lowest-perplexity / greedy).
  - Watch compounding latency: `text` is ~50% of VQA questions (457/916 on round 32), so combining thinking + 3× decoding on `text` and `count` must still clear B-gate's ≤ 8 s median.
- **B3 qualifier audit:** [`question.names_for("count", q)`](../src/fusion_vision_mcp/question.py#L257-L307) trims trailing prepositional/verb clauses (`"how many people are wearing hats"` → `"people"`), which changes the counted target; audit qualifier loss before routing count questions to Plan C.
- **B-gate metadata refresh & LFM2.5 retirement:** Before shipping a new `query_image` model, recompute `QUERY_KIND_RELIABILITY`, `QUERY_NONE_ANSWER_PCT` ([`constants.py`](../src/fusion_vision_mcp/constants.py#L502-L515)), and `check_consistency` figures on the fresh round, update `VQA_MODELS` / `--vqa-model` ([`constants.py`](../src/fusion_vision_mcp/constants.py#L352), [`cli.py`](../src/fusion_vision_mcp/cli.py#L80-L89)), and complete the `ocr(lfm_read)` + `vqa_count_estimate` non-inferiority gate ([Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md#cross-tool-lfm25-vl-3b-onnx-retirement-gate)) before retiring `LFM2.5-VL-3B-ONNX`.

---

## Progress & Confirmed Results (2026-11-25)

All VQA screens and confirm runs below ran in VisionBench (`plan_b0_vqa_screen.py`, `plan_b0_hybrid_vqa.py`) on `LFM3-VL-2B-ONNX` (`q8|tok=512`, `threads=18`, `share_kv=True`, `seed=0`):

- **Single-model `LFM3-VL-2B-ONNX` (`selective_count_pos`) ruled out for wholesale replacement (`all3789`, `n = 3,789`):** `86.0%` v2 vs `85.6%` shipped (`+0.4`, `4.12s` median, `0` leaked think), failing `b0_screen_ok` due to regressions on `no_object` (`-6.1`), `object` (`-4.0`), and `yes_no` (`-3.2`). A targeted false-premise screen (`fp_screen`, `n = 235` `VQA_ABSENT_SUFFIX`-flagged items) recovered absent handling (`fp_think_cap128` `92.3%` vs shipped `90.2%`; `fp_strong_off` `98.0%` on `no_object`), but single-model `LFM3` still lost `-4.0` to `-5.4` on `object` and `-3.2` on `yes_no`.
- **Winning design — Path B (`hybrid_cp_text_guarded`):** routes `count` + `position` (`cap128`) and non-empty-OCR `text` (`think=off` + `GUARDED_TEXT_SUFFIX`) to `LFM3-VL-2B-ONNX`, keeping `object`, `colour`, `yes_no`, and empty-OCR `text` on `LFM2.5-VL-3B-ONNX` (`~12.1 GB` combined resident RAM: `7.7 + 4.4 GB`):
  - **Seen `r29 + r30` (`n = 1,697`):** `84.9% -> 87.4%` v2 (`+2.5 pts`, 95% CI `[1.4, 3.9]`, `4.53s` routed median, `no_text +7.0`, `text +4.3`, `min_type_delta = -1.1`).
  - **Seen diagnostic `r32` (`n = 916`, post-miss-inspection check):** `79.6% -> 83.1%` `v2_auto` (`+3.5 pts`, 95% CI `[1.5, 5.5]`, `count +14.7`, `no_text +11.7`, `no_object +4.2`, `text +2.5`, `0.0` min type delta).
  - **Unseen `mixed_round31` confirm (`n = 918`, `450` LFM3 calls, `plan_b0_hybrid_vqa.py r31_confirm`):** **PASS (`r31_confirm_ok: true`)** — `79.0% -> 81.9%` strict `v1` (`+2.9`, CI `[1.1, 4.9]`), `82.2% -> 85.0%` `v2_auto` (`+2.8`, CI `[0.9, 4.7]`), `0.0` min type delta (`count +10.6`, `no_text +10.6`, `no_object +2.6`, `text +2.0`), `4.63s` blended median vs `5.09s` shipped, `0` leaked think, `4` candidate flips (`plan_b0_r31_flips.jsonl`).
  - **Fallback floor — Path A (`hybrid_count_pos`, `count` + `position` only):** `r31` `+0.7 pts` (`count +13.2`, `0.0` min type delta, `CI [0.0, 1.3]`).
- **Sequencing decision (Option B, 2026-11-25):** Hold `src/` edits until `count_round33` Gate C6 finishes so `LFM3-VL-2B-ONNX` (`lfm3_onnx.py`) integrates cleanly once across both tools (optional fresh `ROUND34_VQA_PLAN.md` remains ready in VisionBench if ever wanted).

### User Decisions & B-Gate Amendment (2026-11-26)

- **Latency amendment (user decision):** B-gate's original `<= 8 s` median limit is amended for `count` and `position` questions to accept `~11.5 s` median latency on CPU, quoting round 31's `cap128` median of **`11.54 s`** and p90 of **`13.5 s`** (`13.51 s`). The overall blended median across all questions must still stay `<= 8 s` (`4.63 s` on round 31).
- **Fresh confirm (`ROUND34`):** Round 31 does not count as the final B-gate confirmation because it was a second attempt after round 32 failed. `hybrid_cp_text_guarded` gets one single-shot fresh confirmation round on `mixed_round34` (~900 fresh questions matching rounds 31/32's kind mix, with second frontier grader agreement and false-premise non-regression).

### `ROUND34` Single-Shot Confirm Result — FAILED (2026-11-26, VisionBench `d2a30f4`)

- **Outcome:** **`round34_confirm_passes: false`** — recorded as a **failed confirm with no re-tuning**; **`query_image` stays on `LFM2.5-VL-3B-ONNX`** (zero `src/` edits made).
- **Run scope:** `benchmarks/plan_b_round34_confirm.py` (frozen in `e9cf092`/`361dba5`, scored once in `benchmarks/results/plan_b_round34_confirm.json`, VisionBench commit `d2a30f4`) on `mixed_round34` (`n = 916` across `229` fresh images; `482` LFM3 calls, `0` errors, `0` leaked think; user spot-check `40/40 = 100.0%`).
- **Automated `v2_auto` + blind `accept_r34.json`:** `83.3% → 84.9%` (`+1.6 pts`, **95% CI `[-0.3, +3.6]`**; strict `v1`: `82.8% → 84.4%`) — **fails `v2_ci_above_zero`** (`min_guarded_type_delta = 0.0`, premise `+2.2 pts` [`no_text +4.4`, `no_object 0.0`], blended median `4.66 s`, `count`/`position` median `10.52 s` / p90 `12.47 s`).
- **Blind A/B second frontier grader (`plan_b_r34_frontier_grader.json`, all `300` differing LFM3-routed items):** `83.8% → 83.5%` (**`-0.3 pts`, 95% CI `[-2.3, +1.6]`**, `+39 / -42`, net `-3`, `frontier_passes: false`, **`agrees_with_pass_verdict: false`**). Root cause: `163/171` `cap128` calls hit the 128-token thinking cap and `42/482` LFM3 calls hit the 128-token answer cap, causing mid-enumeration cutoffs and `21` substring false positives vs `8` false negatives under `v2_auto` (blind frontier `count -13.1 pts`, `position -3.6 pts`, `no_text +4.5`, `object +6.6`, `text 0.0`).

---

## Order, working rules, and verification

1. **Stage 0**, then stop for the user's go-ahead.
2. **Screens on cached data** (`B0`, `B1` seen, `B2` screen): queued for when the user is away; then stop and report.
3. **One shared fresh round** with Plans A and C, plus user blind spot-check.
4. **B-gate, then ship** one change at a time: baseline parity on cached replies, `ruff` + `mypy`, unit tests (`--ignore=tests/test_server.py`) + targeted `tests/test_server.py`, torch-free import check, `server_status` memory check (`MODEL_MEMORY_GB` + `MODEL_RESIDENT_GB`), docstrings, `manifest.json`, `server.json`, `README.md`, `README_DETAILED.md`, `CLAUDE.md`, `cli.py` / `constants.py`, and `frontier_capability_gaps.md`.

**Not repeated (closed):** OCR text for every question; `count_objects` hint, listing first, and numbered boxes in `query_image`; `region` on `query_image`; yes/no rephrasing of open questions.

---

## Sources

- https://www.liquid.ai/blog/lfm3
- https://huggingface.co/LiquidAI/LFM3-VL-2B and https://huggingface.co/LiquidAI/LFM3-VL-2B-ONNX
- https://github.com/Liquid4All/onnx-export (`src/liquidonnx/lfm3_vl/session.py`)
