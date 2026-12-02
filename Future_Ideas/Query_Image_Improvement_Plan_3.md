# `query_image` Improvement Plan 3

> **Status (2026-12-01):** Q0 done; Q1, Q3 (v1, v2) and Q4a dropped in Wave 1 ([Wave1_Peer_Review_Package.md](Wave1_Peer_Review_Package.md)); Q2 shipped opt-in as `verify_presence` and closed (section 5). **Q4b failed 2026-12-01 and closed** (section 6), so there is no winner for Q-Gate: **the plan has no open steps.** Q1's agreement-gated variant needs no run: all 90 of `q1_direct`'s changed answers (34 gains, 56 losses) are on questions where LFM3 and LFM2.5 disagree, so gating on agreement changes 0 answers and scores exactly the baseline (VisionBench `benchmarks/results/wave1_q1_flips.jsonl`).
> **Created:** 2026-11-27 (zero `src/` edits until VisionBench gates pass). Supersedes [Query_Image_Improvement_Plan_2.md](Query_Image_Improvement_Plan_2.md) after `ROUND34` failed single-shot confirm (`2026-11-26`).
> **Orchestrated by:** [Frontier_Gaps_Orchestration_Plan.md](Frontier_Gaps_Orchestration_Plan.md)
> **Target files:** [`src/fusion_vision_mcp/tools/vqa.py`](../src/fusion_vision_mcp/tools/vqa.py), [`src/fusion_vision_mcp/analysis.py`](../src/fusion_vision_mcp/analysis.py), [`src/fusion_vision_mcp/question.py`](../src/fusion_vision_mcp/question.py), [`src/fusion_vision_mcp/constants.py`](../src/fusion_vision_mcp/constants.py), [`src/fusion_vision_mcp/lfm_onnx.py`](../src/fusion_vision_mcp/lfm_onnx.py), [`src/fusion_vision_mcp/lfm3_onnx.py`](../src/fusion_vision_mcp/lfm3_onnx.py), [`src/fusion_vision_mcp/sam3.py`](../src/fusion_vision_mcp/sam3.py)
> **Prior record & scoreboard:** [frontier_capability_gaps.md](frontier_capability_gaps.md), [archive/Query_Image_Improvement_Plan.md](archive/Query_Image_Improvement_Plan.md), [Query_Image_Improvement_Plan_2.md](Query_Image_Improvement_Plan_2.md)

---

## 1. Scoreboard Standing & `ROUND34` Diagnosis

| Tool | Now | Frontier | Basis | Gap |
| --- | --- | --- | --- | --- |
| `query_image` | **84.6%** (grader v2, 240 round 29 questions; `79.3%` round 32, `n=916`; `83.3%` round 34, `n=916`) | **Sonnet 5.5: 91.3%** (grader v2 on same 240 round 29 questions) | **M** | **🔻 −6.7** |

**Where the −6.7 pts sit (strict v1 breakdown on the 240 round 29 questions):**
- **`count` (`−20 pts`):** Small VLM prose counting without boxes or with truncated thinking traces.
- **`object` (`−16 pts`):** 256-token image resolution (~512 px) and 3B VLM world/visual detail.
- **False premise (`−15 pts`):** `no_object` (`−14.7`, `29/34`) and `no_text` (`−15.4`); `"is there a X?"` says yes to `41.9%` of C4's `229` absent objects.
- **`text` (`−11 pts`):** Empty-OCR trap on scene photos (`lfm_vqa_prompt`) plus 256-token small-text limits.
- **Already level or ahead:** `yes_no`, `colour`, and `position`.

**Why `ROUND34` (`hybrid_cp_text_guarded`) failed confirm (`2026-11-26`):**
`v2_auto` scored `83.3% → 84.9%` (`+1.6`, 95% CI `[-0.3, +3.6]`, failed CI > 0) while the blind A/B second frontier grader scored `83.8% → 83.5%` (`-0.3`, CI `[-2.3, +1.6]`). Root cause: **`163/171` `cap128` calls hit the 128-token `<think>` cap and `42/482` hit the 128-token answer cap**, causing mid-enumeration cutoffs (`count -13.1 pts`, `position -3.6 pts` on the blind grader) and `21` `v2_auto` substring false positives vs `8` false negatives. Meanwhile, `no_text` gained `+4.5` (`GUARDED_TEXT_SUFFIX`) and `object` gained `+6.6`.

---

## 2. Closed / Do Not Repeat

- **Wholesale `LFM3-VL-2B-ONNX` replacement (`all3789`):** Regressed `object` (`-4.0` to `-5.4`), `no_object` (`-6.1`), and `yes_no` (`-3.2`).
- **`cap128` thinking on `count` or `position`:** Truncates enumeration (`ROUND34` failure).
- **Pre-C1 `count_objects` hint (`-0.4`), listing first (`-8.9`), numbered boxes (`-42.6`), dense region labels (`-5.6`), `deep`'s model on `object` (`-1.2`):** All failed `vqa_gap_screen.py`.
- **`OCR` reading for every question; `LFM2.5` `lfm_read` inside `query_image` (`-1.1`):** Failed screens.
- **Yes/no rephrasing of open questions (`+3.6`, missed `+5` bar) & `region=` on Moondream2 (`CI [-1.0, +3.7]`):** Closed.
- **`Gemma 4 E4B` `UD-IQ2_M`:** Retired `2026-11-24` (`50%` false presence, `7/20` JSON parse errors).

---

## 3. Plan Steps (`Q0`–`Q4b`, `Q-Gate`)

| Step | Wave | Target Gap | What Changes / Runs | Pre-Registered Gate / Stop Rule |
| --- | --- | --- | --- | --- |
| **Q0** *(0 model calls)* | **0** | `count` & `text` | **Two offline audits on cached `all3789` + `r34` (`4,705` questions):** (1) Audit qualifier stripping in [`question._trim_count_noun`](../src/fusion_vision_mcp/question.py#L257-L264) (`"how many people are wearing red hats"` → `"people"`) and design/unit-test `count_target_full(q)` keeping modifiers; (2) measure how often `lfm_vqa_prompt` ([`analysis.py`](../src/fusion_vision_mcp/analysis.py#L1376-L1379)) sends `"An OCR pass found no readable text... answer none"` on real photo text questions where `PP-OCRv6` (`sharpened=False, lfm_read=False`) missed stylized/blurred text. | Pure Python diagnostic. Pins `count_target_full` unit tests on seen wording (without looking at model answers) and quantifies exact headroom for `Q1` and `Q3`. |
| **Q1** *(Zero new weights)* | **1** | **`count` (`−20 pts`)** | **Route `"how many"` questions (`question_kind(q) == "count"`) to C1's `LFM3` box counter:** Call `app.box_counter.box_reply(image, count_target_full(q))` (`512/1536`, `think=off`, `~4.7 s`, already merged in [`lfm3_onnx.py`](../src/fusion_vision_mcp/lfm3_onnx.py)). Compare direct C1 box count vs agreement-gated C1 box count with `LFM2.5` when `count_target_full` parses cleanly; also update `check_consistency`'s `analysis.count_image` to use C1 when `box_counter` is present. | Screen on `~420` seen `count` questions (`p11, r23, r29, r30, r31, r32`), scored by **exact number / blind frontier grading** (never substring `v2_auto`). Pass: `count >= +8.0 pts` (95% CI `> 0`), `0` false-premise regressions, blended median `<= 8.0 s`. |
| **Q2** *(Plan 2 B1)* | **1** | **False premise (`−15 pts`) & `"is there X?"` (`41.9%` false yes)** | **Presence by grounding (`LFM3` boxes + `SAM 3`):** Extract target noun phrase for `presence_checked(q)` and `"is there a X?"` questions. Replace `LFM2.5`'s yes/no `VQA_PRESENCE_CHECK` with grounded presence (`LFM3` `box_reply` `[]` abstention + `SAM 3` `0.125` top box, with an explicit AND/OR or 3-way decision rule and a defined `LFM3`-only fallback when gated `SAM 3` is unavailable). | 1. `20`-pair abstention sanity check first.<br>2. C4's `229` absent / `230` present set: false yes `<= 20%` (down from `41.9%`) with `>= 85%` present recall.<br>3. Seen VQA screen: `no_object` up, ordinary changed questions `>= -1.0 pt`. |
| **Q3** | **1** | **`text` (`−11 pts`) & `no_text` (`−15 pts`)** | **Fix the empty-OCR photo trap:** Keep strict `"An OCR pass found no readable text..."` on **flat** images (`PP-OCRv6` `97.3%`). On **photos** (`choose_count_backend == "grounding_dino"`), when `quoted == ""`, test a neutral visual-inspection fallback prompt (or running the `1.4 s` sharpened OCR pass on `VQA_TEXT_QUESTION` photos), paired with `GUARDED_TEXT_SUFFIX` (`+4.5` on `no_text` in `r34`) and `max_new_tokens=256` (eliminating `r34`'s 128-token answer caps). Also test passing `OT1`'s upgraded `OCR` reading if `OT1` passes Wave 1. | Screen on `~1,700` seen routed `text` + `no_text` items: net CI `> 0`, `no_text >= -1.0 pt`, median `<= 7.0 s`. |
| **Q4a** *(Zero new weights)* | **1** | **`object` (`−16 pts`)** | **`SAM 3` top-box crop zoom:** When an `object` or `colour` question names a localizable anchor (`"what is on the shirt/sign/table"`, `"what is the person holding"`) and `SAM 3`'s top box (`trust == "top"`, right `71–73%`) covers `< 15%` of image area, pass `crop_region` (full 256-token resolution on the target) alongside/to `LFM2.5`. | Screen on seen `object` + `colour` items (`SAM 3`-available subset + graceful no-op when `SAM 3` cannot load): `object` CI `> 0`, no kind `< -1.0 pt`. |
| **Q4b** *(Strictly behind Wave 1)* | **2** | **`object` (`−16 pts`) & overall** | **Conditional Stage 0 non-Chinese VLM screen:** Run **only if** `Q1`–`Q4a` leaves overall gap `> ~4 pts` or `object` unresolved. Screen **`mistralai/Ministral-3-3B-Instruct-2512`** (Mistral AI, France, **Apache-2.0**, `3.4B` LM + `0.4B` native-res Pixtral encoder, Q4/Q8 GGUF or ONNX) and **`allenai/MolmoE-1B-0924`** (AllenAI, US, **Apache-2.0**, OLMoE `1B` active / `7B` total). | Stage 0 CPU check (`20` images, `18` threads, `0` GPU layers): median `<= 8.0 s`, peak `<= 8.5 GB` (`MODEL_MEMORY_GB` + `MODEL_RESIDENT_GB`). If Stage 0 passes, must beat `LFM2.5` (`85.6%` v2) across `all3789` with **no** kind `< -2.0 pts`. |
| **Q-Gate** | **3** | **All kinds** | **Single-shot fresh confirm (`~900` questions) + BOTH `grader v2` and blind A/B second frontier grader:** Freeze the winning combination from `Q1`–`Q4` and score **once** on fresh questions + a stratified `240`-question frontier head-to-head. Refresh `QUERY_KIND_RELIABILITY`, `QUERY_NONE_ANSWER_*`, and `check_consistency` figures. | Overall 95% CI `> 0` on **both** `grader v2` **and** blind second frontier grader (no `v2_auto` vs frontier mismatch), no kind `< -2.0 pts`, false-premise `>= baseline`, blended median `<= 8.0 s`. |

---

## 4. Pre-Registration & Implementation Notes

1. **Grader safeguard after `ROUND34`:** `v2_auto` substring matching produced `21` false positives vs `8` false negatives on longer answers. Every `Q1`–`Q4` screen on `count` or longer answers must use exact-number matching or blind frontier grading, and `Q-Gate` requires **both** `grader v2` and the blind A/B frontier grader to clear `CI > 0`.
2. **Qualifier preservation in `Q1`:** [`question.names_for("count", q)`](../src/fusion_vision_mcp/question.py#L300-L307) calls `_trim_count_noun`, which strips `"are wearing hats"` from `"how many people are wearing hats"`. `Q1` must keep `count_target_full(q)` for VQA count grounding so qualified counts do not count unqualified objects.
3. **`check_consistency` parity:** Updating [`analysis.count_image`](../src/fusion_vision_mcp/analysis.py#L950-L963) to include C1 (or documenting why `count_image` matches `count_objects`) must be verified with [`tests/test_query_policy.py`](../tests/test_query_policy.py) / [`tests/test_lfm3_count.py`](../tests/test_lfm3_count.py).
4. **Cross-tool `LFM2.5` proxy:** Unless `Q4b` replaces `LFM2.5` everywhere and passes the cross-tool retirement gate in [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md#cross-tool-lfm25-vl-3b-onnx-retirement-gate), `query_image` keeps `app.answerer` (`LFM2.5-VL-3B-ONNX`) and calls `app.box_counter` (`LFM3-VL-2B-ONNX`) under `MemoryManager`.

---

## 5. Q2 outcome and waiver (2026-11-30)

**Re-score result** (VisionBench `wave2_q2_rescore.py`, pre-registered at `293ed7e` before any run, results `3792a81`). Each arm turns shipped `query_image`'s "yes" into "no" unless its check finds the object.

| Arm | C4 false yes (bar <= 20%) | C4 recall (bar >= 85%) | Seen delta (bar >= -1.0) | Verdict |
| --- | --- | --- | --- | --- |
| Shipped `query_image` | 41.9% (96/229) | 98.3% | — | — |
| A: `count_objects >= 1` | 16.2% | 91.7% | -6.4 (CI -10.2 to -2.5) | FAIL, not waivable: it loses questions about scenes and materials ("snow", "ocean waves breaking") that `count_objects` cannot box |
| **B: `SAM 3 @ 0.125` OR `count_objects >= 1`** | 21.4% (49/229, 4 over the bar) | 96.1% | -1.3 (2 of 157, CI -3.2 to 0.0) | FAIL by narrow margins on both bars, **waived by the user 2026-11-30** |

**The waiver's conditions (user's decision):**

1. **It qualifies arm B for one fresh round, nothing more.** C4 is not fresh: the arms were chosen after looking at cached C4 data. Arm B does not ship, and none of its figures are quoted, until the round below passes.
2. **Opt-in only**: a `verify_presence` flag on `query_image`, default off, like `check_consistency` and `verify_text`. The default path is unchanged, so the seen-set loss is never a default cost. The median `count_objects` call took 18.4 s on this run, plus SAM 3.

### Q2-F: fresh round for `verify_presence` (pre-registered; approved by the user 2026-11-30)

- **Rule, frozen as Q2 arm B:** applies only to visual `Is/Are there ...` yes/no questions with a target parsed by `wave1_q2_seen_screen._extract_target`. When shipped `query_image` answers "yes", run SAM 3 (`detect_objects`' path, floor 0.125). If it returns no box, run `count_objects` exactly as `wave2_q2_rescore.py` at `293ed7e` calls it: `execute_detection` + `finish_count` at `COUNT_BOX_THRESHOLD`, `adaptive_threshold=True`, `lfm_check`, `agreement` and `box_count` on, so C1 and C3 are included. If neither finds the object, the answer becomes "no". If SAM 3 cannot load, the check uses `count_objects` alone and returns `presence_check: {"sam3": "unavailable"}`. That path was arm A, whose C4 figures (16.2% / 91.7%) are not re-measured here.
- **Fresh set (round 39; worker brief VisionBench `worker_handoff/ROUND39_PLAN.md`):** photos only, as every C4 item took the photo path. about 230 checked-absent and 230 present targets, built the same way as C4: absent objects that plausibly fit their scene, and present objects that are clearly visible. Use images that appear in no earlier round, with about a third of the targets being scenes and materials (snow, water, smoke, grass, crowds), since arm A broke on exactly those. Labels come from the worker and a Sonnet 5.5 blind pass, and the owner checks every disagreement plus a sample of agreements, as for rounds 36–38.
- **Pass, all of:** (1) false yes <= 20%, with the 95% CI of the drop from shipped excluding 0; (2) present recall >= 85%, and >= 80% on the scene/material targets alone; (3) median latency of the added check reported against a budget of 25 s; going over is the owner's call, as with C3.
- **Fail:** any of (1) or (2) missed means Q2 closes. No re-tuning on round 39 and no second waiver.
- **If it passes:** ship `verify_presence` as opt-in. Its description opens with the round 39 false-yes and recall figures. Add a parity replay of cached SAM 3 and `count_objects` decisions (`tests/`), and update the README, `manifest.json` and the CLAUDE.md `query_image` section.

**Q2-F result (2026-12-01): PASSED, shipped opt-in.** Round 39 built and checked 2026-11-30 (VisionBench `presence_round39`: 262 absent, 256 present names; owner matched 39/39 sampled agreements). Gate `q2f_gate.py` (`383e5a7`, results `fa7ea4a`): false yes 17.6% -> 6.9% (drop CI 7.3 to 14.5), recall 100% -> 99.6%, scenes/materials recall 100%, +11.2 s median on a yes, no check errors. Round 39 was easier than C4 (17.6% vs 41.9% false yes before the check), so the paired drop was the deciding bar. Shipped as `query_image(verify_presence=true)` in `08701fc`, parity on all 518 recorded rows. Q2 is closed.

---

## 6. Q4b outcome (2026-12-01): closed

- **MolmoE-1B-0924: FAIL on memory, not run.** It ships only as one 28.89 GB fp32 `pytorch_model.bin` (custom code, no GGUF); 6.9B parameters at bf16 is ~13.8 GB of weights alone, over the 8.5 GB bar.
- **Ministral-3-3B-Instruct-2512, Stage 0** (VisionBench `q4b_ministral_stage0.py`, pre-registered `0127124`, results `f2b0920`): official GGUF @ `eb599d40`, CPU-only llama-server, 18 threads, 20 probe items, 128 answer tokens. Peak 5.4 GB for both quants. Only `Q4_K_M@768` was under 8 s (median 7.24 s); `Q8_0@768` 9.39 s, `Q4_K_M@1024` 12.27 s, `Q8_0@1024` 15.61 s.
- **Ministral accuracy screen: FAIL** (`q4b_ministral_vqa_screen.py`, pre-registered `ec42882`): `Q4_K_M@768` on the seen `all3789` with the frozen shipped NE prompts plus one fixed brevity system prompt, `count` graded by exact number for both models. v2* 61.6% vs shipped LFM2.5 85.5% (−23.9, CI −25.6 to −22.3); v1* −24.4. By type: `object` −12.0, `colour` −12.8, `count` −11.8, `position` −8.5, `text` +0.3, `yes_no` −49.9, `no_object` −54.3, `no_text` −51.1. Median 0.89 s (follow-up questions reuse the image cache), 0 errors.
- **Reading it:** the yes/no and premise losses are partly answer format, a flaw in the pre-registered system prompt ("one short sentence" dropped the leading yes/no: 269 of 419 wrong yes/no answers had no polarity word, and the premise grader does not accept "is not visible"). Those three figures overstate the gap. The content types do not depend on that format and still lose 8.5–12.8 points, `object` (the gap Q4b targeted) by 12.0. Per the pre-registration, no re-run with another prompt, quant or edge on these questions.
