# `count_objects` Improvement Plan 2

> **Status:** Stage 0, C0 controls (fixture + literal at `512/1536`, `seed=0`), 6-set C1 screens, fresh photo Gate C6 (`count_round33` truth-free `512/1536`, VisionBench commits `124334c` -> `6fc1f8d` -> `b0736dc`), and fresh flat confirm (`flat_round35`, `62.0% -> 78.0%`, CI `[+11.0, +21.3]`, `flat_c1_passes: true`) all complete (2026-11-26). User selected `gate_shipped0_lfm3_boxes` and waived `neg_spotted_ball` (`19` under `"ball"`). Both photo and flat paths confirmed. **2026-11-27: C1 implemented in `src/` on branch `feat/c1-lfm3-count`** (handoff `C1_LFM3_Count_Handoff.md`): replay parity 231/231 + 300/300, live 3/3 byte-identical; C2 re-measured against the fused count and passed on both paths (`plan_c2_fused_agreement.json`). **Awaiting the user and the reviewer before merge**: through the shipped tool the fixtures route to Florence-2, whose existing flat presence check zeroes 5 of the 8 negatives under the fixture names ("petal") before C1 runs, exactly as today's tool does (`plan_c1_src_parity.json`); under the literal names 7/8 with only `neg_spotted_ball` (waived).
> **Target tool:** `count_objects` ([`src/fusion_vision_mcp/tools/detection.py`](../src/fusion_vision_mcp/tools/detection.py)), [`src/fusion_vision_mcp/analysis.py`](../src/fusion_vision_mcp/analysis.py), [`src/fusion_vision_mcp/geometry.py`](../src/fusion_vision_mcp/geometry.py), [`src/fusion_vision_mcp/domain_router.py`](../src/fusion_vision_mcp/domain_router.py)
> **Companion plans (share Stage 0):** [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md) (Plan A), [Query_Image_Improvement_Plan_2.md](Query_Image_Improvement_Plan_2.md) (Plan B)
> **Prior record & scoreboard:** [frontier_capability_gaps.md](frontier_capability_gaps.md), [archive/Counting_Improvement_Plan.md](archive/Counting_Improvement_Plan.md)

---

## Context

On the scoreboard ([frontier_capability_gaps.md](frontier_capability_gaps.md)), `count_objects` is behind a frontier model:

| Tool | Now | Frontier | Gap | Where the gap is |
| --- | --- | --- | --- | --- |
| `count_objects` | 61.8% exact pre-`lfm_check` on held-out small counts (68.1% post-`lfm_check` on fresh round 26, 1–5 objects) | 80–90% est. | about -12 to -28 | look-alike absent objects (non-zero 69.1%), flat images (34.8% on round 28), crowds (18–39% exact; `crowd_range` 85.9% on gate K crowds) |

All three earlier plans closed with the same finding: **the answering model is the limit**, not thresholds or routing. This plan tests `LFM3-VL-2B` ONNX's visual grounding and GUI gains against the full synthetic control suite first, adds a constrained crop check for look-alike false positives, and parks Falcon Perception until a CPU runtime exists.

---

## Research summary & Stage 0 (shared with Plans A and B)

See [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md) for the full `LFM3-VL-2B` / `LFM3-VL-2B-ONNX` summary and Stage 0 runner design. Relevant highlights for counting:
- `LFM3-VL-2B`'s largest published gains over `LFM2.5-VL-3B` are on **GUI understanding** (66.0 → 81.5 no-think / 83.1 think) and **visual grounding** (68.3 → 72.6 / 77.3).
- Ideas borrowed: CountGD++'s negative prompts (`"count X, not Y"`) for look-alikes; Molmo's finding that locating each object before counting beats counting directly (CountBenchQA 89.4 vs 81.5).
- **Falcon Perception (`tiiuae/Falcon-Perception`, 0.6B):** Licensed **Apache-2.0** (ungated), with an RL post-trained dense revision (`19-08-2026`, arXiv:2608.18881, Dense mask F1 72.3 → 80.5). Weak presence calibration (MCC 0.64 vs SAM 3's 0.82), so crowd-only. **Blocked on Windows CPU:** `modeling_falcon_perception.py` and `attention.py` use unguarded top-level `import triton`, `@triton.jit`, `pycocotools`, and import-time `torch.compile(flex_attention, ...)`, so it cannot import on Windows CPU without rewriting kernels or exporting to ONNX. Parked in C5 below.
- **Retired candidate (`Gemma 4 E4B` `UD-IQ2_M`):** Failed Plan C0 (`3/8` fixture / `5/8` literal negatives, `1/10` / `0/10` positives, `dense_grid30 = 12/30`, `0.17` IoU) and retired 2026-11-24; see [archive/gemma_4_e4b_iq2_xxs_iq2_xs_cpu_vision_guide.md](archive/gemma_4_e4b_iq2_xxs_iq2_xs_cpu_vision_guide.md).
- **Stage 0 stop rule:** shared with [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md) and [Query_Image_Improvement_Plan_2.md](Query_Image_Improvement_Plan_2.md).

---

## Plan C: `count_objects`

| Step | What | Why it is new | Rule (fixed before the run) |
| --- | --- | --- | --- |
| C0 | Controls first: LFM3 asked to box every X on all **18 exact-truth fixtures** in VisionBench `fixtures.py` (10 positives + 8 negative controls, which include `neg_spotted_ball` and `neg_multicolour_logo`) and literal names (`"ball"`, `"rod"`, `"disc"`, `"blob"`) | Every earlier idea died on the controls; nothing else runs until this passes | All 8 negative controls hold under both fixture and literal names; positive fixtures do not regress below path baselines (Florence-2 5/10 flat / GD 7/10 photo) and `dense_grid30` does not truncate; else LFM3 counting arms stop |
| C1 | Locate-then-count on seen rounds (14, 26, 27 photos; 13, 28 flat): LFM3's `[0, 1000]` boxes scaled to pixels through [`geometry.envelope_indices`](../src/fusion_vision_mcp/geometry.py#L769) and [`geometry.nested_indices`](../src/fusion_vision_mcp/geometry.py#L822), vs its direct count with thinking | `LFM2.5` only gave a number; boxes can be filtered and checked | Screen: exact counts ahead of shipped path on photos or flat, all controls unchanged |
| C2 | Use the winner as the second opinion in `lfm_check` and `count_agreement`, and as the tie-break between Grounding DINO and SAM 3 when `crowd_range` shows | Replaces `LFM2.5`'s weaker count in three existing places | Re-run `step_c2_agreement.py`; agreement gap ≥ 15 pts (`n >= 20` per bucket); clarify up front whether `crowd_range` tie-break is metadata-only or alters `count` |
| C3 | Look-alikes: on counts of 1 or 2, inspect **each** box's crop ([`images.crop_region`](../src/fusion_vision_mcp/images.py)) with a constrained LFM3 denial check + CLIP tie-break, dropping only vetoed boxes | Failed `V2` veto asked a whole-image yes/no; checking each crop with constrained naming avoids hyponym false zeros and `count == 2` wipeouts | Gate 4's rule: true counts of 1–2 lose ≤ 2 pts; absent 0-rate CI > 0; needs a **new look-alike set that passes the user's blind check first** (the last one did not) |
| C4 | Flat images: LFM3's boxes for round 28 names (buttons, panes, data points), where Florence-2 gets 34.8% | LFM3's GUI score is its largest published gain (66 → 83) | Screen on round 28 (seen), then a fresh flat round; spotted ball and logo controls hold |
| C5 | **Parked / Blocked on CPU:** Crowds via Falcon Perception on gate K's 92 crowds | First non-Chinese dense counter found; Apache-2.0, ungated | Parked until a Windows CPU runtime or ONNX export exists; if revived: truth inside range or exact within 10% > `crowd_range`'s 85.9%, counts of 4+ only |

If C0 and C1 pass, LFM3 is also the first non-Chinese candidate able to take counting off Grounding DINO. That would be scoped as its own plan, not folded in here.

### Implementation & pre-registration details

- **C0 fixture accounting:** VisionBench `fixtures.py` defines 18 exact-truth fixtures: 10 positives + 8 negative controls (`neg_spotted_ball` and `neg_multicolour_logo` are included in those 8, not extra). Check token budgets on `dense_grid30` (30 boxes) so output truncation does not silently cap counts.
- **C1 box parsing & contract:**
  - `LFM3-VL-2B` outputs normalized `[xmin, ymin, xmax, ymax]` coordinates in `[0, 1000]`. Scale to pixels, clamp to image bounds, and drop degenerate/inverted boxes before calling `geometry.envelope_indices` and `geometry.nested_indices(bboxes, scores=None)` (which already accepts `scores=None` using emission order).
  - Pre-register the exact grounding prompt, JSON parser, and empty (`[]`) handling before running.
  - Direct counting with thinking produces **no boxes** (breaking `count == len(bboxes)`), so it can only serve as a second opinion (`count_agreement` / `estimates`), not a drop-in counter. If box generation is too slow, `point_2d` is a lower-token alternative in LFM3, though points cannot feed `envelope_indices` / `nested_indices`.
- **C2 updates:** Pre-register whether the `crowd_range` tie-break is metadata-only or changes `count` (if it changes `count`, it needs a fresh crowd + generalist gate) and benchmark LFM3 box latency on 4–30 crowds. Before shipping, recompute `COUNT_AGREEMENT_EXACT` and `COUNT_RELIABILITY_BY_REPORTED` ([`constants.py`](../src/fusion_vision_mcp/constants.py#L525-L545)) on fresh counts, update hardcoded `"LFM2.5-VL-3B"` strings in [`analysis.py`](../src/fusion_vision_mcp/analysis.py#L742) and [`analysis.py`](../src/fusion_vision_mcp/analysis.py#L769), and complete the `vqa_count_estimate` + `ocr(lfm_read)` gate ([Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md#cross-tool-lfm25-vl-3b-onnx-retirement-gate)) before retiring `LFM2.5-VL-3B-ONNX`.
- **C3 look-alike logic fixes:**
  1. *Avoid hyponym false zeros:* Asking open `"what is this?"` on a cropped `"dog"` can return `"golden retriever"`, and CLIP over `["dog", "golden retriever", "something else"]` picks `"golden retriever"` — making *both* disagree with `"dog"` and wrongly zeroing a true positive. Instead, ask LFM3 a constrained check (*"Is this a {name}, or a different object? If different, name what it is."*), and run CLIP (`[requested_name, lfm3_name, "something else"]`) **only** when LFM3 explicitly denies `{name}` and names a distinct class.
  2. *Per-box filtering on `count == 2`:* Do not check only the top box and zero the whole count; check **each** of the 1–2 boxes independently and drop only vetoed boxes.
  3. *Crop size & latency guard:* Enforce a minimum crop size/area before checking (tiny boxes lose scene context), and gate C3 execution (e.g., on `count_agreement` disagreement or box score below a ceiling) or explicitly budget CLIP's 2.0 GB load + extra calls on 1–2 counts.
- **C4 router caveat:** [`domain_router.py`](../src/fusion_vision_mcp/domain_router.py) routes images with ≥ 10 colours per 1,000 pixels to the *photo* (Grounding DINO) path ([`CLAUDE.md`](../CLAUDE.md#L239)), so most JPEG screenshots only benefit if C1 wins on the photo path or routing changes separately.

---

## Progress & Gate C6 Readiness (2026-11-25)

All counting evaluations below ran in VisionBench (`plan_c1_seen_screen.py`, `plan_c1_gated_fusion.py`) on `LFM3-VL-2B-ONNX` (`q8|tok=512`, `threads=18`, `seed=0`):

- **C0 controls (`plan_c1_gated_fusion.py controls`):** under literal target names, `gate_direct0_lfm3_boxes` holds `7/8` negative controls and `9/10` positives with `0` zeroed controls (only miss: `neg_spotted_ball` boxed as `19`, `direct = 1`).
- **6-set Plan C1 gated fusion (`r26, r28, r14, r27, r13` + unseen-by-LFM3 `r26b` flat holdout; `n = 1,467`, `plan_c1_gated_fusion.json`):**
  - **Unseen `r26b` flat holdout (`n = 367`):** shipped `54.2%` -> `gate_shipped0_lfm3_boxes` `72.8%` (`+18.5`, CI `[14.2, 23.2]`, `5.21s`), `gate_and0_lfm3_boxes` `73.6%` (`+19.3`, CI `[15.0, 24.0]`, absent non-zero `13.4% -> 10.7%`).
  - **Pooled 6-set (`n = 1,467`):** shipped `59.4%` (MAE `0.952`, absent non-zero `32.0%`) -> `gate_shipped0_lfm3_boxes` **`71.8%`** (`+12.4`, CI `[10.3, 14.5]`, MAE `0.601`, `4.68s`, ahead of shipped on all 6 sets) and `gate_and0_lfm3_boxes` **`75.7%`** (`+16.3`, CI `[14.0, 18.5]`, MAE `0.571`, absent non-zero `19.1%`, `13.40s`, `39` true counts zeroed).
- **Plan C2 `count_agreement` (pooled `n = 1,467`):** `lfm3_direct_think` `+50.4 pts` (`78.8%` vs `28.4%`), `gate_direct0_lfm3_boxes` `+55.6 pts` (`82.1%` vs `26.5%`); on `r26b` alone `+49.7` / `+63.3 pts`.
- **Fresh Gate C6 (`count_round33`):** `250` Open Images V5 test pairs downloaded (`build_round33_count.py`), `40` blind cards drawn (`round33_blind_serve.py`), worker brief written in VisionBench `worker_handoff/ROUND33_PLAN.md`, and `plan_c1_confirm_gate.py` hard-locked until `annotations.json` + `blind_check.json` (`>= 75%` agreement) exist.

### User Decisions & C0 Waiver (2026-11-26)

- **Chosen arm:** `gate_shipped0_lfm3_boxes`. `gate_and0_lfm3_boxes` is **dropped** because under the fixture names (`"petal"`) `lfm3_direct_think` says `0`, zeroing three negative controls (`neg_solid_disc`, `neg_spotted_ball`, `neg_noisy_rod`).
- **`neg_spotted_ball` waiver (user decision):** Under the literal name `"ball"`, `gate_shipped0_lfm3_boxes` counts **`19`** (`truth = 1`). The user accepts this failure, and **only** this one. Every other control must still hold: all `8/8` negative controls under the fixture names and `7/8` under the literal names, with `neg_spotted_ball` (`19`) the sole exception. `dense_grid30 -> 0` under the fixture names matches shipped `P1`, so it is not a regression.
- **Scope (`photo + flat`, gated on fresh flat confirm):** C1 applies to both the **photo path** and the **flat path**.
  - **Photo path** rests on fresh `count_round33` (`n = 231`) with the truth-free `(512, 1536)` token budget (`plan_c1_confirm_gate_truthfree.json`, commit `b0736dc`): **`44.6% → 55.4%`** overall exact (`+10.8 pts`, 95% CI **`[+6.5, +15.6]`**), `small_1_5` **`52.8% → 70.7%`** (`+17.9 pts`), `crowds_6plus` **`38.1% → 47.6%`** (`+9.5 pts`, MAE `3.143 → 1.429`), `5.17 s` median, `0` parse errors, `0` token caps.
  - **Flat path confirmed (`flat_round35`, `n = 300`, 100% `florence2`-routed):** `gate_shipped0_lfm3_boxes` **PASS (`flat_c1_passes: true`)** against shipped Florence-2 + `F3` (`plan_c1_flat_confirm.json`, rule frozen `e9cf092`): **`62.0% → 78.0%`** overall exact (**`+16.0 pts`**, 95% CI **`[+11.0, +21.3]`**), `counted_1plus` **`49.0% → 73.0%`** (**`+24.0 pts`**, CI `[+16.5, +31.5]`), `absent_truth0` **`88.0% → 88.0%`** (`12.0% → 12.0%` non-zero), `commons_only` (`n = 225` without synthetic shapes) **`64.0% → 74.2%`** (**`+10.2 pts`**, CI `[+5.3, +15.6]`), `clip art` `+14.3`, `logos` `+6.2`, `vector charts` `+10.3`, `synthetic shapes` `+33.3`, truth=`1` `+9.9` (`84.5% → 94.4%`), truth=`2–5` `+40.5`, `1` parse error (`0` caps), `5.38 s` LFM3 median (`4.48 s` blended). C1 therefore ships on **both photo and flat paths**.
- **Final C2, reliability, & memory figures (`gate_shipped0_lfm3_boxes`):**
  - **Fused-count Plan C2 `count_agreement`** (`truth >= 1`, `n = 142`): **`86.0%`** exact when `lfm3_direct_think` agrees (`n = 86`) vs **`37.5%`** when it disagrees (`n = 56`), **`+48.5 pts`**.
  - **Final `reliability_by_reported` preview (`n = 231`):** `0: 93.9%` (`n=33`), `1: 47.4%` (`n=95`), `2: 46.7%` (`n=45`), `3: 63.2%` (`n=19`), `4–5: 50.0%` (`n=18`), `6+: 47.6%` (`n=21`).
  - **Isolated `LFM3-VL-2B-ONNX` `q8` memory (`lfm3_stage0_memory_count.json` + `lfm3_stage0_memory.json`):** `512/1536` count check peaks at **`4.4 GB`** (`3.8 GB` resident); worst-case `q8:512` caption+VQA peaks at **`5.0 GB`** (`4.4 GB` resident).

---

## Order, working rules, and verification

1. **Stage 0**, then stop for the user's go-ahead.
2. **Screens on cached data** (`C0`, `C1` seen): queued for when the user is away; then stop and report.
3. **One shared fresh round** with Plans A and B, plus user blind spot-check (and a new user-blind-checked look-alike set for `C3`).
4. **Gates, then ship** one change at a time: baseline parity on cached replies, `ruff` + `mypy`, unit tests (`--ignore=tests/test_server.py`) + targeted `tests/test_server.py`, torch-free import check, `server_status` memory check (`MODEL_MEMORY_GB` + `MODEL_RESIDENT_GB`), docstrings, `manifest.json`, `server.json`, `README.md`, `README_DETAILED.md`, `CLAUDE.md`, and `frontier_capability_gaps.md`.

**Not repeated (closed):** `V2` whole-image veto; CountGD, SAM 3, and OWLv2 as counters; tiling and exemplars; PaliGemma 2 (parked).

---

## Sources

- https://www.liquid.ai/blog/lfm3
- https://huggingface.co/LiquidAI/LFM3-VL-2B and https://huggingface.co/LiquidAI/LFM3-VL-2B-ONNX
- https://github.com/Liquid4All/onnx-export (`src/liquidonnx/lfm3_vl/session.py`)
- https://huggingface.co/tiiuae/Falcon-Perception, https://arxiv.org/pdf/2603.27365, and https://arxiv.org/abs/2608.18881 (Falcon Perception-HD)
- https://arxiv.org/pdf/2512.23351 (CountGD++), https://arxiv.org/html/2605.18063 (MixCount)
- https://arxiv.org/html/2409.17146v2 (Molmo: point then count), https://arxiv.org/html/2601.10611v4 (Molmo2)
