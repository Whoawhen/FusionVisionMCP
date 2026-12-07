# `count_objects` Improvement Plan 3

> **Status:** **Closed 2026-12-07; archived.** C-M (Sonnet 5.5 baseline) done; C3 shipped 2026-11-29; C-Part stopped; C-Crowd dropped (80.6%, level); C5 Falcon Perception parked. Followed by Lagging_Tools P2 (shipped) and CNT-1 (failed). Status table: [Lagging_Tools_Improvement_Plan.md](Lagging_Tools_Improvement_Plan.md).
> **Orchestrated by:** [Frontier_Gaps_Orchestration_Plan.md](Frontier_Gaps_Orchestration_Plan.md)
> **Target files:** [`src/fusion_vision_mcp/tools/detection.py`](../../src/fusion_vision_mcp/tools/detection.py), [`src/fusion_vision_mcp/analysis.py`](../../src/fusion_vision_mcp/analysis.py), [`src/fusion_vision_mcp/geometry.py`](../../src/fusion_vision_mcp/geometry.py), [`src/fusion_vision_mcp/lfm3_boxes.py`](../../src/fusion_vision_mcp/lfm3_boxes.py), [`src/fusion_vision_mcp/lfm3_onnx.py`](../../src/fusion_vision_mcp/lfm3_onnx.py), [`src/fusion_vision_mcp/constants.py`](../../src/fusion_vision_mcp/constants.py)
> **Prior record & scoreboard:** [frontier_capability_gaps.md](../frontier_capability_gaps.md), [Counting_Improvement_Plan_2.md](Counting_Improvement_Plan_2.md), [C1_LFM3_Count_Handoff.md](C1_LFM3_Count_Handoff.md)

---

## 1. Scoreboard Standing Post-C1 (`2026-11-27`)

| Tool | Now | Frontier | Basis | Gap |
| --- | --- | --- | --- | --- |
| `count_objects` (C1, shipped `2026-11-27`) | Photos **55.4%** exact (`round 33`, `n=231`, all sizes: `70.7%` on `1–5`, `47.6%` on `6+`, reported `1` right `78.9%`); flat **78.0%** (`round 35`, `n=300`); flat absent **88.0%**; `count_agreement` photos `85.6%` vs `29.8%`, flat `87.8%` vs `44.9%` | Sonnet 5.5 blind on the same items (2026-11-28): photos **72.3%** (1–3: 83.3%, absent 70.1%), flat **95.7%** (6+: 88.9%) | **M** | **🔻 −16.9 photos / −17.7 flat; level on 1–3 photo objects** |

**Four concrete gaps remain after C1:**
1. ~~**No same-set `M` frontier baseline.**~~ **Closed 2026-11-28 by `C-M`** (Claude Sonnet 5.5, blind, all 531 items; VisionBench `results/frontier_count_sonnet55.json`): photos **72.3%** vs C1 55.4% (−16.9, CI 10.8 to 23.4), flat **95.7%** vs 78.0% (−17.7, CI 13.3 to 22.3). Where the gap is:
   - **Photos, 1–3 present objects: level** (83.3 vs 81.2%, CI −5.2 to 9.4). Not worth more work here.
   - **Photos, absent objects: the largest photo gap** (70.1 vs 35.6%, −34.5). This is gap 3 below, and `C3` is aimed at it.
   - **Flat crowds (6+) and vector charts: large gaps with no candidate in this plan** (6+ 88.9 vs 40.0%, −48.9; vector charts 94.1 vs 51.5%, −42.6). `C-Crowd` only changes the `crowd_range` banner, never `count`, so it does not touch these. Open for a new step.
   - Caveat: one frontier model; 52 photo items are wrong for both, so a label check on those may move the photo figures.
2. **Patterned objects counted part-by-part (`neg_spotted_ball = 19`, waived in C1):** Under the literal name `"ball"`, `LFM3` boxes the spots (`19`) inside `1` ball, whereas `Grounding DINO = 1` and `LFM2.5 = 1` both agree on `1`.
3. **Look-alike absent objects (`69.1%` non-zero on photos):** `C1` only runs on `shipped >= 1` and can only replace or lower boxes if `LFM3` returns `>= 1` box; `C3` (per-box crop denial check) was carried over unrun from Plan 2.
4. **Crowds & noisy `crowd_range` banners:** `6+` photo counts sit at `47.6%` exact (`MAE 1.43`), and on Phase 11 `107/120` `crowd_range` banners fired on `1–3` objects where one detector overcounted (`60.0%` coverage vs `85.9%` on real crowds).

---

## 2. Closed / Do Not Repeat

- **`V2` whole-image `LFM2.5` yes/no veto:** Failed Gate 4.
- **`gate_and0_lfm3_boxes` (`lfm3_direct_think == 0` veto):** Zeroed 3 `"petal"` negative controls.
- **`CountGD`, `SAM 3`, `OWLv2` as primary counters:** All fail literal-name controls (`"ball"`, `"rod"`) or perform worse.
- **Tiling, visual exemplars, interior CIELAB colour, `PaliGemma 2`, `Gemma 4 E4B` `UD-IQ2_M`, and `tests/sample.jpg` flower (`solidity 0.984`):** Closed.

---

## 3. Plan Steps (`C-M`, `C-Part`, `C3`, `C-Crowd`, `C5`)

| Step | Wave | What Changes / Runs | Why It Targets the Root Cause | Pre-Registered Gate / Stop Rule |
| --- | --- | --- | --- | --- |
| **C-M** *(Approved Frontier `M` run)* | **0** | **Blind native-vision frontier counts on `count_round33` (`n=231`) & `flat_round35` (`n=300`):** Run Sonnet 5.5 (and optionally a second frontier model) with the exact same image + object names. | Replaces the **E** `80–90%` (`<= 3`) estimate with an exact same-set **M** table stratified by `truth = 0`, `1–5`, and `6+`. | Updates [frontier_capability_gaps.md](../frontier_capability_gaps.md) from **E** to **M** and reveals whether the true remaining gap sits in `1–5`, `6+`, or absent objects. |
| **C-Part** *(Offline replay → Wave 1 confirm)* | **0 → 1** | **Part-fragmentation guard (`neg_spotted_ball` fix):** When `detector_count == 1`, `count_agreement.lfm_count == 1`, `LFM3` emits `>= 4` boxes with `>= 85%` of centers inside `detector_boxes[0]`, and `SAM2` silhouette of `detector_boxes[0]` has `lobes == 1` and `solidity >= 0.90`, keep `1` instead of `LFM3`'s part boxes. | On `clipart_scene` (3 houses), `LFM2.5 = 3` agrees with `LFM3 = 3` (not `1`), so true merged-group splits are untouched while spotted/textured singletons like `neg_spotted_ball` revert from `19 → 1`. | Replay offline first on all `18` C0 fixtures + cached `r33` (`231`) + `r35` (`300`). **Rule:** must restore **`8/8` literal negative controls**, keep `9/10` positives, and lose `<= 1` net item on `r33 + r35`; else drop. |
| **C3** *(Carried from Plan 2)* | **1** | **Disagreement-gated per-box crop denial check for look-alike absent objects:** Trigger **only** when `count in (1, 2)` **and** `count_agreement.agree is False` (where accuracy is `29.8%` photo / `44.9%` flat — agreed calls pay `0 ms`). Crop each `LFM3` box ([`images.crop_region`](../../src/fusion_vision_mcp/images.py), min-size guarded), ask `LFM3`: *"Is this a {name}, or a different object? If different, name what it is."* Run `CLIP` zero-shot (`[name, alt_name, "something else"]`) **only** on explicit denial, dropping only vetoed boxes. | Solves `V2`'s whole-image false zeros, `count == 2` wipeouts, and `"dog"` vs `"golden retriever"` hyponym false zeros while adding latency only on unreliable `~32%` disagreement calls. | Build a **new look-alike absent set passing user blind check first (`>= 80%`)**. Gate rule: absent `0`-rate 95% CI `> 0`, true `1–2` counts lose `<= 2.0 pts`, all C0 controls held. |
| **C-Crowd** *(Cached replay → fresh crowd slice)* | **1** | **3-way `crowd_range` calibration (`GD` + `LFM3` + `SAM 3`):** Replay cached Gate K (`92` crowds) + Phase 11 (`747` counts) + `r33`. Test gating `crowd_range` display on `>= 2` of `(GD, LFM3, SAM 3)` reaching `>= 4` (or `LFM3 >= 4`), and compare `[min(GD, LFM3, SAM 3), max(...)]` vs `[min(LFM3, SAM 3), max(...)]`. | Cuts the `107/120` false crowd banners on generalist `1–3` objects while keeping real-crowd bracketing sharp. | Real-crowd coverage `>= 85%` on fresh crowd slice while cutting false `1–3` object crowd banners on generalist scenes by `>= 50%`. |
| **C5** *(Parked / Contingent)* | **2+** | **Crowds via `tiiuae/Falcon-Perception` (`0.6B`, Apache-2.0):** Blocked on Windows CPU (`import triton`, `@triton.jit`, `torch.compile(flex_attention)`). | First non-Chinese dense counter found (Dense mask F1 `80.5`). | Remains parked until a Windows CPU / ONNX export exists **and** `C-M` shows a material `6+` crowd gap vs frontier (`> 10 pts`). |

---

## 4. Contract & Parity Invariants

- **`count == len(bboxes)`** holds on every path (`C-Part` reverting to `1` keeps `detector_boxes` and `scores`, updating `count_basis` clearly).
- **`possibly_more` and `crowd_range`** stay computed against `detector_count` (`C-Crowd` updates `crowd_range`'s display gate and bracket documentation only after fresh crowd confirmation).
- **`analysis.count_image`** (used by `query_image(check_consistency=true)`) stays independent unless updated and verified under `Query_Image_Improvement_Plan_3.md` (`Q1`).
- **Control check:** Every change re-verifies all `18` C0 fixtures under both fixture and literal names (`neg_spotted_ball` first!).
