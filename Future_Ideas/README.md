# Future_Ideas: plans and where they live

Every plan for this repo lives in this folder. Reorganised 2026-11-02.

## Live

| File | What it is |
| --- | --- |
| [Lagging_Tools_Improvement_Plan.md](Lagging_Tools_Improvement_Plan.md) | **Approved master plan (`2026-12-02`)** for the 4 lagging tools (`ocr`, `count_objects`, `query_image`, `caption`); covers Wave 0A codebase bug fixes, Wave 0B `IOBinding`/`SAM 3` caching, and Waves 1–4 VisionBench gates (supersedes `Frontier_Gaps_Orchestration_Plan.md`); Wave 0A done 2026-12-02 (see its §0.5) |
| [OCR_TextVQA_Improvement_Plan_2.md](OCR_TextVQA_Improvement_Plan_2.md) | `ocr` TextVQA photos v2 plan (`_lfm_extra` dedup audit, native-res `LFM3` `lfm_read`, two-signal empty-page gate, unseen `round 22` confirm + Frontier `M` baseline) |
| [OCR_Blur_Improvement_Plan_2.md](OCR_Blur_Improvement_Plan_2.md) | `ocr` real-blur v2 plan (blur miss audit, native-res `LFM3` + contextual thinking, two-signal empty-page gate; `Restormer` MIT ONNX deblurring behind Wave 1) |
| [Counting_Improvement_Plan_3.md](Counting_Improvement_Plan_3.md) | `count_objects` v3 plan (post-C1: Frontier `M` on rounds 33/35, `neg_spotted_ball` part-fragmentation guard, disagreement-gated C3 look-alike crop check, 3-way `crowd_range`) |
| [Caption_Improvement_Plan_2.md](Caption_Improvement_Plan_2.md) | `caption` v2 plan (`LFM3-VL-2B` ONNX, CLIP-routed prompts, `verify_objects`, `deep`, `ocr(lfm_read)` retirement gate); A1/A1b/A2/A5 screens run |
| [Structured_Output_Plan.md](Structured_Output_Plan.md) | **Approved (`2026-12-05`)**: replaces the external "Structured Output Enhancements" spec; `image_size`/normalised boxes, typed `outputSchema`, multi-name `detect_objects`, OCR block ids, tool-list token count. No accuracy gates (nothing measured moves) |
| [Open_Ideas_By_Tool.md](Open_Ideas_By_Tool.md) | Every still-valid idea from the archived plans, by tool, with its source |
| [frontier_capability_gaps.md](frontier_capability_gaps.md) | The scoreboard against frontier models (a living reference, not a plan) |
| [image_sources_to_consider.md](image_sources_to_consider.md) | Candidate image sources for VisionBench (reference) |

A new plan goes here at the top level. When it is finished, superseded or closed, `git mv` it into `archive/`,
add a row below, and move any idea it leaves open into `Open_Ideas_By_Tool.md`.

## Archive

Finished, superseded or parked. Older commits, VisionBench scripts and notes cite these at their old paths; the
"Was at" column maps them.

| File in `archive/` | Was at | Tool | Outcome |
| --- | --- | --- | --- |
| FusionVisionMCP_v0.8.0_Agentic_Implementation.md | repo root | all | v0.8.0 shipped |
| FusionVisionMCP_v0.8.0_Sprint_Plan.md | repo root | all | v0.8.0 shipped |
| HANDOFF.md | repo root | all | v0.8.1 worktree handoff; released |
| FusionVisionMCP_v0.8.1_Sprint_Plan.md | `docs/` | all | v0.8.1 shipped |
| ADAPTIVE_THRESHOLD_RISK_ANALYSIS.md | `docs/` | `count_objects` | Analysis; prevalence question carried to the backlog |
| gemini-optional-backend.md | `docs/plans/` | `caption`, `query_image` | Built on an unmerged branch; parked |
| Caption_Ideas.md | `docs/plans/` | `caption` | Folded into the C4 plan 2026-10-17 |
| caption_sprint_plan.md | `Future_Ideas/` | `caption` | C1-C2 done |
| caption_sprint_c4_plan.md | `Future_Ideas/` | `caption` | C4 done; C4-4 LoRA dropped |
| c4_2a_handoff.md, c4_3b_gate1_handoff.md, c4_3b_gate2_handoff.md, c4_5_image_type_handoff.md | `Future_Ideas/` | `caption` | Run |
| c4_5b_label_check_design.md, c4_6_narrow_type_design.md, c4_7_text_line_design.md | `Future_Ideas/` | `caption` | Run; C4-7 shipped |
| Caption_Improvement_Plan.md | `Future_Ideas/` | `caption` | LFM default and `deep` shipped |
| caption_overnight_workplan_2026-10-22.md | `Future_Ideas/` | `caption` | Run |
| OCR-TextVQA_Improvement_Plan.md | `Future_Ideas/` | `ocr` | Ended with nothing to ship (0.18) |
| ocr_blur_improvement_plan.md | `Future_Ideas/` | `ocr` | Sharpened pass and `lfm_read` shipped 2026-10-30 |
| COUNTING_IMPLEMENTATION_PLAN.md (local only, gitignored) | repo root | `count_objects` | Revision 2 of 2026-08-25; superseded by everything below |
| counting_problem_statement.md, counting_plan.md | `Future_Ideas/` | `count_objects` | Superseded by the improvement plan |
| Counting_Improvement_Plan.md | `Future_Ideas/` | `count_objects` | Closed by the user 2026-10-31 |
| detector_ocr_replacement_plan.md | `Future_Ideas/` | `detect_objects`, `count_objects`, `ocr` | Sprint R done; SAM 3 detect and the 0.425 count floor shipped |
| sam3_expansion_plan.md | `Future_Ideas/` | `detect_objects`, `spatial_relations` | Flat detection shipped; spatial reverted |
| Query_Image_Track1_handoff.md | `Future_Ideas/` | `query_image` | Track 1 shipped 2026-10-31 |
| Query_Image_Improvement_Plan.md | `Future_Ideas/` | `query_image` | Done 2026-11-05: V5, presence check and OCR cleaning/excerpts shipped; routing regex failed Gate V9 |
| memory_manager.md | `Future_Ideas/` | server | M1-M4 done; M5 conditional |
| model_variants_and_loras.md | `Future_Ideas/` | all | Matrix measured or ruled out; remaining ideas in the backlog |
| Critique_Composition_Improvement_Plan.md | `Future_Ideas/` | `measure_framing` | Done 2026-11-03: K3 model swaps failed (Moondream2 stays); geometry framing fields shipped and tool renamed `measure_framing` |
| Tool_Assertions_Plan.md | `Future_Ideas/` | all | Done 2026-11-07: scorer v2, assertion-first descriptions, per-output reliability, `count_agreement`, reasoner retirement; no rename (step E closed) |
| Tool_Assertions_B_handoff.md | `Future_Ideas/` | all | Run (step B shipped) |
| [gemma_4_e4b_iq2_xxs_iq2_xs_cpu_vision_guide.md](archive/gemma_4_e4b_iq2_xxs_iq2_xs_cpu_vision_guide.md) | `Future_Ideas/` | all VLMs | Retired 2026-11-24 after Stage 0 pass (2.68/3.1 GB, 11.05s): A1 caption `-13.2` matched / 15 loops, C0 fail (`3/8` neg, `0.17` IoU), B1 `7/20` parse errors |
| [Counting_Improvement_Plan_2.md](archive/Counting_Improvement_Plan_2.md) | `Future_Ideas/` | `count_objects` | C1 + C2-under-C1 shipped 2026-11-27; superseded by Counting_Improvement_Plan_3.md |
| [Query_Image_Improvement_Plan_2.md](archive/Query_Image_Improvement_Plan_2.md) | `Future_Ideas/` | `query_image` | `ROUND34` failed confirm 2026-11-26; superseded by plan 3 |
| [Query_Image_Improvement_Plan_3.md](archive/Query_Image_Improvement_Plan_3.md) | `Future_Ideas/` | `query_image` | Closed 2026-12-01: Q2-F `verify_presence` shipped; Q1, Q3, Q4a, Q4b failed; no open steps |
| [Frontier_Gaps_Orchestration_Plan.md](archive/Frontier_Gaps_Orchestration_Plan.md) | `Future_Ideas/` | all lagging | Waves 0-1 done; superseded 2026-12-02 by Lagging_Tools_Improvement_Plan.md |
