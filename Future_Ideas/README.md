# Future_Ideas: plans and where they live

Every plan for this repo lives in this folder. Reorganised 2026-11-02.

## Live

**Done: [archive/Improvement_Plan_2026-12-18.md](archive/Improvement_Plan_2026-12-18.md)** (2026-12-18 to 2026-12-22; the scoreboard review after Handoff_And_Specialists. Every step run or closed: confidence `status` shipped, Track S closed after the profile, Track T NO-GO, Track N shipped masks, cutouts, `segment` and `estimate_depth`, Track M closed for now (Gemma 4 worse than LFM2.5, Ferret-UI research-only, Surya probed and closed). Archived 2026-12-22.)

**Done: [archive/Release_Tool_Contract_Plan.md](archive/Release_Tool_Contract_Plan.md)** (2026-12-24; release prep: tool
descriptions that fit client limits, server instructions, and outputs that report evidence rather than verdicts.)

**Proposed: [Handoff_And_Specialists_Plan.md](Handoff_And_Specialists_Plan.md)** (2026-12-16; the accuracy plan after
Lagging_Tools, merged with a second full-record review and revised on the user's review: specialists first, confidence
values but no image hand-off; decisions answered, nothing run yet).

**Proposed: [NEXT_GEN_IMPROVEMENT_PLAN.md](NEXT_GEN_IMPROVEMENT_PLAN.md)** (2026-12-22; the next-generation performance
audit: levers outside every prior speed pass's scope — cross-call result caching, parallel ONNX session construction,
an onnxruntime-genai decoder screen, the Track S item 3 encoder desk check, a cross-tool decoded-image LRU, and a
`tools/list` token audit; nothing run, no source changed.)

The previous accuracy plan (2026-12-07): the Lagging_Tools plan and its five child plans are done and archived,
with one status table in [archive/Lagging_Tools_Improvement_Plan.md](archive/Lagging_Tools_Improvement_Plan.md). What is
still open is in [Open_Ideas_By_Tool.md](Open_Ideas_By_Tool.md).
The code-only [Output_And_Ingestion_Plan.md](archive/Output_And_Ingestion_Plan.md) is done too (2026-12-08) and archived.
The code-only [Speed_And_Memory_Plan.md](archive/Speed_And_Memory_Plan.md) is done too (2026-12-16) and archived.

| File | What it is |
| --- | --- |
| [Lagging_Tools_Improvement_Plan_2026-12-18.md](Lagging_Tools_Improvement_Plan_2026-12-18.md) | Addendum to the 2026-12-18 plan, approved 2026-12-18 (four decisions): flat-count shape-class Stage 0, text-question miss split + extractor, corrected Track S skips; OCR super-resolution and `confidence.py`-now dropped |
| [NEXT_GEN_IMPROVEMENT_PLAN.md](NEXT_GEN_IMPROVEMENT_PLAN.md) | 2026-12-22 performance audit: result cache (R1), parallel ONNX loads (R2), ORT-Genai decoder screen (R3), encoder desk check (R4), decoded-image LRU (R5), schema token audit (R6), plus a memory & model-count reduction track (M-N1..M-N7, added same day): SAM 2 → SAM 3 merge, Moondream retirement, deep-caption double-copy release, Grounding DINO / EasyOCR replacement screens, post-call buffer release; proposed, nothing run |
| [CV_Quality_Improvement_Plan.md](CV_Quality_Improvement_Plan.md) | 2026-12-22 CV-quality plan, same fast/light/CPU limits: scoreboard with owners (section 1), cross-detector consensus for false boxes/yes (Q1), spatial contact/containment geometry (Q2), stray-character filter retry (Q3), caption deep re-derivation (Q4), per-watt bar for Track M candidates (Q5); proposed, nothing run |
| [CV_Quality_Improvement_Plan_2.md](CV_Quality_Improvement_Plan_2.md) | 2026-12-23 second CV-quality plan (another model, 8 proposals P1-P8); reviewed same day, Section 0 supersedes: figure hygiene ready; P7a replay, P5 instance screen, P3a diagnosis, P1 margin-only arm (needs Q1(b) reopened) survive; P4, P7b, P8a, WordNet veto closed |
| [archive/Improvement_Plan_2026-12-18.md](archive/Improvement_Plan_2026-12-18.md) | Done 2026-12-22. 2026-12-18 review: the scoreboard after phase-11 run #5, confidence rollout (Track C), latency profiling (Track S), real-table structure (Track T), new capabilities (Track N), standing model intake (Track M) |
| [Handoff_And_Specialists_Plan.md](Handoff_And_Specialists_Plan.md) | 2026-12-16 review: what worked and failed, specialist models for charts, tables and diff, standing model intake, measurement fixes, per-answer confidence (no image hand-off), and a library review |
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
| [Structured_Output_Plan.md](archive/Structured_Output_Plan.md) | `Future_Ideas/` | `detect_objects`, `count_objects`, `ocr` | Done 2026-12-05: image geometry and `object_names` shipped; typed schemas dropped; OCR block ids failed the owner's look |
| [Lagging_Tools_Improvement_Plan.md](archive/Lagging_Tools_Improvement_Plan.md) | `Future_Ideas/` | `ocr`, `count_objects`, `query_image`, `caption` | Done 2026-12-07: Wave 0A/0B, P2, CAP-1 V, CAP-3, CAP-4 shipped; OCR-2 confirmed, not shipped; every other screen failed or dropped. Holds the status table |
| [OCR_TextVQA_Improvement_Plan_2.md](archive/OCR_TextVQA_Improvement_Plan_2.md) | `Future_Ideas/` | `ocr` | Closed 2026-12-07: OT0 shipped; OT1, OT2 failed |
| [OCR_Blur_Improvement_Plan_2.md](archive/OCR_Blur_Improvement_Plan_2.md) | `Future_Ideas/` | `ocr` | Closed 2026-12-07: OB1, OB2, OB3 (Restormer) failed; heavy blur open |
| [Counting_Improvement_Plan_3.md](archive/Counting_Improvement_Plan_3.md) | `Future_Ideas/` | `count_objects` | Closed 2026-12-07: C-M done, C3 shipped; C-Part stopped, C-Crowd dropped, C5 parked |
| [Caption_Improvement_Plan_2.md](archive/Caption_Improvement_Plan_2.md) | `Future_Ideas/` | `caption` | Closed 2026-12-07: A1, A2, A5 failed; A3 shipped (`verify_objects`); A4 never run |
| [C1_LFM3_Count_Handoff.md](archive/C1_LFM3_Count_Handoff.md) | `Future_Ideas/` | `count_objects` | Run; C1 shipped 2026-11-27 |
| [Wave1_Peer_Review_Package.md](archive/Wave1_Peer_Review_Package.md) | `Future_Ideas/` | lagging tools | Step #3 done 2026-11-29: OT0, C3 shipped; C-Crowd dropped |
| [Chart_Counter_Plan.md](archive/Chart_Counter_Plan.md) | (new 2026-12-07) | `count_objects` | Closed at Stage 0: geometry oracle fixed 4 of 38 flat chart/6+ misses (bar 8), broke 44 |
| [Output_And_Ingestion_Plan.md](archive/Output_And_Ingestion_Plan.md) | `Future_Ideas/` | all | Done 2026-12-08: steps 1-3 shipped (`pages=`, `query_image` context, page scope), 4 kept 72 dpi, 5a failed (OCR groups), 6-16 shipped (honesty/parity, `NaN` cleanup, zero-cost signals, metadata/payload controls), 17 failed (`diff_images` screen) |
| [Speed_And_Memory_Plan.md](archive/Speed_And_Memory_Plan.md) | `Future_Ideas/` | server | Done 2026-12-16: M2 (LFM3 memory patterns off), S3 (LFM2.5 encode cache), Q3 (SAM 3 bf16), LFM3 and LFM2.5 at 12 threads, Moondream2 seeded; M1, S5, Q2 failed; `no_arena`, S4 declined |
| [Ergo_CV_Quality_improvment.md](archive/Ergo_CV_Quality_improvment.md) | `Future_Ideas/` | `spatial_relations`, `count_objects`, defect probe | Closed by the user 2026-12-24: P6 (`boxes`) shipped; P1, P7 and CountGD on crowds failed; P2 closed on paper; P5 never run; P3, P4 parked in Open_Ideas |
