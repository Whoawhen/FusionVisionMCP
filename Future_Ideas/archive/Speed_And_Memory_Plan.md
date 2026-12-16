# Speed and memory efficiency plan

Status (2026-12-16): **done and archived.** Shipped: M2 (LFM3 memory patterns off), S3 (LFM2.5 encode cache), Q3
(SAM 3 bf16), Q4 (LFM3 at 12 threads), LFM2.5 at 12 threads (the user's choice) and Moondream2 seeded (re-scored on
existing sets). Dropped or failed: M1, S5, Q2; Q1 settled by an earlier test; M2 `no_arena` and S4 declined by the user.
The user answered the plan's three decisions on 2026-12-15 (see "Decisions" at the end), then gave the go-ahead to carry
on through the steps that need no decision of theirs. B1's result moved M2 ahead of M1; B0 kept that order.

## Why now

Every accuracy plan has closed, and what they shipped made the tools slower and larger. Today, from the figures the
tools' own records quote:

| Tool (defaults) | Time per call, CPU | Where it goes |
| --- | --- | --- |
| `caption` | ~14 s (prose ~11 s) | LFM2.5-VL ONNX prose, CLIP type line, PP-OCRv6 text line |
| `caption(deep=true)` | ~35 s | LFM2.5-VL bf16 (a second copy of the same model, 7.0 GB peak), 4 tiles |
| `ocr` | PP-OCRv6 + ~1.4 s sharpened + ~5 s `lfm_read` on a page with text | |
| `query_image` | ~5 s; `verify_presence` +11 s median on a yes | LFM2.5-VL ONNX; SAM 3, then Grounding DINO |
| `detect_objects` | ~7 s; 4 names 8.9 s (S2 cache) | SAM 3 encode at 1008 px, fp32 |
| `count_objects` | detector + 4-8 s `lfm_check` + ~5 s LFM3 + P2's SAM 3 (+12-15 s median on agreeing 1-2 counts) + `crowd_range` ~7 s when run | five models in one call |

Those figures come from different dates and machine states; no one has measured every tool end to end on one set.

**The shared server's log shows memory turning into time.** `%LOCALAPPDATA%\FusionVisionMCP\shared_server.log`,
2026-10-25 to 2026-12-13 (read 2026-12-15):

- LFM2.5-VL ONNX was loaded **89 times, 16.7 s each on average** (1,486 s in all), far more than any other model.
- It was released **31 times to make room for CLIP** ("Aesthetic", 2.0 GB, a 2.5 s load) and CLIP 32 times to make
  room for it: the default `caption` uses both, so on a squeezed machine each caption can evict the other's model and
  the next call pays a 16.7 s reload. It was also released 28 times for a SAM 3 call and 10 times for LFM3.
- The manager evicts the least recently used idle model, so it threw out a model that takes 16.7 s to reload to make
  room for one that takes 2.5 s.

Some of these loads were during benchmark sessions, not ordinary use, so the counts show how loads behave under
memory pressure, not how often an ordinary call reloads. B1 (below) found most of them were one benchmark.

Peaks today (`constants.MODEL_MEMORY_GB`, measured 2026-10-25 onward): LFM2.5-VL ONNX 8.7, SAM 3 7.3, LFM2.5-VL bf16
7.0, Moondream2 5.0 (fp32, kept only for `measure_framing`'s two questions and `deep`'s fallback), LFM3 ONNX 5.0,
Florence-2 2.9, Grounding DINO 2.1, CLIP 2.0. Everything at once would peak near 45 GB on a 31.5 GB machine.

## Rules

- **Two kinds of change, two bars.**
  - *Equivalence changes* (no output may change): every output byte-identical to the shipped code on a fixed set,
    old code frozen in the gate script and run side by side in one process, as Wave 0B's `S1` and `S2` were. Ship bar
    (decided 2026-12-15): median wall time at least 5% lower on the tools the change touches, or peak memory at least
    0.5 GB lower, and neither worse beyond `S1`'s 1.02 ratio. **A change that is identical but under the bar goes to
    the user with its figures, who decides; it is neither shipped nor dropped without asking.**
  - *Output-changing changes* (dtype, resolution, a different runtime, thread counts that change results): each needs
    the accuracy gate of every tool whose output moves, with rules fixed before the run. A screen on speed and memory
    comes first, so no accuracy scoring is spent on a change that is not faster or smaller.
  - **No new images (the user's decision, 2026-12-15).** Every gate scores against sets and labels that already exist
    (VisionBench rounds, their cached shipped outputs and the user's earlier blind checks), even where a tool's CLAUDE.md
    section would ask for a fresh round. Each result names the set it used and is quoted as a seen-set figure. A gate
    with no existing set that fits does not run; it comes back to the user.
- **Timing hygiene.** No timed run while another heavy process holds memory (the 2026-12-07 ComfyUI run had to be
  thrown away) or while a benchmark times. Arms are interleaved in one process, medians over the whole set, cold and
  warm loads reported separately. Long timed runs start when the user says bed or work.
- **Standing constraints.** No new Chinese-developed models; no heavy tuning of Grounding DINO or PP-OCRv6 while they
  wait for replacement (so they are measured here, not tuned). CPU only (see "Not in this plan"). Any change to a
  model's footprint updates `MODEL_MEMORY_GB` / `MODEL_RESIDENT_GB` from VisionBench `model_memory.py`, not by hand.
- **No run without a decision.** Each step says what its result decides; a step whose outcome is already settled by
  an earlier one is dropped, not run.

## Stage 0: measure (no change to any output)

**B0, the baseline profile** (Opus 5.5 to write the rules; the run in the same session). A VisionBench script,
`speed_b0_baseline.py`, on a fixed stratified set (`stratified_probe_items`, the 20 generalist images `S1` and `S2`
used; seen images are fine, since nothing here is an accuracy figure):

- every tool at its defaults, plus the opt-ins people use (`deep`, `verify_presence`, `check_consistency`,
  `verify_objects`), each called through the real MCP wire protocol against a fresh server;
- wall time cold (first call after start) and warm, and per stage. Per-stage timing needs a small source change: a
  `timed(stage)` context manager that logs at DEBUG and never touches a result. That change is checked byte-identical on
  the set like any equivalence change, and ships on its own;
- peak private bytes per call (the method `model_memory.py` uses) and each model's load time.

Output: one table, seconds and GB by tool and by stage, committed to VisionBench `results/` and summarised here.
**It decides** which Stage 1 and Stage 2 steps run and in what order; the estimates below are guesses until then.

**B1, real-use reloads** (Sonnet 5.5, new session + handoff: a log parser to a spec). Parse the shared server's log
into loads, releases (with reason) and calls, split by whether a benchmark was running (VisionBench's results files
give the run windows). **It decides** whether M1 matters in ordinary use or only under benchmark load.

**B1 result (2026-12-15, Opus 5.5).** VisionBench `speed_b1_reloads.py` -> `results/speed_b1_loads.csv` (241 loads) and
`speed_b1_releases.csv` (237 logged releases), log 2026-10-25 to 2026-12-13, queried with DuckDB.
- **The thrash in "Why now" was mostly one benchmark.** Q2-F's gate (`q2f_gate.py`, the only benchmark that drove the
  shared server, 2026-11-30 18:46 to 2026-12-01 02:26) accounts for 64 of the 89 LFM2.5-VL ONNX loads and every one of
  the CLIP/LFM2.5 swaps but 10.
- **Real use is light but squeezed.** Outside that window the server loaded models on 5 days: 48 reloads, 421 s of
  reload time in all. 43% of those loads started with under 8 GB RAM free (other programs held the rest).
- **In real use the swaps are inside `count_objects` more than `caption`:** LFM2.5-VL ONNX pushed out by LFM3 10 times,
  SAM 3 by LFM2.5 9, LFM3 by SAM 3 7; CLIP and LFM2.5 5 each way. A count with `lfm_check`, C1 and P2 needs LFM2.5
  (8.7 GB), LFM3 (5.0) and SAM 3 (7.3) in one call, about 21 GB of peaks, with 8-10 GB free.
- **The idle timer never fired:** no release in seven weeks says "idle"; every model was pushed out by memory
  pressure, all within six minutes of loading. Not a sign of a bug, since no model stayed loaded long enough.

**B0 result (2026-12-15, Opus 5.5).** VisionBench `speed_b0_baseline.py` -> `results/speed_b0_summary.json`,
`speed_b0_calls.jsonl` (588 calls), `speed_b0_timing.jsonl` (the new hook's records). 20 images x 15 tool variants, each
tool on a fresh stdio server, two arms: `old` (the code at `7c6ef0d`, a worktree) and `new` (the working tree with the
timing hook on). The machine had 13-15 GB free at the start of each arm (other programs held the rest; run with
`--force`), so the squeeze B1 found in real use is in these figures too.

- **The timing hook is identical:** 293 of 294 compared results byte-identical. The one difference is
  `measure_framing`'s prose `critique` on one image: Moondream2's `query` samples (temperature 0.5, top-p 0.3) with no
  seed, so that line is not repeatable between runs whatever the code. A finding in its own right (Q2 below).
- Warm medians (seconds) and where they go:

| Tool (variant) | Warm median | p90 | Model time (warm median) | Reloads in the 19 warm calls |
| --- | --- | --- | --- | --- |
| `caption` | 15.1 | 19.5 | LFM2.5 ONNX 12.6, PP-OCRv6 1.4, CLIP 0.6 | 0 |
| `caption(deep)` | 36.0 | 44.8 | LFM2.5 bf16 34.1 | 0 |
| `caption(verify_objects)` | 30.7 | 42.6 | + SAM 3 | 197 s |
| `ocr` | 8.5 | 33.2 | LFM2.5 ONNX 4.5, PP-OCRv6 3.2 | 25 s |
| `query_image` | 6.8 | 10.2 | LFM2.5 ONNX 4.9, PP-OCRv6 1.7 | 0 |
| `query_image(check_consistency)` | 11.4 | 16.7 | LFM2.5 ONNX 9.6 (two asks) | 0 |
| `query_image(verify_presence)`, present | 27.9 | 66.2 | SAM 3 8.5, LFM2.5 6.6 | 306 s |
| `query_image(verify_presence)`, absent | 6.9 | 56.2 | LFM2.5 6.4 | 108 s |
| `detect_objects` | 6.5 | 7.3 | SAM 3 6.4 | 0 |
| `count_objects` | 38.6 | 51.9 | LFM3 4.3, LFM2.5 3.5, Grounding DINO 3.1, SAM2 0.7 | 393 s |
| `measure_framing` | 21.1 | 28.5 | Moondream2 18.4 (two questions), Florence-2 2.5 | 0 |
| `spatial_relations` | 7.0 | 7.4 | Grounding DINO 6.2, SAM2 0.6 | 0 |
| `dense_region_caption` | 2.5 | 4.5 | Florence-2 2.5 | 0 |
| `classify_image` / `score_aesthetics` | 0.3 / 0.7 | | CLIP | 0 |

- Load times (median): LFM2.5 ONNX 12.2 s (62 loads), LFM2.5 bf16 11.6, Moondream2 7.0, LFM3 6.7, SAM 3 3.7, CLIP 1.9,
  Florence-2 2.0, Grounding DINO 1.0.
- **Reloads are the largest single cost** wherever a tool needs SAM 3 next to LFM2.5: about half of a warm `count`
  (393 s over 19 calls) and most of `verify_presence`'s tail. On a 15 GB-free machine LFM2.5 ONNX (8.7 GB peak) and
  SAM 3 (7.3) cannot both stay, and LFM2.5 is the one that takes 12 s to come back.
- **Model time is mostly LFM2.5:** 1,350 s of the run's model time was LFM2.5 ONNX (`answer` 4.9 s median, `caption`
  12.0 s), then LFM2.5 bf16 (`deep`, 683 s), SAM 3 (549 s), Moondream2 (308 s, 10.3 s a question).

**What B0 decides.** Order stands with M2 first (smaller LFM2.5 is the lever on the reloads), then S3 (LFM2.5 is asked
two or more times about one image in `check_consistency`, `count_objects` and `verify_presence`), then M1. In Stage 2,
Q1 (`deep`, 34 s) and Q2 (Moondream2, 18 s per `measure_framing`) are the large ones; Q2 should also seed Moondream2's
`query`, which would make `measure_framing` repeatable (an output change, so gated with it). S5 is screened only on
`count_objects` and `caption(verify_objects)`: elsewhere one model holds over 80% of the time.

**What B1 decides.** M1 (cost-aware eviction) can only choose *which* model goes; with 8-10 GB free and ~21 GB needed
by one count, something reloads whatever the policy. So **M2 (smaller ONNX footprints) moves ahead of M1**, and M1 is
re-judged after M2 on how much thrash is left. M1's design should also cover the count pipeline's three-model sequence,
not only the caption's two.

## Stage 1: equivalence changes (outputs byte-identical)

**M1, cost-aware eviction** (Opus 5.5 to design, Sonnet 5.5 to build to the spec + tests). `MemoryManager` picks idle
models to release by least recent use. Pick instead by what the release costs: the model's measured reload time
(B0, or the log's means) times a recency weight, so CLIP (2.5 s) goes before LFM2.5-VL ONNX (16.7 s). Also keep a
model that the running tool call has already used (the caption's LFM while CLIP loads), unless nothing else can make
room. Server-side only: no output changes by construction, and `tests/test_memory*.py` gets the thrash case as a
regression test. **Measured by** replaying the B1 call sequence against the old and new policy in a memory-stress
run (`memory_stress.py` already squeezes RAM): reload seconds avoided, no new refusals. Expected to matter most on a
squeezed machine; worth nothing if B1 shows reloads are rare in real use.

**M1 screen (2026-12-16, Opus 5.5): dropped.** VisionBench `speed_m1_sim.py` (no models; rule fixed before the run)
replays B0's 799 model calls through a model of `MemoryManager` with the current `MODEL_MEMORY_GB` /
`MODEL_RESIDENT_GB` and B0's load times, in B0's tool order and image by image, at 10, 13, 15 and 20 GB free. Against
the shipped least-recently-used order, total reload seconds at 13 / 15 GB:

| Policy | B0 order 13 / 15 GB | Image order 13 / 15 GB |
| --- | --- | --- |
| LRU (shipped) | 1,234 / 1,060 s | 2,179 / 2,005 s |
| cheapest reload first | +2% / +10% | +6% / +3% |
| cost x age decay | +2% / -5% | +6% / +3% |
| cheapest first, pinning the running call's models | 0% / -10% | +4% / +6% |

No policy cut reloads by the 20% the rule asked for in every case; most did worse. With 13-15 GB free a count or a
`verify_presence` call needs more than fits whatever is kept, so choosing *which* model goes mostly moves the reload. Cost
order helps only with room to spare (20 GB: 281 -> 198 s, 1,042 -> 873 s), which real use rarely has (B1: 8-10 GB free).
M1 is not built; the lever is smaller models (M2, Q1-Q3).

**M2, ONNX Runtime memory options** (Opus 5.5). LFM2.5-VL ONNX holds 7.7 GB between calls and peaks at 8.7 GB, though
its files (fp32 vision encoder and embeddings, q8 decoder) are much smaller than that. ORT keeps prepacked copies of
weights and an arena. Try, one at a time and together: `enable_cpu_mem_arena=False`, `enable_mem_pattern=False`,
`session.disable_prepacking`, and loading external initializers by memory map. Same for LFM3 ONNX (5.0 GB). Gate: the
`S1` gate's 40 replies byte-identical, speed within 1.02, resident and peak from `model_memory.py`. **Decides** the new
`MODEL_MEMORY_GB` figures; at least 1 GB off LFM2.5-VL ONNX would also ease M1's thrash, since a caption needs both
models at once.

**M2 result (2026-12-16, Opus 5.5).** VisionBench `speed_m2_ort_memory.py` (rules in its docstring, fixed before run
1) -> `results/speed_m2_ort_memory.json`; one fresh process per model and arm; LFM2.5-VL ONNX on the S1 set's 40 calls,
LFM3 on 20 box requests. Two corrections, both recorded in the script: run 1 was stopped because `no_prepack` made each
LFM2.5 call ~30x slower (221 s median against 7.6 s), so it and `all` were dropped (run 1 kept as
`speed_m2_ort_memory_partial_run1.json`); and LFM3's replies carry their own `seconds`, which was stripped before
comparing (the summary's "void" is that field; with it stripped base and base2 agree 20/20).

| Arm | LFM2.5-VL ONNX (40 calls) | LFM3-VL ONNX (20 calls) | Verdict |
| --- | --- | --- | --- |
| `no_mempattern` | 40/40 identical; resident 7.45 GB, peak 8.7 (no change); x1.016 | 20/20; resident 4.74 -> 3.96 GB, peak 5.4 -> 4.5; x0.99 | **shipped on LFM3** |
| `no_arena` | 40/40; resident 7.45 -> 6.63 GB, peak 8.7 (no change); **x1.056** | 20/20; resident 4.74 -> 3.19, peak 5.4 -> 4.1; **x1.136** | fails rule 2 on speed: **to the user** |
| `no_prepack` | ~30x slower | not run | dropped |

- **Shipped:** `lfm3_onnx` sets `enable_mem_pattern = False`; source re-run against the gate arm 20/20 identical, 3.96 GB
  resident, 4.5 peak. With memory patterns on, LFM3 *grows* as it meets new input shapes (3.4 GB after load, 4.7 after 20
  calls, peak 5.4, above the old 5.0 estimate); off, it stays at 4.0 / 4.5. `MODEL_MEMORY_GB` 5.0 -> 4.5 and
  `MODEL_RESIDENT_GB` 4.4 -> 4.0 by the table's rule over those 20 calls (`model_memory.py`, now with LFM3, gives 4.5
  -> 4.3 on its one call). LFM2.5 keeps the default: nothing to gain there.
- **For the user:** `no_arena` trades speed for resident memory. On LFM2.5 ONNX: 0.8 GB less held between calls, 5.6%
  slower, peak unchanged (so it does not let LFM2.5 and SAM 3 fit together on a 15 GB-free machine). On LFM3 on top of
  `no_mempattern`: not measured as a pair.
- Not tried: loading external initializers by memory map (no switch for it that a run could verify).

**S3, LFM2.5-VL encodes an image once** (Opus 5.5 rules, Sonnet 5.5 build). As `S2` did for SAM 3: keep the vision
encoder's output for the last image, keyed by a digest of the exact pixel tensor. Several tool calls ask LFM2.5 more
than once about one image: `check_consistency`'s control question, `count_objects`' presence and count questions
(`lfm_check`), and `verify_presence`'s count step. B0 says how much of a ~5 s answer the encode is; if under 10%, drop
the step. Gate: byte-identical replies on the set, as `S1`.

**S3 result (2026-12-16, Opus 5.5): shipped.** VisionBench `speed_s3_lfm_encode_cache.py` (rules fixed before the run)
-> `results/speed_s3_lfm_encode_cache.json`. 20 images x up to 5 asks in the order the tools make them (caption,
`query_image`, `lfm_check`'s presence and count questions, `ocr`'s `lfm_read`), `old` (the pre-S3 `generate`, frozen in
the script) and `new` (src) alternating per call in one process: **100/100 replies identical**; median per call 4.19 ->
2.52 s; on the 80 repeat asks 4.10 -> 2.37 s (x0.59). The encoder alone measured 1.35 s median per image, so the saving
on a repeat (~1.7 s) is the encode plus what feeding the session cost. `LfmOnnxCaptioner._features` keeps the last
image's tokens (~2 MB), keyed by a blake2b digest of the three processor tensors with their shapes; read-only so no
caller can change the cached copy. Helps every second ask about one image: `check_consistency`'s control,
`count_objects`' presence and count questions, `verify_presence`'s count step, and one tool after another on the
same picture. Pinned by `tests/test_lfm_onnx.py` (hit, miss on other pixels or shape, last image only).

**S4, cold-load time** (Sonnet 5.5, new session + handoff). LFM2.5-VL ONNX takes 16.7 s to load, Florence-2 24 s.
For the ONNX models, save the graph-optimised model once (`optimized_model_filepath`) and load that; for the torch
models, check what the load spends (safetensors read vs `trust_remote_code` import vs `.to()`). Gate: byte-identical
outputs, load time from B0's method. **Decides** nothing if M1 makes reloads rare, so it runs after M1.

**S5, overlapping independent stages** (screen first, Opus 5.5). `caption`'s CLIP type line, its text line and the LFM
prose do not depend on each other; neither do `count_objects`' SAM 3 runs and its LFM steps. Running them in threads
is identical by construction if no model is shared, but the CPU has 24 threads and ONNX already uses 18, so it may be
no faster. Screen: wall time on B0's set with two thread pools; continue only at 10%+ on a tool.

**S4 probe (2026-12-16, Opus 5.5): not built, to the user.** VisionBench `speed_s4_load_probe.py` times each part of
an LFM2.5-VL ONNX load, warm, in a fresh process: vision session 1.4 s, embeddings 1.3, decoder 5.0, processor 1.2
(~9 s, plus imports in a fresh server). With graph optimisation off the decoder loads in 3.1 s, so a saved optimised
model could take **at most ~1.9 s off a ~12 s reload**; the rest is reading weights. It would also write a second ~4 GB
copy of the decoder to C: (and an ALL-level optimised graph can be machine-specific). Worth it only if reloads stay
frequent; B1 found ~20 LFM2.5 reloads in seven weeks of real use, so ~40 s saved. **The user's call**; not built.

**S5 screen (2026-12-16, Opus 5.5): fails.** VisionBench `speed_s5_caption_overlap.py`: `caption`'s LFM prose with the
CLIP type line and the PP-OCRv6 reading run in a second thread, against one after the other, 11 images, order alternated:
captions 11/11 identical, median wall 14.1 s sequential vs 16.3 s threaded, median paired ratio x0.96. Under the 10%
screen: the CPU is already busy with LFM's 18 threads, so the side work slows the prose about as much as it saves.
`count_objects` was not screened: its steps read each other's results (`lfm_check` the detector's count, C1 the checked
count, P2 the agreement), leaving only `crowd_range`'s SAM 3 (rarely run) to overlap. Not built.

## Stage 2: changes that move outputs (accuracy-gated)

Each starts with a speed/memory screen on B0's set; only a pass is scored for accuracy, on existing sets only.

**Q1, `deep` on the ONNX model** (Opus 5.5). `deep` loads a second copy of LFM2.5-VL in bf16 (7.0 GB peak, ~35 s). The
ONNX copy is already loaded for every other tool, and four tiles on it took 20 s when the caption plan measured it
(2026-10-23). Moving `deep` there would drop a 6.6 GB resident model and about 15 s per call. Gate: `deep`'s figures
(74.8% key facts on the 280 held-out images, its CHAIR, the type line's +1.3 matched on round 21) re-scored on those
same sets against the cached shipped `deep` captions, rules fixed before. Largest expected gain in the plan; also the largest accuracy risk (the 768-token budget, the ONNX decoder's
q8 weights).

**Q2, Moondream2 in bf16** (Opus 5.5). It runs in fp32 on CPU (5.0 GB peak) for two questions in `measure_framing`
and `deep`'s fallback. bf16 would roughly halve it, as Florence-2's move did. Gate: `measure_framing`'s subject naming
(84.4% box match on the 96 photos) and the busy-background hint (69% agreement with the user's blind calls), re-scored on
those same photos and labels. Retiring Moondream2 is not
part of this: LFM2.5 and LFM3 both failed to replace it (K3, 2026-12-07).

**Q3, SAM 3 cheaper** (Opus 5.5, screen first). SAM 3 runs in fp32 at 1008 px: 7.3 GB peak, ~7 s an image, and it now
runs on most agreeing counts of 1-2 (P2) and in `verify_presence`. Screen bf16 for speed first: bf16 on this CPU may be
slower than fp32, and then the step stops. Gate if it passes: `replacement_gate2.py` (the detection rules) and P2's
round 40 gate.

**Q4, thread counts** (Sonnet 5.5 for the sweep, Opus 5.5 to judge). ONNX runs at 18 threads (as the caption gate ran);
torch at its default. On a 24-thread hybrid CPU the best count may differ per model, and two clients on the shared
server oversubscribe. First check whether a different count changes any output; if it does not, it is an equivalence
change and Stage 1's bar applies; if it does, the gate of every tool the model serves.

**Q1 result (2026-12-16, Opus 5.5): already settled, not re-run.** VisionBench `deep_onnx.py` (2026-10-23) tested exactly
this on the 120 caption tune images against bf16 `deep`, rules fixed before it ran: 4 tiles lost 2.5 points of key facts
(76.1 vs 78.5; matched -2.2), and the amendment's three variants (10 tiles; a "describe everything" prompt at 4 and 10
tiles) lost 2.9 to 3.8. None met the -1.0 margin, so `chair` and `confirm` never ran. The plan missed this record;
re-running it would spend a run on a settled question. Moving `deep` to ONNX needs something new (a different export or
precision), not a re-test.

**Q2 screen (2026-12-16, Opus 5.5): fails.** VisionBench `speed_q2_moondream_bf16_screen.py`, Moondream2 on 10 images x
its two framing questions, a fresh process per arm: fp32 9.72 s median, 4.41 GB resident, 4.68 peak; loaded straight
into bf16, 9.86 s, 4.43 GB, 4.69 peak. bf16 is neither faster nor smaller here (the resident figure did not move), so
there is nothing to gate. Seeding its `query` (B0's finding) is left for the user: it would make `measure_framing`'s
critique repeatable, but it changes that output.

**Q3 screen (2026-12-16, Opus 5.5): passes.** VisionBench `speed_q3_sam3_bf16_screen.py`, SAM 3's encoder on 10 images:
fp32 5.97 s median, 4.50 GB resident, 6.44 peak; loaded straight into bf16, 5.68 s, 2.49 GB resident, **3.28 peak**.
Gate: VisionBench `speed_q3_sam3_bf16.py` (rules in its docstring, committed before the run).

**Q3 result (2026-12-16, Opus 5.5): shipped.** VisionBench `speed_q3_sam3_bf16.py` -> `results/speed_q3_sam3_bf16.json`
(one implementation fix to the gate script before the scored run: the encode-cache key is taken from the float32
pixels, as numpy has no bf16; rules unchanged). Parity: today's fp32 reproduces the cache `replacement_gate2.py` scored,
40/40.

| Check (rule) | fp32 (shipped) | bf16 | Bar |
| --- | --- | --- | --- |
| detect recall, COCO + p11, confirm half (2) | 76.4% | 76.1% (-0.3, CI -0.8 to +0.3) | >= -1.0, CI low > -2.0 |
| p11 absent boxed (2) | 9.0% | 9.0% | <= +1.0 |
| COCO absent boxed (2) | 0.0% | 0.0% | <= +1.0 |
| boxed or not, same answer | | 643 / 647 queries | reported |
| P2 zero decision, round 40 (3) | | 1 flip of 174 (an absent look-alike, worst case 1 item) | <= 5 flips, <= 1 item |

Shipped in `sam3.py` on CPU (other devices keep float32); source against the gate's bf16 rows 40/40 identical.
`model_memory.py`: peak 3.27 GB, after load 2.05 GB, so `MODEL_MEMORY_GB` 7.3 -> 3.8 and `MODEL_RESIDENT_GB` 3.8 ->
2.4 (each with the cached encoding, now bf16). Not re-run, named as such: `caption(verify_objects)`'s coco_chair3 confirm
and Q2-F's round 39 (both use the same 0.125 floor rule 2 measured). With LFM2.5 ONNX (8.7) and SAM 3 (3.8) now ~12.5 GB
of peaks together, the pair that caused most of B0's reloads fits beside each other on a 15 GB-free machine.

**Q4 result (2026-12-16, Opus 5.5).** VisionBench `speed_q4_threads.py` (rules fixed before the run), one fresh process per
(model, threads), M2's calls, 18 run first and last as a drift check. Every reply was byte-identical at every count, so
this was an equivalence change throughout.

| Model | 12 | 16 | 20 | 24 | 18 again |
| --- | --- | --- | --- | --- | --- |
| LFM2.5-VL ONNX (40 calls, 18 = 6.40 s) | x0.998 | x1.00 | x1.00 | x1.00 | x1.00 |
| LFM3-VL ONNX (20 calls, 18 = 4.60 s) | **x0.928** | x0.985 | x1.029 | x1.104 | x0.993 |

- **Shipped:** `LFM3_ONNX_THREADS` 18 -> 12 (7% faster, past the 5% bar; source re-run 20/20 identical, 4.25 s median).
- **For the user:** LFM2.5-VL ONNX is flat from 12 to 24 threads (its q8 decode is bound by memory bandwidth, not
  cores; checked that the setting does reach its sessions). 12 instead of 18 would cost nothing measured and leave six
  more threads to a second client on the shared server, but it is not 5% faster, so by the rules it is the user's call.
- **User's decisions (2026-12-16):** LFM2.5 at 12 threads shipped (`CAPTION_ONNX_THREADS` 18 -> 12). M2's `no_arena`
  declined (slower, no lower peak). S4's saved graph declined (at most ~1.9 s of a 12 s reload for ~4 GB on C:).
  Seeding Moondream2: re-score on existing sets (below).

**Seeding Moondream2 (2026-12-16, Opus 5.5).** VisionBench `speed_seed_moondream.py` (rules `37db2c6`, fixed before the
run): `torch.manual_seed(0)` before each image's `query` against shipped (fresh entropy), both arms on every photo.

| Question | Set | Unseeded | Seeded | Paired diff (CI) |
| --- | --- | --- | --- | --- |
| subject box IoU >= 0.5 | K1 + box2, 224 with a subject | 83.9% | 83.9% | 0.0 (0.0 to 0.0); same name 99.6% |
| busy, balanced accuracy | the user's 77 calls | 75.2% | 75.2% | 0.0 (0.0 to 0.0) |
| critique token F1 | 150 reference critiques | 18.1 | 18.2 | +0.1 (-0.1 to +0.4); contradictions 6.0 vs 6.7% |

Repeat on 20 photos: seeded 20/20 on all three questions; unseeded 20/20 subject and busy, 15/20 critique. Speed
level. All four rules passed; shipped as `MOONDREAM_SEED` in `Moondream.query` (per image). Source parity:
`speed_seed_moondream_src_parity.py`, 60/60 replies identical (20 photos x 3 questions). Not measured: Moondream2's fallback uses (`query_image` and the
count estimate when LFM2.5 cannot load).

## Not in this plan

- **GPU inference.** The laptop's RTX 5060 is out: CUDA phases crashed it (I/O MMU bugcheck), and the server is CPU by
  default for everyone who downloads it. Revisit only on the user's word, guarded as C4-4 was.
- **Replacing a model for speed alone**, Grounding DINO and PP-OCRv6 included: they wait for accuracy-led replacement.
- **Shrinking LFM2.5-VL ONNX's vision encoder to fp16 or q8.** Only the fp32 encoder is in the local cache (whether the
  repo offers others at the pinned revision is unchecked); any lower precision would move every LFM2.5 output (caption, `query_image`, `lfm_read`, `lfm_check`) at once. Add
  it later only if Stage 0 shows the encoder is the bottleneck.
- **Lowering `--memory-mode` timeouts** or other per-user settings: they trade memory for reloads on purpose.

## Decisions (the user, 2026-12-15)

1. **Ship bar:** 5% faster or 0.5 GB smaller. A change under it is brought to the user with its figures, not decided
   by the session.
2. **Order:** no preference. The plan's order stands (Stage 1 before Stage 2), and B0 may reorder steps by the size
   of the gain it shows; a reorder is stated when it happens.
3. **Stage 2 is in, with no new images:** Q1-Q4 are scored only against existing sets and labels (see Rules).

## Record

| Step | Kind | Status | Script | Result |
| --- | --- | --- | --- | --- |
| B0 | measure | done 2026-12-15 | `speed_b0_baseline.py` | hook 293/294 identical (the one: Moondream2's unseeded critique); reloads ~half of a warm count; LFM2.5 most model time |
| B1 | measure | done 2026-12-15 | `speed_b1_reloads.py` | thrash mostly Q2-F's gate; real use 48 reloads / 421 s on 5 days, count's 3 models; M2 moved before M1 |
| M1 | equivalence | dropped 2026-12-16 | `speed_m1_sim.py` | simulated: no policy cuts reloads 20% at 13-15 GB free; most worse |
| M2 | equivalence | done 2026-12-16 | `speed_m2_ort_memory.py` | LFM3 memory patterns off: peak 5.4 -> 4.5 GB, resident 4.7 -> 4.0, identical, x0.99 (shipped); `no_arena` slower, to the user; `no_prepack` ~30x slower |
| S3 | equivalence | done 2026-12-16 | `speed_s3_lfm_encode_cache.py` | 100/100 identical; repeat asks 4.10 -> 2.37 s (x0.59) (shipped) |
| S4 | equivalence | probed 2026-12-16 | `speed_s4_load_probe.py` | at most ~1.9 s off a 12 s LFM2.5 reload, costs ~4 GB on C:; to the user |
| S5 | screen | failed 2026-12-16 | `speed_s5_caption_overlap.py` | caption threaded x0.96 (needs 0.90); count not overlappable |
| Q1 | gated | settled earlier | `deep_onnx.py` (2026-10-23) | ONNX `deep` lost 2.5-3.8 points on tune in every variant; not re-run |
| Q2 | gated | screen failed 2026-12-16 | `speed_q2_moondream_bf16_screen.py` | bf16 no faster, no smaller |
| Q3 | screen, then gated | done 2026-12-16 | `speed_q3_sam3_bf16.py` | bf16 on CPU: peak 6.4 -> 3.3 GB, recall -0.3 (CI -0.8 to +0.3), absent boxed same, P2 1 flip (shipped) |
| Q4 | sweep | done 2026-12-16 | `speed_q4_threads.py` | LFM3 18 -> 12 threads, x0.93, identical (shipped); LFM2.5 flat 12-24, 12 shipped (user) |
| Seed | re-score | done 2026-12-16 | `speed_seed_moondream.py` | seeded repeats 20/20; subject, busy level, critique F1 +0.1 (shipped) |
