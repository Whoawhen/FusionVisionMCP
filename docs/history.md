# FusionVisionMCP: the measured history behind CLAUDE.md

Moved verbatim from `CLAUDE.md` on 2026-11-03, so the file every session loads holds only what ships and the rules
that hold it ("Tools: what ships and the rules that hold it"). This is the record behind those rules: which gate
measured what, the figures, and what was tried and failed. Add to it when a tool changes, and keep CLAUDE.md's
summary in step. `benchmarks/` citations point at VisionBench now.

## `ocr` is PP-OCRv6 English, and it returns nothing rather than inventing text

`ocr` runs **PaddleOCR's PP-OCRv6 English models through RapidOCR** on ONNX Runtime (`ppocr_engine.py`, no
torch). It replaced EasyOCR on 2026-09-29, which had replaced Florence-2's `<OCR>` head before that. Measured
on VisionBench's 200-photo TextVQA set before shipping (`VisionBench/benchmarks/ocr_param_sweep.py`, results in
`benchmarks/results/ocr_engine_*.json`): answer-text recall 37.5% → **53.0%** end to end through the server,
58.6% vs 40.3% on text questions without column splitting. It also reads the invoice fixture exactly, where
EasyOCR produced `812.50` for $12.50 and `S11.00` for $11.00.

**2026-10-03: 58.5%, from the detector, not the recognizer.** Column zoning and the sideways re-read (see the
layout section) took TextVQA recall from 53.0% to 55.0%. Then `VisionBench/benchmarks/ppocr_det_sweep.py` swept
PP-OCR's *detector*, never tuned before, through the server's own `ocr_pages` with three controls: rendered pages
(exact lines), the 100 held-out sourced images by line, and the text-free fixtures. Lowering `Det.box_thresh`
(`OCR_DET_BOX_THRESHOLD`) from RapidOCR's document-tuned 0.5 climbs smoothly to a plateau — 55.0 → 57.0 (0.45) →
**58.5 (0.4)** → 58.0 (0.35, 0.3) — with every control held (rendered 97.5%, held-out lines 75.6 → 76.2%,
text-free empty). Rejected: a larger detector side length, `thresh` 0.2, `unclip` 2.0 and a 1.5x upscale gained
less or lost lines. The PP-OCRv5 server detector reads photos best (61%) but drops rendered pages to 87%; routing
it to photos only reached 62% while losing on the held-out images and rendered pages and doubling photo latency,
so it is a trade, not a gain, and was not shipped.

**2026-10-30: every page is read a second time, sharpened (blur plan B2-B5).** `analysis._sharpened_extra`: after
the normal reading, PP-OCRv6 reads the whole page after a PIL unsharp mask (`OCR_SHARPEN_RADIUS` 1.5, `_PERCENT`
220, threshold 0) and appends, sorted top then left, the spans whose lower-case alphanumerics number 3+
(`OCR_SHARPEN_MIN_CHARS`) and are not inside the first reading's. VisionBench `ocr_blur_b2.py` screened 12 arms
(loose detector, larger detector input, unsharp masks, CLAHE, upscale, Richardson-Lucy; only unsharp gained on both
blur sets); all four finalists failed the text-free check on lone letters ("A", "7", "03"), so `ocr_blur_b2b.py`
added the 3-character rule (written after seeing that) and skipped "text-free" photos the shipped OCR reads at full
size. `ocr_blur_b4.py`, scored once on held-out images: real-blur pool (rounds 25 v2 + 25b, 89 images) 47.9 ->
51.9% of key phrases (+4.0, CI 2.1 to 6.2; motion +9.1, defocus +3.6, heavy / compression / low-res 0), p11_blur
37.0 -> 45.1%, sharp lines 79.5 -> 80.5% and phrases 73.0 -> 74.8%, TextVQA 57.4 level, no text-free photo newly
non-empty (34 photos at sharp, G2 and G3; 7 excluded as read sharp), median 1.3 -> 2.7 s per photo. Server parity 20
of 20. Frontier on the same confirm images: Opus 5.5 96.2%, Sonnet 5.5 84.4%. **`caption`'s text line and
`query_image`'s OCR context pass `sharpened=False`**: the pass changes the text on ~60% of sharp photos and their
gates measured the first reading; using it there needs its own gate. EasyOCR (non-English) has no second pass
(`sharpened_pass` is PP-OCRv6's). A B2 harness bug worth knowing: replacement_gate1 gives p11_blur, p11_text and
lines items one id, so a cache keyed on id scored B2's sharp controls on blurred reads; B4 keys them per set.

**2026-10-30 (later): LFM2.5-VL transcribes every page with text (`lfm_read`, default on; `analysis._lfm_extra`).**
After the sharpened pass, if the page's reading is non-empty, `app.answerer` (the default caption's ONNX LFM2.5-VL-3B)
gets `OCR_LFM_PROMPT` (VQA_SEED, 512 tokens); each reply line not matching `OCR_LFM_NO_TEXT`, with 3+ alphanumerics
(`OCR_LFM_MIN_CHARS`) and not inside the reading's, is appended in reply order as `{text, confidence: None, box: None,
source: "lfm"}`. Preprocessing had plateaued (B2's twelve arms, heavy blur +0) and PP-OCR's CTC recognizer has no
language context. VisionBench `ocr_blur_lfm_screen.py` (tune, rules fixed first): ONNX and bf16 4-tile LFM tied at
+11.1 with `append_if_text`; plain append (LFM also on pages read empty) added text to 4-5 text-free images, which
is why an empty page is never sent. `ocr_blur_lfm_confirm.py` (controls, then the pool confirm, scored once): real-blur
pool 51.9 -> 62.2% (+10.3, CI 6.7 to 14.3; heavy +8.3, defocus +12.3, low-res +8.3, motion +2.3, compression/mixed 0),
p11_blur +7.1 (CI 4.9 to 9.7), TextVQA 57.4 -> 68.5%, lines 80.5 -> 83.1%, p11_text 74.8 -> 78.3%, no text-free image
newly non-empty; median per TextVQA photo 2.66 -> 7.6 s, failing the plan's 5 s limit, which made it opt-in only under
the rules; **the user chose it as the default**. Parity (`scratch/lfm_ocr_parity.py`): 680 of 680 cached decisions,
live replies 8 of 8. `caption`'s text line and `query_image`'s OCR context pass `lfm_read=False` (their gates; a gate
for them is the obvious next test, given TextVQA +11). Skipped without an answerer, on LFM load failure and on EasyOCR.

Four things about that swap are load-bearing:

- **No EasyOCR setting would have closed the gap.** Magnification (1.5x, 2x), beam-search decoding and turning
  off column splitting were all swept first: none beat EasyOCR's defaults on photos, and beam search dropped a
  third of a paragraph's words. The limit was the recognition model.
- **The recognizer must be the English one.** RapidOCR's default PP-OCRv4 model is Chinese/English and drops
  the spaces between English words ("Thisisasinglewideparagraph"). `ppocr_engine.py` pins `LangRec.EN` +
  `PP-OCRv6`; v4/v5 English are not valid combinations in rapidocr 3.9.
- **The 0.75 confidence floor (`OCR_MIN_CONFIDENCE`) is what keeps a text-free image empty.** Unfiltered,
  PP-OCRv6 read "S" (0.52) on `tests/sample.jpg` and "0" (0.57) on a shapes fixture, and garbled the last line
  of `layout_small_text_paragraph.png` at 0.70. Recall is flat from no floor to 0.70 and loses one item at 0.80.
  With the floor that last line is *missing* rather than garbled — the right failure, but still a gap.
- **EasyOCR is still installed, for two reasons.** `query_image(structured_analysis=true)` flags spans below
  0.20 as likely generated gibberish, and that threshold is calibrated to EasyOCR's scores (PP-OCRv6 gave real
  garbage 0.70), so it stays on `AppContext.ocr_specialist`. And the PP-OCRv6 recognizer is English-only, so
  any non-English `--ocr-languages` routes `ocr` back to EasyOCR (`AppContext.ocr_engine` is then the same proxy).

easyocr needs `opencv-python-headless` and rapidocr needs `opencv-python`; both install `cv2`, so
`[tool.uv] override-dependencies` drops `opencv-python`. Keep that override if either dependency moves.

`detail=true` returns `{text, text_regions}` per page, each region carrying `{text, confidence, box}` in page
coordinates. Because of the floor, low-confidence spans never reach it, so `detail` is not a gibberish detector.

**An image with no text returns empty, and that is correct.** This is worth stating because the repo's own test
suite asserted the opposite for four tests: they ran against `tests/sample.jpg` (a paper flower, no text at all)
and asserted `len(text) > 0`. That passed only because Florence-2's OCR head emitted *something* for a text-free
image — the assertions were pinning a hallucination. The `ocr` engine returns 0 regions there. `tests/test_server.py::test_ocr_textless_image_returns_no_text` now pins the
correct behaviour. Do not "fix" an empty OCR result by routing to a VLM; an empty result is an answer.

**`caption` describes text, it does not transcribe it.** Tested live on this repo's own banner (2026-08-25):
`caption` rendered the logo "FusionVisionMCP" as "FusionVisionMP" mid-sentence, while the OCR path read it
exactly right. A caption quoting a name, brand or label is not evidence of what it says — confirm it with `ocr`.
This is stated in `caption`'s MCP description, since a calling agent reads that at tool-selection time and not
this file. `caption(verify_text=true)` still uses Florence-2's `<OCR_WITH_REGION>` head for that cross-check —
the one remaining place Florence-2 reads text.

**2026-10-10: the caption now carries the `ocr` engine's text (`read_text`, on by default).** The captioners
paraphrase text and cannot read most of it, so `caption` runs `ocr_pages` and ends the caption with
`Visible text: "..."` (verbatim, reading order, ` / ` between lines, 400 words at most since 2026-10-24 (160 from 2026-10-20), with
repeated and single-character lines dropped and a cut marked; `CAPTION_TEXT_WORDS`). A
text-free image gets no line, so its caption is unchanged. On VisionBench's 280 held-out images (variants fixed
before running, `caption_text_grounding.py`): default 53.3% -> 60.9% of key facts, `deep` 61.5% -> 66.3%, no image
worse, and none of the absent objects named came from the text. The line is appended *after* any `verify_text`
work, so `verify_text` checks only the prose's own quotes. Two things lost on the tune
split and were not shipped: asking Moondream2 for the image type first (-9.2 points; its answers are a third the
length of its long caption) and a language tag on the text (no recall gain, about 1 in 4 tags wrong).

**2026-10-18: the line holds 80 words, not 40.** On phase 11 every key phrase the line dropped was cut by the cap,
but the tune split could not decide it (its keyword groups are mostly not image text). VisionBench round 18 did: 136
fresh text-heavy images (screenshots, documents, charts, game UI, signage; the Gemini worker's key phrases, 105 of 105
right in the user's spot-check), rule fixed before they existed (`caption_text_cap_r18.py`). Key phrases 46.8 -> 57.5%
at 80 words (+10.7, CI 8.4 to 13.1), `deep` 53.9 -> 63.6%, no image worse, no absent object named; 60 words gave
about half that. The server's own line matched the rebuilt one on 272 of 272 captions. COCO CHAIR was unchanged (only
2 of 300 photos have more than 40 words) and on round 11 the 80-word line added no absent object
(`caption_text_cap_guards.py`). Putting titles and large lines first gained nothing (+0.4, CI -1.4 to 2.2). OCR alone
finds 76% of round 18's phrases, so text is still left out of the caption on dense images.

**2026-10-24: the line holds 400 words.** Re-measured with the LFM ONNX default's prose (VisionBench
`caption_text_cap_lfm.py`, caps and rule fixed before the run; round 20 reused, as no fresh text-heavy set exists): key
phrases 62.5% at 160 -> 65.7 (240) -> 67.2 (320, +4.7, CI 3.1 to 6.7) -> 68.5% uncapped (+6.0, CI 4.0 to 8.5), all
qualifying (round 20's absent objects and COCO CHAIR unchanged). The rule recommended uncapped (320 reached 78% of its
gain, under the 80% bar); the user chose 400 (67.8%, +5.3; computed after the run), because uncapped lines reached
1,021 words on round 20 and 1,985 on round 21. The median line is ~117 words on text-heavy pages and 10 on a general mix;
400 cuts 7% of text-heavy pages. `query_image`'s OCR context (`VQA_OCR_WORDS`) stays 160, as gated.

**2026-10-20: the line is cleaned, holds 160 words, and says when it is cut (C4-7).** `visible_text_line` drops a line
that, lower-cased with punctuation as spaces, is under 2 characters or repeats an earlier one, caps at 160 words, and
a cut line ends `…" (N more words not shown; ocr returns the full text).` Lines the prose already contains are
*kept*: the quoted line is the verified text and the prose is not. Decided on VisionBench round 20 (150 fresh
text-heavy images, 30 per kind; 144 of 144 key phrases right in the user's spot-check), rule fixed before the
images existed (`Future_Ideas/archive/c4_7_text_line_design.md`, `caption_text_line_r20.py`): key phrases 48.1 -> 60.0%
(+11.9, CI 9.1 to 14.9), `deep` 54.3 -> 63.0% (+8.8, CI 6.4 to 11.2), no image worse, absent objects named
unchanged; the marker shows on 56 of 150. Most of it is the length (raw 160 words: +10.8; cleaning at 80: +2.4).
COCO CHAIR exactly unchanged in both slots and round 11 gained no absent object (`caption_text_line_r20_guards.py`).
The server's line equals the measured candidate on 150 of 150 round 20 pages and 535 of 535 cached guard texts.
Uncapped, the cleaned line would reach 67.4% (lines up to ~400 words), so dense pages still lose text.

**2026-10-15: `caption(region=[x1, y1, x2, y2])` captions one part of the image.** The caller points; the tool
crops (`images.crop_region`: the box widened 15% each side, at least 32 px, clipped), so the region gets the
captioner's whole input resolution. VisionBench gate R (`region_inspect_gate.py`): the Gemini worker drew, for 1,055
phase 11 questions, where it would look **without seeing the answer** (round 15; the user found 3 of 40 boxes wrong).
The caption of the crop named the answer 80.3% of the time against 67.8% for the whole image (+12.5, CI 8.3 to 16.9;
528 colour, text and object questions); the server reproduces the gate's crop captions 8 of 8. The same crop was
**not** shipped on `ocr` (71.6 -> 54.5%: tight crops cut words at the edge, and 51 of 341 read nothing) or
`query_image` (79.0 -> 80.3%, CI -1.0 to +3.7). Changing the pad means re-running the gate on fresh questions.

**2026-10-12: `deep` stops when Moondream2 loops.** Its long caption is sampled (temperature 0.5, top_p 0.3) and
on ~7% of images ends in a loop ("effects, effects, ...", hundreds of "Í", a list of languages cycling) up to the
768-token cap. `Moondream.caption` now streams and stops once 16 consecutive 8-word spans repeat earlier text
(`repetition.py`, `LOOP_NGRAM`/`LOOP_RUN`), cutting the repeats off. Replayed on cached tune captions it cost 0.2
points (one group, hit only inside a loop). On 18 tune images that had looped, timed in one session against the
unstopped call: median 57.3 -> 40.7 s, 9 loops -> 0. Greedy decoding was tried first (VisionBench `caption_c4_0.py`)
and is *not* shipped: a tie on recall and speed, but it failed the loop guard fixed before the run. Seconds measured
in different sessions are not comparable here: the same captioner measured 39.3 s one day and 32.1 s the next.

**2026-10-21: Moondream2's decode step reads only the filled KV cache (plan step 1C-a).** The pinned code hands
SDPA all 2,048 cache slots and a boolean mask on every generated token; `moondream.sliced_decode_attn` (installed
into the remote `text` module, pinned revision only) slices keys, values *and the mask* to `:pos+1`. VisionBench
`caption_1c_a.py`, 20 tune images, greedy, arms alternated: **20 of 20 captions token-identical**, median caption
14.8 -> 10.3 s, 0.077 -> 0.055 s per token. **Keep the mask.** Dropping it as well (the plan's first form) was faster
(-7.2 s) but changed all 20 captions: CPU SDPA then takes another kernel with different bf16 rounding, 5 of the 20
diverging where the top two tokens were 0.5-2.5 logits apart. The unpatched path repeats exactly, so it is the kernel.

**2026-10-21: Florence-2 runs in bfloat16 on CPU, for every consumer (plan steps 1A and 1A-g).** Caption
(`caption_1a.py`): median 9.4 -> 6.6 s paired, tune keywords 62.9 -> 63.5%, COCO CHAIR-i 12.2 -> 12.1%, CHAIR-s
23.3 -> 22.3%; the captions are different text of the same quality (158 of 300 COCO unchanged). Every other consumer
replayed its own measurement fp32 vs bf16 (`florence_bf16_global.py`): flat-image counts 46.6 -> 46.6% and all 8
fixture controls, `critique_composition`'s subject box 84.4 -> 85.4%, dense box recall 74.1 -> 74.1%, flat detection
recall 40.5 -> 40.5%, `<OCR_WITH_REGION>` lines 58.4 -> 58.3% with the banner exact. The transformers-5 parity
figures above were fp32; anything re-measured against them now has to be re-measured in bf16.

**2026-10-22 (later): `deep` is LFM2.5-VL-3B now, not Moondream2 (caption plan Track 4).** `lfm.LfmCaptioner`
(`AppContext.deep_captioner`, lazy and idle-released, ~6.4 GB bf16) runs Liquid AI's LFM2.5-VL-3B at revision
`35a118d`, bf16, prompt "Describe this image in detail.", the card's decoding, and `max_tiles` 4. VisionBench
`caption_track4.py`, rules fixed before each run: four non-Chinese candidates screened (Gemma 4 E2B and Granite Vision
4.1 failed time or memory, LFM2.5-VL-1.6B too terse even with a fuller prompt); at the card's 10 tiles the 3B took
46.8 s on tune, over the 45 s cap, so a 4-tile variant was fixed before running and went through confirm and CHAIR.
Confirm (280 images) vs Moondream2's long caption: keyword recall 69.0 -> 74.8% (+5.7, CI 3.4 to 8.0), matched length
+8.0 (CI 5.8 to 10.3), median 34.7 s (p90 49.8 s), absent objects 3 vs 3; ahead on eight of nine kinds (signage -1.8).
COCO CHAIR-i 17.1 -> 16.5%, CHAIR-s 30.3 -> 31.0%. The wrapper reproduced the gate's captions on 8 of 8 confirm images
(VisionBench `lfm_wrapper_parity.py`, same seeds). **Not the default captioner:** even cut to Florence-2's length its
CHAIR is 14.1% / 25.0% against Florence-2's 12.1% / 22.3%, and it is 5x slower. Moondream2 stays for `query_image`
and `critique_composition`; whether LFM can take those over (which would also drop Moondream's ~7.5 GB fp32, its
remote-code pin and `pyvips`) is untested. Weights are under the LFM Open License v1.0 (commercial use only below
$10M annual revenue), downloaded on first use, not redistributed.

**2026-10-23: the default caption is LFM2.5-VL-3B on ONNX Runtime, not Florence-2.** `lfm_onnx.LfmOnnxCaptioner`
(`AppContext.captioner`, lazy and idle-released; `--caption-model florence2` or a failed load falls back to Florence-2)
runs Liquid AI's transformers.js export at `020f931` on CPU: fp32 vision encoder and embeddings, q8 decoder, one image
of at most 256 tokens, "Describe only what is clearly visible in this image.", the card's decoding seeded with
`CAPTION_SEED`. The export has no generation loop, so the wrapper is one. VisionBench, rules fixed before each run:
`caption_default_lfm.py` (Q8 GGUF on llama-server: screen, then confirm on 280 + a fresh COCO set `coco_chair2`),
`caption_default_prompt.py` (fuller prompts won tune and tied on confirm), `lfm_onnx.py` (the shipped runtime):
confirm 64.8 -> **71.0%** vs Florence-2-large bf16 (+6.2, CI 4.0 to 8.5; matched +9.1), CHAIR-i 13.3 -> 12.4%, CHAIR-s
27.7 -> 23.0%, median caption 11.4 s / with the text line 14.1 s against the 15 s gate, ~8.3 GB. The wrapper reproduced
the gate's captions on 8 of 8 (`lfm_onnx_wrapper_parity.py`). Four tiles took 20 s; the base prompt ("Describe this
image in detail.") named more but failed CHAIR (16.7 / 31.7%). Florence-2 still backs `verify_text`, dense captions,
flat-image detection and counting, the composition subject box and `process`.

**2026-10-24: `query_image` answers with the same LFM2.5-VL-3B ONNX model, not Moondream2.** `analysis.vqa_answers`
(`AppContext.answerer`, the default caption's proxy, so one loaded copy serves both; `--vqa-model moondream` or a failed
load falls back to Moondream2) sends the question verbatim, except that a question matching `VQA_TEXT_QUESTION` gets the
`ocr` reading in front (`lfm_vqa_prompt`, at most 160 words) and "answer that there is none" after; the card's decoding,
`VQA_SEED`, 128 tokens. VisionBench, rules fixed before each run: `vqa_premise.py` screened arms on phase 11 (`ocr_text`
82.4 vs Moondream2 78.8; tiles did not replace it), then `vqa_round23.py` confirmed on round 23 (892 fresh questions on
223 round 21 images, a third false-premise; the user's spot-check 60 of 60 right): **78.5 vs 66.5%** (+12.0), premise
66.4 vs 32.3% (no-text 65.7 vs 13.3), no question type worse (yes/no +0.6 the smallest), median 4.9 vs 9.8 s per answer,
0 errors. The server reproduced the gate's prompts and answers 8 of 8 (`lfm_onnx_vqa_parity.py`). `batch_analyze_images`'
`query` uses the same path. **Moondream2 stays loaded for** `critique_composition`'s busy-background and subject-naming
questions; each needs its own gate before Moondream2 (~7.5 GB fp32, its remote-code pin, `pyvips`) can go.
`count_objects`' `estimates.vqa` moved to LFM on 2026-10-29 (`analysis.vqa_count_estimate`, `COUNT_CHECK_COUNT`; VisionBench
`count_gate_vqa_estimate.py`, non-inferiority: 64.1 -> 65.4% exact on 457 seen counts, CI -2.6 to 5.3). `check_consistency`'s control question now goes to LFM too; its rule was re-fitted and measured on 2026-11-02 (below).

**2026-10-24: the default caption starts with `Image type: <x>.`** (`image_type`, default on; `analysis.image_type_lines`,
CLIP ViT-L/14 over `CAPTION_IMAGE_TYPES`, prompts "a/an <type>", ~0.35 s). 106 of the default's 291 misses on the 280
confirm images named the kind of image, and the two prompt rounds that asked for it in the prompt lost on confirm, so it
is a separate line in front of the prose. VisionBench `caption_type_line.py` (rules fixed before each run): CLIP beat an
LFM question on tune (74.5 vs 74.0%, 0.35 vs 4.4 s); round 21 64.6 -> 67.0% (+2.4, CI 1.4 to 3.6; matched +1.1; game UI
+10.4, app/web +6.2, no kind worse); the 280 confirm images 71.3 -> 73.2%. CHAIR unchanged by construction (no type
label names a COCO object; asserted, so `coco_chair3` was not captioned). It agreed with the labelled kind on 69% of
round 21. Parity 20 of 20 (`caption_type_line_parity.py`). Only the LFM default gets it: `deep` is untested (to do), and
`region` and the Florence-2 fallback were not measured. Loads CLIP (~1.7 GB) on caption calls; a CLIP that cannot load
drops the line, never the caption.

**llama-server ran on the GPU without being asked.** The winget llama.cpp build ships Vulkan and defaults to
`--n-gpu-layers auto`: every llama-server timing in the runs above was the RTX 5060 (2.4 s), not CPU (25.6 s). Recall
was unaffected (CPU vs GPU +0.0 on tune). Any llama.cpp run here sets `LLAMA_ARG_N_GPU_LAYERS=0`,
`LLAMA_ARG_DEVICE=none` and `LLAMA_ARG_MMPROJ_OFFLOAD=0` and checks `-v` for "offloaded 0/31 layers"
(`llama_cpu_retime.py`).

**`deep` against the new default adds detail, not accuracy per word:** 74.8 vs 71.0% raw but -1.3 at equal length,
142 vs 94 words. It stayed under a rule fixed before the default's confirm (retire if it gained < 2.0 raw; it gained
3.5, CI 1.6 to 5.4). Against Florence-2 it had been +8.1 at equal length, so its description changed with the default.

**2026-10-22: `deep` tiles text-light pages into 6 crops, not 12 (plan step 1C-b).** (Applies to the Moondream2
fallback only since Track 4 shipped.) `caption(deep=true)` now reads
the page's text first and sets Moondream2's `max_crops` per image for the encode only (`analysis.deep_crops`,
restored afterwards so `query_image` keeps 12): 12 when the `ocr` text has 30+ words, 6 below. VisionBench
`caption_1c_b.py`, both arms greedy: tune recall 71.8 -> 72.3%, COCO CHAIR-i 18.5 -> 18.2%, ~5 s faster. On 140
text-heavy confirm images 6 crops tied (+0.2, CI -1.8 to +2.3) and the rule fixed before that run picked 6 for every
call, but documents dipped on both sets (tune 72.5 -> 67.5%, confirm 79.3 -> 77.2%), so the user kept 12 there. The
first, sampled tune run failed its loop guard (13 -> 15 looping captions); the greedy re-test's paired sign test
did not (p = 0.12, then 0.25).

## `ocr(tables=true)`: tables only where two readers agree (2026-12-17)

Specialists and confidence plan, Wave B/D tables (`Future_Ideas/Handoff_And_Specialists_Plan.md`). img2table passed a
synthetic screen after a waived tilt-correction re-run, then failed real tables on round 43 (R1 26.5%; the user's
review of 8 shape cards left it at most 35.3%). Table Transformer passed Stage 0 (0.21 s a page, 1.15 GB) but drew
tables on 19 of 30 negatives, and no threshold fixed that. Round 44 (fresh: 96 rendered tables, 72 synthetic
negatives, 50 real Commons tables and 40 real negatives labelled blind by Gemini; rules `685eca1`) measured six arms:

| Arm | Rendered right | Real right | Real found | Pages without a table given one |
| --- | --- | --- | --- | --- |
| img2table | 90.6% | 50% | 32% | 6 (all IRS forms) |
| Table Transformer | 79.2% | 50% | 68% | 62 |
| **Both agree (C)** | **89.8%** | **5 of 6** | **12%** | **0** |
| Table Transformer + word check | 79.2% | 46% | 56% | 15 |
| img2table + checked TT | 88.5% | 50% | 72% | 19 |

Confidence marks (D) narrowly failed (high 89.2% vs low 66.2%, gap 23 against 25). The user's review of the 13
disputed real negatives (2 tables, 8 form boxes, 3 none) changed no pass or fail. Only C passed every bar, and the
user shipped it as opt-in, kept open as an idea: no arm reads more than half of real tables' rows and columns.
VisionBench `tables_ship_parity.py`: the in-process port returns the gate's img2table and Table Transformer tables on
all 258 pages and arm C's tables, with identical cell text (2,681 cells), on the 65 that have one.

Round 45 (2026-12-18, fresh, rules `a6aef58`) tried IBM's Heron layout model as the table finder (H1: Heron tables ->
Table Transformer structure; H2: Hybrid-Clean). It found 61-63% of 46 real tables against the shipped agreement's 13%,
but only 46-48% of what it returned was right (bar 80%; the user's ship-if-better floor 70%), so the agreement stays.

## `ocr(tables="aggressive")`: Heron finds, Table Transformer reads (2026-12-18)

After round 45 the user proposed letting the caller decide: `ocr` already returns all the text, so a mode that finds
more tables, honestly labelled, lets the calling model ask for it when the text reads like a table. A post-hoc look at
round 45's cached outputs (VisionBench `tables_round45_single_arms.py`, seen, decided nothing) ruled out img2table
alone: rendered 93.8% right, but on real images it found the same 5 right tables as the agreement plus 10 wrong ones.
Heron's H1 arm was the best measured finder (63.0% of real tables found, 48.3% of returned right, 1 of 108 no-table
pages given one; H2 tied within noise and is more complex; Table Transformer alone put a table on 51 of 108). The user
shipped H1 as `tables="aggressive"`, its figures in the note it returns. Parity on all 250 round 45 pages (126 tables)
identical; 0.29 s a page; Heron 0.9 GB peak.

## `ocr`'s ASCII-artifact map: ℃ is °C (2026-12-23)

CV quality plan 2's step 4 (VisionBench `p3a_cell_loss_diagnosis.py`) looked for why 20 of round 45's shape-right
`aggressive` tables scored wrong. A column splitter would have fixed 7 of their 166 lost cells. But PP-OCRv6's
Chinese-trained English reader returns "°C" as the single character U+2103 (℃), and the scorer's [0-9a-z] filter cut
"24℃" to "24". Re-scoring rounds 44 and 45 with NFKC on both sides (`tables_nfkc_rescore.py`, `19e04a0`; parity with
both published results first) lost no cell in any arm and flipped no verdict, and `aggressive` rendered went 86.5 ->
96.9% on today's reading.

Full NFKC on `ocr`'s own output was not the arm: on ~1,100 cached readings it would also have flattened real
subscripts and superscripts (CO₂ -> CO2, a footnote "$40¹" -> "$401"), fractions, ordinals and ™. The gate
(`ocr_ascii_map_gate.py`, rules `9d192bb`) tried a fixed map instead: ℃ / ℉, full-width ASCII forms, the ideographic
space and Latin ligatures, and nothing else. Its scope was the `ocr` tool only, since `query_image`'s CJK-noise filter
counts full-width forms as noise. The sets were a fresh tables round 49 (round 44's generator, seed 49) and the
key-phrase confirm pages. The build dropped two PDFs before any run (amendment `a721642`): every truth box on them
missed the PDF's text layer.

| Fresh round 49, rendered (94 pages) | Right before | Right with the map | Cells | Lost |
| --- | --- | --- | --- | --- |
| `tables="aggressive"` | 82 of 93 (88.2%) | 91 of 93 (97.8%) | +115 (CI 49 to 192) | 0 |
| `tables=true` | 52 of 59 (88.1%) | 59 of 59 | +85 (CI 26 to 151) | 0 |

Key phrases (249 pages, 1,150 phrases, full `ocr` path with LFM) stayed at 874 either way; 5 pages' text changed. Real
tables (seen round 45) were unchanged: the NFKC gain there came from characters the map leaves alone. The user shipped
it. Parity (`ocr_ascii_map_ship_parity.py`, `f89017e`): the map is identical on every code point, and the shipped path
matched the gate on 40 of 40 pages and on all 5 the map changes.

## `detect_objects(cutouts=true)`: SAM2 masks refined by ViTMatte (2026-12-20)

Track N 1b. The user's 2026-12-15 idea was RGBA cutouts from the masks the server already makes, edges softened by
closed-form matting (pymatting, MIT). The gate (VisionBench `cutout_matting_gate.py`, rules `df902d6` fixed before the
run, result `b828c82`) scored alpha against true mattes: AIM-500 (500 natural images) and alphamatting.com's 27, both
non-commercial, accepted by the user for internal measurement and kept out of git. SAM2 masked each object from the
truth's box; a +/-10 px trimap at 1024 left the edge band to the matting arm. ViTMatte-small was added as a second arm
on the user's go, the no-Chinese rule having become a preference that day.

| AIM-500 (492 scored) | Raw mask | Feather | pymatting | ViTMatte |
| --- | --- | --- | --- | --- |
| SAD | 26.8 | 30.0 | 26.0 | **23.7** |
| SAD inside the band | 12.3 | 15.4 | 11.5 | **9.2** |
| Hard-edge tercile | 9.3 | 14.6 | 9.6 | **7.2** |

ViTMatte passed every rule (-11.8% against the 10% bar, CI of the drop 2.68 to 3.65; below the feather; alphamatting
50.5 -> 36.7; 0.45 s median, 1.81 GB peak in the gate process) and beat pymatting by 8.9%, so the tie rule did not
apply. pymatting cleared all but R1 (-3.2%) and refused 9 of 527 trimaps (no background or no foreground). Half the
error left is SAM2's mask outside the band. The user shipped ViTMatte with the raw mask as the fallback; cutouts are PNGs
in the temp folder, so the tool still hands back paths, not images. Memory: `model_memory.py --one ViTMatte` +0.45 GB
peak on a half-frame mask (table 1.0, as the crop grows with the mask), 0.14 GB held.

## `estimate_depth`: Depth Anything V2 Small relative depth (2026-12-20)

Track N item 4. Stage 0 (VisionBench `depth_stage0.py`, rules `51eea02` before the run, result `46ca9c9`) on DIODE val
(771 photos, 325 indoor and 446 outdoor, FARO laser depth, MIT; neither model trained on it):

| | Pairs ordered right | Indoor | Outdoor | delta1 (aligned) | AbsRel | Median time | Peak |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DPT-Hybrid (Intel) | 89.7% | 93.3% | 87.0% | 0.724 | 0.253 | 0.34 s | 1.27 GB (RSS) |
| Depth Anything V2 Small | 90.3% | 95.8% | 86.3% | 0.744 | 0.252 | 0.26 s | 0.43 GB (RSS) |

Both passed D1-D3. Depth Anything's +0.66 points (CI 0.18 to 1.13) fell short of the 3-point margin the day's
preference rule set for a Chinese-developed model, so Stage 0's rule chose DPT-Hybrid, and the tool was first built on
it (parity 40/40, `ee16bed`). Before it was committed the user switched to Depth Anything V2 Small, overriding the
tie-break for its lead; parity 40/40 again (`a9ffcbe`). Measured as the server budgets memory (`model_memory.py`, peak
commit) the two peak alike (1.20 vs 1.19 GB); Depth Anything holds 0.14 GB between calls against DPT's 0.53. Outdoor
metric depth is weak for both (far scenery); ordering holds. Object-level ordering was not measured.

**Round 47 and the switch to DPT-Hybrid (2026-12-21).** VisionBench `depth_round47_gate.py` (rules `7d46e56`; DPT-Hybrid
added as a comparison arm at the user's request before any label, `56f9080`; result `0e92702`) asked about objects: 128
fresh Commons images proposed by Gemini (49 indoor photos, 54 outdoor, 25 paintings, renders and game screenshots; 2 of
130 too small), 233 pairs labelled blind by Gemini in one session, every box checked against SAM 3 (52 flagged, the user
kept 50 and dropped 2). On 183 clear photo pairs:

| | Box ranking | Indoor | Outdoor | Other images |
| --- | --- | --- | --- | --- |
| Depth Anything V2 Small (shipped, ruled) | 96.2% (92.3 to 98.1) | 98.9% | 93.2% | 94.1% |
| DPT-Hybrid (comparison, not ruled) | 97.3% | 97.9% | 96.6% | 94.1% |

PASS (O1 >= 85% with Wilson lower bound >= 80%, O2 indoor and outdoor >= 80%). Paired Depth Anything minus DPT -1.1
points (CI -4.4 to +1.6; 3 pairs only DA right, 5 only DPT). All 7 Depth Anything misses were outdoor, mostly a thin or
open nearer object whose box median takes in the background. Two ties, so the user switched to DPT-Hybrid under the
preference for a non-Chinese model; parity 40/40 again (`e87a077`). It costs 0.08 s more per image and 0.4 GB more held
between calls. The note now names thin objects; Gemini picked clear pairs, so hard ones remain unmeasured.

## `segment`: SAM2 from a box or three-plus clicks, no name (2026-12-20)

The other half of Track N 1b. VisionBench `prompted_segment_gate.py` (rules `830fb83`, result `f0636fe`) prompted the
shipped SAM2 with the truth's box and with clicks at the truth mask's deepest interior points, on the 281 COCO photos of
the mask-export gate, scoring each mask against the largest instance:

| Prompt | Mean IoU | Small objects | Large objects |
| --- | --- | --- | --- |
| Box | 0.796 | 0.714 | 0.803 |
| One click | 0.602 | 0.536 | 0.588 |
| Three clicks | 0.718 | 0.594 | 0.736 |
| Box + one click | 0.798 | 0.700 | 0.812 |
| Box filled in | 0.616 | | |

Boxes passed (+0.180 over the filled box, CI 0.151 to 0.208); one click failed its 0.65 bar, mostly by picking a part of
a large object; three clicks beat one by +0.116 (CI 0.086 to 0.148). The user shipped `segment` for boxes and for three
or more clicks, the second on a figure read after the verdict. SAM2's predicted IoU tracked the true IoU (Spearman 0.77
box, 0.55 one click, 0.69 three) and is returned as `predicted_iou`. 0.62-0.65 s per prompt. Parity 40/40
(`segment_ship_parity.py`).

## `ocr`'s line classifier is off (2026-12-18)

RapidOCR runs a 180-degree line classifier by default (`Global.use_cls`). Reading table cells for the tables work
showed it turning upright lines over, mostly numbers ("1996" -> "9661"). VisionBench `ocr_cls_screen.py` (seen sets)
advanced it: cells +73 / -1, round 41 key phrases +6 / -2, text-free unchanged. The fresh confirm `ocr_cls_confirm.py`
(rules `112681e`, fixed before the run) passed all three rules:

| Set | Phrases | Gained / lost with it off |
| --- | --- | --- |
| Round 45 table cells (96 rendered, 46 real) | 5,109 | +40 / -1 (30 digit phrases; CI of the per-page net [23, 59]) |
| Key phrases, `p11_text` + `pool_confirm` (249 pages) | 1,150 | +8 / -7 |
| Text-free (114 images) | - | 14 non-empty either way |

Median 4.41 s a page with it, 3.33 s without (sharpened reading included, `lfm_read` off). The user shipped it:
`engine_params` sets `Global.use_cls: False`; `ocr_cls_ship_parity.py` read 60 of the confirm's pages identically.
The engine is shared, so `caption`'s `Visible text` line, `query_image`'s OCR context and `tables=true`'s cells change
with it; none of those was gated on its own. Text that really is upside down now reads backwards.

## `query_image` Track 1 fixes (2026-10-31)

Five bug fixes from `Future_Ideas/Query_Image_Improvement_Plan.md`, checked by unit tests rather than a benchmark gate;
no default prompt and no healthy `query_image(src, question)` answer changed.

- `vqa_answers` falls back to Moondream2 on `MemoryError` (a refused load) as well as `OSError`/`ImportError`.
- With `check_consistency=true` the answer and the control question share one `ocr` reading
  (`analysis.text_question_readings`, `ocr_readings=`); the prompts are byte-identical. `_vqa_cross_check`'s own `ocr`
  stays the full reading, as a second opinion.
- `question.py` count nouns: fillers match whole words (`" in"` no longer cuts "inside", `" do"` no longer cuts "dogs"),
  finite verbs end the noun ("vases stand on" -> "vases"), and a leading "image"/"photo" stays when a noun follows
  ("image panels"). 2026-11-01: a verb that is also a noun ("cross", "form", "rest", ...) ends it only before a
  preposition, article, quantifier or the question's end (`_AFTER_VERB`), so "red cross symbols" stays whole.
- The cross-check's count now runs `analysis.count_image`, the same steps as `count_objects` at its defaults
  (`finish_count`: nested boxes, `possibly_more`, `crowd_range`, the LFM presence check), where it was raw Grounding DINO at
  0.15. Its size route detects as `detect_objects` does (SAM 3 on photos). `tests/test_server.py` pins the extreme circle on
  `tests/size_three_circles.png`. VisionBench's `count_lfm_parity.py` and `count_flat_lfm_parity.py` call `lfm_count_check`,
  `lfm_flat_check` and `drop_nested` directly, so they do not exercise `finish_count`.
- `structured_analysis` reuses `_check_anatomy`'s `hand` detection in the defect probe: 7 Grounding DINO passes, not 8, same
  observations and anomalies (`tests/test_inspection.py`).

## `query_image` routes text lookups and checks consistency by question kind (Gate V5, 2026-11-02)

Two changes, both confirmed once on round 29 (917 fresh questions on round 24's images: slice a by Gemini 3.8 Flash,
slice b by Gemini 4 Argon as a phrasing check; the user's check 19 of 20 premises false, 18 of 20 answers right, 3
questions dropped; rules fixed in VisionBench `vqa_gate_v5.py` before the questions existed).

- **Routing and prompt** (`constants.VQA_TEXT_QUESTION`, `VQA_OCR_PREFIX`, `VQA_TEXT_SUFFIX`; Gate V1's pick
  `route_item_suffix_verbatim`, screened on round 23 and phase 11): the regex adds more text words and a second branch,
  a What/Which/Who/Where question (not "what colour") naming a name, number, price, sign, logo, UI element and so on;
  the prompt drops "it may be incomplete or misread", asks for the OCR text's exact spelling, and covers an absent item
  as well as absent text. Round 29: 76.8 -> **80.2%** (+3.4, CI 1.6 to 5.1; 50 gained, 19 lost), premise questions
  59.4 -> 71.2% (`no_object` 46.1 -> 60.9, `no_text` 72.8 -> 81.6), worst type position -2.2 (n 46), slice b +1.9,
  screenshots 62.6 -> 71.7, routed 30 -> 43%, median 6.1 -> 6.4 s per answer with OCR, 0 errors.
- **`check_consistency`'s agreement rule** (`analysis._answers_agree`, `VQA_AGREE_COVER`; VisionBench
  `vqa_consistency_rule.py`, fitted on round 23's real LFM control answers): typed by question -- polar answers by
  polarity, "how many" by number, absent vs present, else half the shorter answer's content words in the longer;
  "none" twice to an open-ended judgment question stays low. On the new routing's round 29 pairs: flagged 12.1%, quiet
  on right 92.5%, catches wrong 30.8%, unflagged accuracy 84.4% (+4.2), error ratio 3.23x, against the old rule's
  36.0 / 66.0 / 44.0 / +2.5 / 1.40x. No signal on `no_object` (0.84x). Ceiling: most wrong answers are repeated by the
  control (on round 23 the control was right on only 28 of 192 wrong primaries).

What did not ship: a Wh-question premise suffix (Gate V2A: `no_object` +11.1 but the model doubted objects that are
there, object -5.5 to -6.3). Parity (VisionBench `vqa_v5_parity.py`): server prompts equal the gate's on 1,834 of
1,834 questions and controls, agreement decisions 1,834 of 1,834, live answers 8 of 8. The old regex, prompt and rule
are frozen in VisionBench `vqa_shipped_20261024.py`, which the earlier gates import so they still measure their own
baseline.

## `query_image` checks presence before an unrouted Wh question -- shipped on the user's decision, not a gate pass (2026-11-02)

**Read this as a failed gate that shipped anyway.** `analysis.presence_checked` / `presence_prompts` (`presence_check`,
default on): a What/Which/Who/Where question that `VQA_TEXT_QUESTION` does not route first gets `VQA_PRESENCE_CHECK`
(8 tokens); when `_polarity` of the reply is "no", it is answered with `VQA_ABSENT_SUFFIX` after it. Control questions
start "Looking", so `check_consistency` never checks them. Gate V6 picked the arm (`A_suffix`) on round 23, phase 11 and
round 29. Gate V7 (VisionBench `vqa_gate_v7.py`, rules fixed before round 30 existed; 780 fresh questions, the user's
spot-check 40 of 40) scored it once:

- Overall 76.0 -> **81.2%** (+5.2, CI 3.5 to 6.8; 43 gained, 3 lost); premise questions 72.3 -> 94.4%; changed
  `no_object` 49.4 -> 97.7% (n 87); slice b +7.5; every image kind up; worst type `object` -2.1; median 6.9 -> 10.6 s
  per changed question; the check said "no" to 88 of 88 changed premise questions and 10 of 184 others; 0 errors.
- **Rule 3 failed:** other changed questions 74.5 -> 72.8% (**-1.7**, limit -1.0). All three losses were the check
  saying "no". The user then looked at them: no train visible in the sketch (the label's red train is doubtful) and
  "oval" fair for a round window, leaving one real loss, a hookah asked about "on the low table", which is not
  there. The check judges the whole question, so a wrong detail on a real object gets a "no".
- **Shipped by the user's choice** on that reading (-0.5 if accepted). That review covered only the 3 losses, not
  the 43 gains, so it is one-sided: quote the gate's -1.7, not -0.5, as the measured figure.

Parity (VisionBench `vqa_v7_parity.py`): the server picks the gate's changed questions on 780 of 780, sends its check
and answer prompts on 272 of 272 (cached check replies replayed), and live answers equal the gate's 8 of 8 (4 through
the "no" path). Changing the check prompt, the suffix or the "no" rule means a fresh round. What would earn a real
pass (plan Track 8): ask about the object alone rather than the whole question, and/or require SAM 3 to find no box
before taking the "no" path.

**Both were screened as a veto on the check's "no" and closed by the user (2026-11-03).** VisionBench
`vqa_presence_veto_screen.py` (rules fixed first; round 23, phase 11, rounds 29 and 30, cached answers, 0 errors, an
object phrase extracted from 234 of 235 "no"s): O (an object-only "Is there a <x>?" overrules the "no" on a "yes"), S
(SAM 3 finds a box), O or S, O and S. O was picked: changed non-premise questions 83.1% (no check 83.1, shipped check
82.5), round 30 alone -0.6 against no check (inside V7's -1.0), but changed `no_object` 94.1 -> 89.6%; pooled -0.1
against the shipped check (CI -0.3 to 0.1). It overruled 29 of the 37 wrong "no"s and 13 of 198 right ones, so it
trades one error for the other rather than adding accuracy, at ~3.8 s more on the "no" path. S did nothing on round
30; O and S failed the premise rule (-5.5). Seen sets, extractor written while looking at them. Not taken to a fresh
round 31: the user chose to keep the shipped check and its -1.7.

## `query_image` cleans and excerpts its OCR context -- shipped on a screen of seen sets, not a gate (2026-11-04)

Gate V8 screen (VisionBench `vqa_gate_v8_screen.py`, rules fixed before any arm answer existed; round 23, phase 11,
rounds 29 and 30, 3,789 questions, 0 errors, seed parity 20/20 so cached answers were the base). Arm **NE** shipped on
the user's decision (P2.0.4: prompt hygiene on routed questions only, quoted as "screened on seen sets, not gated"):
- `analysis.clean_ocr_page` (arm N, +10 / -0): a routed reading under 2 word characters, or a CJK-only reading of 6 or
  fewer characters on a question that does not mention CJK, becomes the empty-page prompt. The single-character
  exception (letter, digit, number, numeral, initial; ASCII only) is kept. `oriental` is not a trigger. **The CJK rule
  applies to PP-OCRv6 English readings only** (P2.0.2 item 7); under `--ocr-languages` the reading came from EasyOCR and
  a short CJK sign is real. It tunes around PP-OCRv6's noise, so re-check it when `ocr` changes engine.
- `analysis.smart_ocr_excerpt` (arm E, +7 / -0): a reading over `VQA_OCR_WORDS` words keeps its first 160 and appends up
  to 2 windows of 6 words before and 18 after question anchors found only past them (`question_anchors`), after
  " / ... / "; 285 of 1,712 routed pages were over 160 words. At or under 160 it is the shipped string byte for byte.
- Pooled 83.93 -> 84.38% (+17, CI 0.24 to 0.66 pts); on the frontier 240 +3 (195 -> 198).
Parity (VisionBench `vqa_v8_src_parity.py`): `lfm_vqa_prompt` equals the screen's NE prompt on 1,712 of 1,712 routed
questions. The regexes, stopwords and window sizes are in `constants.py` (`VQA_OCR_*`, `VQA_ANCHOR_*`). Not shipped: arm
R (routing regex, +13 / -0, fitted to these sets), which goes to round 31 (Gate V9, rules in the plan's P2.0.7).

**Gate V9, round 31 (2026-11-05, VisionBench `vqa_gate_v9.py`, rules fixed before sourcing).** 230 fresh images, 920
questions (Gemini 3.8 Flash slice a, Claude Sonnet 5.5 slice b); the user's spot-check passed the premise floor (20/20)
and dropped 2 ordinary labels, leaving 918. 0 errors.
- **NE confirmed** (rule A): on the 55 questions it changes, +4 / 0 (CI 0.11 to 0.87 pts on the round); 78.5 -> 79.0%.
  Gains: two `no_text` "There is none.", a quoted pet name, an add-on version number. Latency on touched questions
  9.96 -> 10.38 s.
- **R fails** (rule B): 31 touched (27 added routes, 4 removed), +5 / -5, so "gained > lost" fails. Its two
  `no_object` questions both lost (OCR context talked LFM into naming an absent solar panel and slider). Track 11 stops;
  R stays on record as fitted to the seen sets, and `VQA_TEXT_QUESTION` is unchanged.

## `query_image` and `caption` keep the first OCR reading: LFM's transcription did not help them (2026-11-03)

`ocr(lfm_read=true)` appends the lines LFM2.5-VL's transcription adds; `caption`'s text line and `query_image`'s OCR
context pass `lfm_read=False`. Both were checked on 2026-11-03 and both stay that way.

- **`caption`, offline estimate, no gate run.** 155 phase 11 text images with cached LFM prose, readings and
  transcriptions (the server's `_lfm_extra` replayed on cached replies), 786 key phrases: 81.4% shipped, 82.8% with
  the LFM lines (+1.4, CI 0.6 to 2.3), 83.5% with the full `ocr` reading (+2.1, CI 1.0 to 3.2); no image worse. Not
  gated: ~+6 s per caption with text puts the default (~14 s) well over its 15 s budget for two points on a line that
  already finds most phrases. A caller wanting the full text calls `ocr`.
- **`query_image`, screen FAILED** (VisionBench `vqa_ocr_lfm_screen.py`, rules fixed before any answer, e2fbffb):
  the 770 routed questions of rounds 29 and 30, shipped answers reused from Gates V5/V7 at `VQA_SEED`. The answer sat
  inside the 160-word context more often (TextVQA proxy 57.4 -> 68.5%), but answers got slightly worse: pooled 78.4 ->
  77.3% (-1.1, CI -2.3 to 0.0; 6 gained, 15 lost), `text` -0.9, `no_text` -1.0, `no_object` -4.3 (n 47); +4.7 s
  median per routed question. As round 22 suggested, the answering model already reads the text it would be handed.
  No fresh round was built. Re-trying it needs a different idea, not a different cut of the same one.

## `query_image` count and object questions: five ideas screened, none helped (2026-11-04)

The two largest ordinary-question gaps against the frontier model (count -20, object -16 to -20 on 240 round 29
questions). VisionBench `vqa_gap_screen.py` (rules fixed before any answer, b99d174; result ce2c1c7): seen sets, the
arm chosen by wording as the server would (count: `question.classify` COUNT, not text-routed, 279 questions over round
23, phase 11, rounds 29 and 30; object: `presence_checked`, 572 over rounds 29 and 30), against the shipped answers.

- **Count (270 count questions, shipped 78.9%):** listing each one before a total 70.0% (-8.9); `count_objects`' count
  as a hint before the question 78.5% (-0.4, CI -4.1 to 3.3, 12 gained / 13 lost); numbered detector boxes drawn on
  the image, LFM naming which are the thing, 36.3% (-42.6: the detector draws too few boxes and LFM names numbers that
  were never drawn).
- **Object (160 object questions, shipped 76.2%):** Florence-2's dense region labels as context 70.6% (-5.6);
  `deep`'s bf16 4-tile model answering 75.0% (-1.2, CI -6.3 to 3.8; all 572 touched questions level, 23 / 23), at
  19.6 s median.
- The failure sort before it: count misses mostly off by one and on flat images (columns, panels, axes); about a third
  of object misses are synonyms the scorer rejects (chalkboard / blackboard, shears / scissors), most of the rest a
  look-alike (donkey / cow, mule / horse). Neither a context hint nor more resolution moves these: the answering model
  is the limit, and a scorer change would need its own blind review.

## `classify_image` is CLIP zero-shot over the caller's labels (2026-10-16)

`classify_image(src, labels)` puts each label in `CLASSIFY_TEMPLATE` ("a photo of {}") and ranks them with
`Aesthetic.zero_shot` (softmax of `logit_scale` x cosine), on the CLIP ViT-L/14 `score_aesthetics` already loads. Two
VisionBench gates against `query_image` asked the same multiple-choice question (gate Z's `QUESTION`, pick = longest
label in the reply):

- **Gate Z** (`classify_gate.py`, image kinds and COCO objects): 79.9 vs 74.1%, CI 0.0 to +11.7 -- on the boundary,
  not shipped. The template was chosen on its tune half.
- **Gate Z2** (`classify_gate2.py`, rule fixed before the images existed): round 16, 200 Commons images the worker
  sourced (20 species x 4, 20 landmarks x 3, 12 art styles x 5; the build re-verified all 200). **98.5 vs 77.5%,
  CI +15.5 to +27.0**, ships. Styles were the weak set (95 vs 60%); CLIP's 3 misses were Klimt's *The Kiss*,
  de Feure and Vermeer. 0.25 s vs 10 s. Right 197 of 198 at p >= 0.5.

Read Z2 as an upper bound: the images are famous Commons files CLIP may have trained on; gate Z is the everyday-photo
estimate. The server reproduced Z2's pick and probability on 13 of 13 images (the 3 misses included). It is a new tool,
not a gain on an existing one: no scoreboard phase asks a multiple-choice question. Routing `query_image` questions
that list options to it would be the gain on an existing tool, and would need its own gate.

## `critique_composition` is scored on a checklist now: a better subject box and a busy-background hint passed

Phase 7 scores the critique's prose by word overlap with frontier critiques, where even Claude, Gemini and GPT only
reach 29-34% against each other. VisionBench `composition_labels.py` built 150 COCO photos (50 tune / 100 confirm)
labelled with composition facts by the user's Gemini worker, and the user checked the worker blind twice: its subject
boxes (34 good / 4 loose / 0 wrong of 38) and background blur (89.7%) held up; "cut off", "awkward crop" and "busy"
did not. `composition_critique.py` then scored candidates with rules committed before each run (2026-10-11):

- **Shipped: `background: {busy, reliability}`** (`check_background`, default on, ~10 s). Moondream2 asked
  `BUSY_BACKGROUND_QUESTION` agreed with the user's own blind calls 88.1% (balanced) on 25 tune photos and **69.2%
  on 52 held-out** (CI 56.5-81.0), about as often as the worker agreed with the user. The user chose to state it as
  a hedged hint, so the reliability travels in the result.
- **Not shipped: background blur.** A Laplacian sharpness ratio (subject box vs surroundings) scored 77.6% on tune
  but its threshold was fitted on 7 blurred photos and fell to 61.4% held-out (CI 44.8-77.2). Moondream2's yes/no
  says "no" to nearly everything (54%).
- **Shipped after a fresh test: the subject box.** Without a `target_subject`, Moondream2 names the subject
  (`MAIN_SUBJECT_QUESTION`, returned as `subject`) and Florence-2 boxes the name, instead of the largest, most
  central dense region. IoU >= 0.5 against the worker's box: 79.5 vs 64.1% on tune (CI 0.0 to 30.8, short of the
  rule), 82.0 vs 66.3% held-out (CI 6.7 to 25.8), so the user asked for new photos first: on 120 fresh ones
  (`composition_box2`, tool boxes committed before the labels existed; the user found 0 of 40 boxes wrong, 18
  loose) **84.4 vs 75.0%, +9.4, CI 1.0 to 18.8**. The loose labels did not favour it (both methods' boxes match the
  labels' size; it led 20-18 on the good ones and tied 14-14 on the loose). About 10 s more per call. One guard
  was added *after* that test: a named box covering 95%+ of the frame (`_WHOLE_FRAME`) defers to the region pick,
  because a blank image came back as "a plain gray background" boxed edge to edge. On the cached boxes of all
  three sets it never cost a hit and gained two.
- **Untestable here:** subject in focus (3 "no" of 150) and awkward crop (no measurement matched the user's calls).

**Gate K3 (2026-11-02/03): LFM2.5-VL could not take over any of the three Moondream2 questions, and the geometry
words shipped.** Plan: `Future_Ideas/Critique_Composition_Improvement_Plan.md`, Review R5-R8; VisionBench
`composition_{prose,subject,busy}_k3.py`, rules fixed before each run.

- **Prose** (tune, 50): no LFM prompt passed the guards, so confirm was not run. Moondream2 18.5 token F1; LFM with
  the same question 17.6, a structured one (subject, light and mood, one weakness) 17.8 (−0.5 at matched length, CI
  −2.5 to +1.6), the structured one plus detector facts 16.9. Every arm fell below Moondream2 at matched length. A
  fixed boilerplate sentence scores 14.7 on this metric and another photo's reference 9.3, so the usable range is
  narrow.
- **Subject naming** (confirm + box2): LFM's name −7.0 points IoU ≥ 0.5, CI −12.4 to −1.6 (margin −5), though 3.5 s
  against 9.4 s. Picking among grounding boxes instead of the first: −0.5, CI −2.7 to +1.1, so `bboxes[0]` stays.
- **Busy background** (the user's 77 seen calls): LFM 54.7% balanced against 75.2%, saying "busy" on 5% of photos;
  the screen stopped it, so no fresh box2 labels were collected.
- **Shipped: `framing.horizontal`/`vertical`/`size`/`area_share`** (`geometry.placement`), with K1's bins. Vertical
  was scored from K1's cached boxes first: 82.1 / 86.5 / 80.2% on tune / confirm / box2, against horizontal's
  84.6 / 89.9 / 88.5 and size's 64.1 / 82.0 / 76.0.

## Multi-column layouts are handled by geometry, not by asking the model harder

`ocr` reads strictly in raster order, so a document laid out in side-by-side columns (a two-column form, meeting
notes, a resume) gets its fields interleaved: a synthetic two-column fixture (`tests/layout_two_column.png`) came
back as `Attendee: Alice, Location: Room 4B, Attende: Ben, Duration: 45 min, ...` — alternating between two
unrelated columns line by line, with two names mangled in the process (2026-08-25).

**Re-prompting `query_image` to read the columns separately is not a reliable fix.** Four phrasings were tried —
asking for both columns in one call, asking for each column separately, insisting on an exact line count, asking
for a table — and `Deadline: Sept 10` never appeared in *any* of them, matching Moondream2's documented tendency
to paraphrase rather than exhaustively transcribe (see the OCR-routing note above). One phrasing even bled left-
column fields into the right-column answer.

**What ships instead: `layout.find_column_splits`/`reading_blocks` (`src/fusion_vision_mcp/layout.py`), pure
numpy/PIL, no model call.** It sums ink pixels per x-column, finds a vertical strip with near-zero ink density
that's wide enough and far enough from the edges to be a real gutter rather than word-spacing or a margin, and
crops there. `ocr` calls it automatically on every page: each column is OCR'd independently and the results
joined in reading order, so nothing has to reason about layout *and* transcribe exhaustively in the same call.
On the fixture above this recovers all ten fields in the correct order, including the one `query_image` never
produced.

Two details were load-bearing enough to test explicitly, both in `tests/test_layout.py`:

- **A ruled divider line down the middle of a real gutter must not defeat detection.** A thin (≤3px) ink run
  flanked by gutter on both sides is bridged and folded into the gutter, rather than being read as a second,
  narrower column boundary. `tests/layout_two_column_ruled.png` produces the identical split to the unruled
  version.
- **A page heading spans the full width above the columns** and would otherwise mask a real gutter that only
  starts below it — the top 15% of the image is excluded from gutter detection for exactly this reason.

**Negative controls, held before this shipped:** a table (`tests/layout_table.png`) has its own column gaps, but
every row carries ink in most columns, so there's no vertical strip blank across the whole body height — it is
correctly *not* split, and Test 1 in the original comparison (a clean invoice table) already showed both `ocr`
and `query_image` handle a proper table fine without this. A single wrapped paragraph
(`tests/layout_paragraph.png`) and a stray content sliver near the edge are also correctly left unsplit. The
approach generalizes past two columns without new code — `tests/layout_three_column.png` splits twice, at both
gutters.

**v0.7.1 found a second false-positive mode, and it was misdiagnosed at first.** A dense, small (11pt) single
paragraph came back scrambled into out-of-order word fragments, and a "Second Vision Pass" comparison against
Claude's native vision (2026-08-26) filed this as a Florence-2 *legibility* problem at small text scale.
Direct testing disproved that: calling Florence-2's OCR head on the un-upscaled original text, bypassing this
module entirely, reads it correctly. The real cause is the gutter detector above, misfiring on this specific
input: with only two of the paragraph's three lines landing inside the analyzed page body (the heading-exclusion
band at the top absorbs part of the first line), word-gaps in those two lines coincidentally lined up closely
enough to pass the gutter test, producing six spurious splits and slicing the paragraph into fragments as narrow
as 26px. Fixed by counting independent text lines first (`layout._count_line_bands`) and refusing to split when
there are more than one but fewer than three — too few for that kind of coincidental alignment to mean anything
real. Every existing multi-column fixture (five-plus lines) clears this floor easily; `layout_small_text_paragraph.png`
(committed from the exact fixture that exposed the bug) is the regression test.

**2026-10-02: a third mode, found by measuring rather than by a report — the split cut lines in half.** VisionBench
phase 14 renders 60 pages in a browser and takes every line's exact box from the DOM, so a split can be checked
against ground truth. Cropping the whole page height at each gutter cut **105 of 2,754 lines**: titles and intro
paragraphs above the columns, table headings, and on a slide `Bicycles` → `Bicycl` + `es`. Two causes. A gutter's
per-column tolerance scales with page height, so on a sparse page a strip passed it while running through the
rounded edges of letters; and a gutter only has to be blank below the top 15%, while plenty of full-width text
sits lower than that.

`reading_blocks` replaced `split_columns`. It cuts the page into horizontal zones on blank rows: a line with more
than two ink pixels in a gutter's interior is read across the full width, and a run of lines clear of every gutter
is split into columns, provided some column in it has three or more lines. A gutter must also be at least as wide
as the median line is tall (capped at 3% of the width), which stops a 10px word gap on a 1024px dashboard
qualifying. Cut lines went 105 → 3 (two invoice "Total due:" labels whose word gap lines up with a table gap, and
one accented word). Through the server: lines read verbatim 95.4% → 97.3%, character accuracy 98.8% → 99.6%,
regions sitting on a real line 96.4% → 99.3%, non-English verbatim 92.9% → 97.3%; real images unchanged at 75.3%.
Three things were load-bearing, each found by a regression on the rendered set: zone boundaries use *any* ink
(rule lines excepted), since the density floor leaves descenders outside a line and a boundary there cut it;
lines are counted per column, since columns at offset baselines leave no blank row across the page and merge
into one "line"; and the outer 2px of a gutter are not checked, since an opening quote mark's anti-aliasing at a
column's edge made a whole newspaper zone read full width.

**That fix eliminates the scrambling, but does not make Florence-2's OCR head perfect at small text.** Verified
end-to-end through the real MCP server (fresh subprocess, real protocol call, not a direct-Python import) on the
same fixture: the transcription now comes back in the correct order with no interleaving, but it still drops two
words ("font", "pixel"), duplicates one ("wide"), and merges two words across punctuation where a space should be
("scale,independent", "directlycheckable") against the fixture's known-exact source string. That is ordinary
small-text transcription error — a pre-existing, separate limitation of Florence-2's OCR head that this fix was
never intended to solve and does not claim to. Don't read "no longer scrambled" as "verbatim at small scale";
for text this small, a caller that needs the exact wording should still treat the output as approximate rather
than confirmed.

## `detect_objects` runs SAM 3 on photos, which needs transformers 5

**2026-10-12.** VisionBench sprint R (`Future_Ideas/archive/detector_ocr_replacement_plan.md`) replaced Grounding DINO in
`detect_objects` on photographs with SAM 3 (`sam3.py`, `facebook/sam3`, threshold `LOCATE_BOX_THRESHOLD` 0.125).
On the held-out half it found 76.4% of labelled objects against 60.2%, and boxed a plausible-but-absent neighbour
on 9.0% of probes against 65.7%; its boxes are less precise (about a third land on a labelled instance on COCO).
**2026-10-16: that precision is mostly crowded scenes, and the first box is right 71-73% of the time.** VisionBench
gate V (`detect_verify_gate.py`) tried dropping boxes CLIP rejects: precision 25.4 -> 28.7% on confirm but recall -3.4
(CI -5.0 to -1.9), past the -3 limit, so not shipped. `detect_wrong_boxes.py` then sorted the wrong boxes by geometry:
10% of queries hold 64% of them (a COCO apple pile returned 163 boxes for 8 labelled; phase 11 scenes where one lamp
of many was boxed), SAM 3's score does not separate them (more wrong boxes than right ones score >= 0.4), and per
query precision is 48-51%. The highest-scoring box, which comes first, is right 70.9 / 72.9% (tune / confirm), so the
tool description tells callers to trust the first box and treat the rest as candidates.
**2026-10-14: flat images too.** VisionBench gate F (`sam3_flat_gate.py` screen on 63 images, then
`sam3_flat_confirm.py` on 88 fresh ones, rule fixed in `Future_Ideas/archive/sam3_expansion_plan.md` before they existed):
on the confirm set SAM 3 boxed the absent object on 11.4% against Florence-2's 100%, and found 53.8% of labelled
objects against 40.5%; precision 22.4% vs 35.9%, ~29 s vs ~12 s per image, and 21 of 275 queries returned more than
20 boxes. "Flat" is the router's pixel test (under 10 colours per 1,000 pixels, not greyscale with tonal range),
which most JPEG screenshots fail, so the flat path is mostly clip art, logos, vector charts and lossless UI
captures. `detection_policy._flat_locate`; without SAM 3 it falls back to Florence-2. Counting on flat images
keeps Florence-2.

Every other Grounding DINO caller (`count_objects`, `spatial_relations`,
structured analysis's part crops and the defect probe) is unchanged.

**`spatial_relations` stays on Grounding DINO + SAM2: SAM 3 was shipped there and reverted the same day
(2026-10-13).** Gate S (VisionBench `sam3_spatial_gate.py`) tied it on 36 Open Images relations (25 each; SAM 3 12/12
on separate, 6/12 on contact). Round 12, 171 held-object pairs labelled by the worker and blind-checked by the user,
then showed the regression the 12 contact scenes were too few to see (`gd_sam2_held_compare.py`): on 106 held pairs
Grounding DINO + SAM2 agreed on 88, SAM 3 on 54 (+32 points, CI 23 to 42), 37 vs 22 of 39 with one of each object,
equal on separate pairs at a table, and twice as fast. SAM 3 fails both ways: its best-scoring match is a different
instance more often (labelled objects chosen 86 vs 59), and its instance masks stop a few pixels short of a hand.
Picking the closest near-best pair fixed held objects but broke separate scenes (`sam3_held_gate.py`); a 5 px contact
tolerance is waiting on a fresh set (round 12b). SAM 3's box with SAM2's mask (27/36 in gate S) was not shipped:
it removes no model, since SAM2 also backs `count_objects`' silhouette check and Grounding DINO its counts.

Four things are load-bearing:

- **`sam3.py`'s post-processing is what the gates measured**: the processor at 0.05, top 300, the 0.125 floor,
  class-agnostic NMS at IoU 0.5, then Grounding DINO's envelope filter. Change any step and re-run
  `replacement_gate2.py`.
- **SAM 3 does not count.** On the literal-name counting controls it returns no box for "ball", "rod", "shape" or
  "blob" at any threshold, and on real photos it counted worse than Grounding DINO at 0.425.
- **It is gated.** Without accepted access the load raises an `OSError` subclass; `detection_policy._photo_detect`
  then falls back to Grounding DINO at 0.35, and the result's `detector` says which ran.
- **It needs transformers 5**, and the old Moondream2 pin (2025-06-21) does not load there. Its commit `5d6c926`
  ships byte-identical weights, tokenizer and config and only fixes buffer initialisation, so
  `DEFAULT_MOONDREAM_REVISION` pins that commit. Meta's own `sam3` package was tried and not used: it is GPU-first
  (hardcoded CUDA, a module-level triton import, a missing vocabulary file) and its scores differ from the
  transformers port the gates measured.

**What transformers 5 changed, found by checking every model's outputs against 4.57** (VisionBench
`transformers5_equivalence.py`, 40 images, 2026-10-13). Moondream2, SAM2 and DINOv2 matched exactly as they were.
The rest needed fixes, each verified by a rerun:

- **Fast image processors are now the default.** CLIP's embeddings moved by up to 0.13 and Florence-2's captions
  changed. `aesthetic.py`, `florence2.py` and `grounding_dino.py` pass `use_fast=False`, as `dinov2.py` already did.
- **CLIP's `get_*_features` return an output object**, with the embedding in `pooler_output`; `score_aesthetics`
  crashed. `Aesthetic._projected` reads either.
- **Florence-2's tokenizer skips `clean_up_tokenization_spaces` for BPE**, so region text read "spa ., Nov". Forced
  back on in `florence2.py`.
- **Grounding DINO had two upstream bugs.** The phrase position ids give the closing "." position 0, and
  `encode_sinusoidal_position_embedding` casts its result to the integer ids' dtype, truncating the text position
  embeddings to 0s and 1s. Scores moved by up to 0.05 and box counts changed. `grounding_dino.py` restores the 4.57
  position ids and casts the ids to float (module-level patches, with tests).

After the fixes CLIP, Florence-2 and the three above match exactly. **Grounding DINO does not quite**: box counts are
identical on all 80 calls and boxes within 0.08 px, but scores differ by a median 2e-4 and at most 0.012, against
a limit of 1e-4 fixed before the run. That residue starts in transformers 5's rewritten Swin backbone (feature
differences around 50x float32 epsilon, eager attention barely changes them), so it is arithmetic order rather than
a logic change. Replayed on all 719 of gate 1's confirm queries (`gd_tf5_decision_replay.py`, 1,110 scored queries at 0.35 / 0.425), every metric was unchanged (exact counts 61.8%, detect recall 60.2%, controls 8/8 under both prompts) and one box count moved (a chandelier, 3 -> 2). `sam3.py` reproduces the gates'
replayed boxes on 20 of 20 confirm queries (`sam3_wrapper_parity.py`).

## `query_image` gets `verify_presence` (Q2-F, 2026-11-30 / 12-01)

Q2 (Query_Image_Improvement_Plan_3) asked whether a grounded check could stop `query_image` saying yes to things that
aren't there (41.9% on C4). The re-score (VisionBench `wave2_q2_rescore.py`, pre-registered `293ed7e`, results
`3792a81`) failed both arms. Arm A (`count_objects >= 1`) cut C4's false yes to 16.2% but lost 6.4 points on the seen
sets: questions about snow, waves or a figure riding, which `count_objects` cannot box. Arm B (SAM 3 or a count)
missed both bars narrowly: 21.4% against 20%, and -1.3 against -1.0. **The user waived arm B on two conditions**: one
fresh round only, and an opt-in flag, never the default.

Round 39 (VisionBench `presence_round39`): 260 fresh Commons photos, each with one absent and one present name, 294 of
them scenes or materials. Worker proposals, a blind Sonnet 5.5 pass (500 of 520 agreed, the rest "unsure"), and the
owner's check (39 of 39 sampled agreements, all 20 disputes settled). Gate `q2f_gate.py` (`383e5a7`, run through the
shared server at `6b51f8b`, results `fa7ea4a`): false yes 17.6% -> 6.9% (drop CI 7.3 to 14.5), recall 100% -> 99.6% (one
jug), scenes/materials recall 100%, median +11.2 s on a yes. SAM 3 settled 268 checks; `count_objects` found 5 more.
No check errored.

Read it with one caveat: today's `query_image` said yes to only 17.6% of round 39's absent things, against 41.9% on C4,
so this set was easier, and its absolute 20% bar was met before the check. The bar that decided it was the paired drop.

## Wave 0A repairs (Lagging_Tools_Improvement_Plan, 2026-12-02)

Repairs, not adjustments: each was checked on existing images or cached replies, never a fresh round. Plan:
`Future_Ideas/Lagging_Tools_Improvement_Plan.md` §3.1 as corrected by its §0.5.

- **`check_consistency` control routed as its question.** The control, "Looking carefully at this image, answer
  precisely: {q}", never matched `_VQA_TEXT_LOOKUP` (anchored at the start: What/Which/Who/Where), so a lookup-routed
  question's control went without the OCR reading the answer had. Gate V5 had the same bug (all 89 such controls on
  round 29 asked bare). `vqa_answers(route_as=question)` fixes it. VisionBench `wave0a_consistency_ocr_control.py`
  re-asked those 89 controls on round 29's images (Gate V5's OCR and seed; every other answer cached), decision fixed
  before the run (ships as a repair; figures replaced; stop if any Track 5 bar fails). All 917: flagged 12.1 -> 8.7%,
  quiet on right 92.5 -> 96.7%, catches wrong 30.8 -> 30.8%, error ratio 3.23 -> 4.65x, unflagged accuracy +4.2 -> +4.8.
  On the 89: flagged 40.4 -> 5.6%, error ratio 0.49x (anti-informative) -> 5.6x. Median 4.9 s per control.
- **`verify_presence` + `check_consistency`**: an overturned yes now reports `consistent`/`confidence` for the answer
  given (re-judged against the control) and keeps the model's own in `presence.model_consistency`. Not measured
  together; unit-tested.
- **`verify_presence` skips a redundant SAM 3 call.** After `detect_objects` (SAM 3 at 0.125) boxes nothing, its
  `count_objects` step passes `sam3_count=0` to `crowd_range` instead of running SAM 3 at 0.3. Exact: SAM 3's floor, NMS
  and envelope filter are monotone in the floor, so the output is identical; only when the detector was `sam3` (not
  the Grounding DINO or Florence-2 fallbacks). Saves ~7 s on calls where `possibly_more.upper >= 3`.
- **`crowd_range.reliability`** said 85.9% (the always-on figure); it now quotes the gated ~80% (80.4% / 80.6%).
- **`_lfm_extra` drops repeated lines** (`lfm_extra_lines`): a later line with the same words as one kept. Replayed on
  OT-Gate's 625 cached replies (`wave0a_lfm_extra_dedup_replay.py`): 28 of 1,612 added lines dropped on 15 pages, the
  new lines exactly OT0's minus repeats, no score changed on any set (r22 confirm, controls, text-free).
- **`structured_analysis`**: `_check_anatomy` stops after `person` when there is none (the probe detects `hand` itself):
  same output, five Grounding DINO queries saved on person-free images.
- **`caption(deep=true)` is seeded** (`CAPTION_SEED`, under `torch.random.fork_rng`): two calls on `tests/sample.jpg`
  returned identical captions, global RNG untouched. Sampling unchanged, so the measured figures stand.
  **`cut_loop` on the LFM captioners was not shipped**: on ~2,100 cached shipped LFM captions (default and `deep`) it
  found no real loop; all 7 hits were documents whose rows repeat (a financial table, a Japanese form, a packing list,
  a French table), where it would cut real content.
- **`geometry._radial_lobes` solidity stays nan on elongated masks.** Computing it there was tried and reverted: the hull
  of boundary pixel centres under-reads a thin shape's area (a 10 px rod gave solidity 1.12), so nan ("not measured")
  is the honest value. Nothing reads it for a decision.
- **`score_aesthetics`**: style names lost only two characters, so "an oil painting" came back " oil painting"; and
  "digital photograph" was marked not photographic. Both fixed.
- **`batch_analyze_images` runs the tools' pipelines**: "caption" was Florence-2 alone, "count" Grounding DINO's tally
  alone, "detect" lacked `trust`. Now `caption_parts`/`caption_with_text`, `count_report` and `add_box_trust`, shared
  with the tools (count without the SAM2 silhouette).
- `count_image`'s docstring and `query_image`'s text no longer claim its count matches `count_objects` (it skips C1,
  `count_agreement` and C3). `domain_router.py` (SigLIP2, never on a served path) removed with its test.

## Wave 0B: two speed changes and two audits (Lagging_Tools_Improvement_Plan, 2026-12-02)

Both speed changes were held to output that does not change: rules fixed before each run, the old code frozen in the
gate script and run side by side in one process.

- **`S1`, LFM2.5-VL ONNX decode** (`lfm_onnx._step`, VisionBench `wave0b_s1_iobinding.py`): the decoder's conv and KV
  state stay ORT values between steps (IO binding) instead of round-tripping through numpy, and the sessions flush
  denormals to zero (`denormal_as_zero`, default on). The export's KV cache grows each step with no position input, so
  LFM3's pre-allocated cache does not apply. 20 generalist images, a caption and a question each: 40 of 40 replies
  byte-identical in both arms. Median seconds per call: 7.644 old, 7.670 IO binding (ratio 1.006, inside the 1.02
  rule), 7.561 with the flush (a second load, not interleaved). Both rules passed and both ship, but **the speed is
  level, not a gain**: the copies avoided are small beside the decoder's work.
- **`S2`, SAM 3 encodes an image once** (`Sam3Detector._vision`, VisionBench `wave0b_s2_sam3_cache.py`): the encoder
  output for the last `pixel_values` is kept, keyed by a blake2b digest of that exact tensor, and passed as
  `vision_embeds` (transformers' own API for it). 20 generalist images, the same 4 names each: 80 of 80
  results identical (all raw candidates and the shipped post-processing). Median per image for 4 names: 26.6 s before,
  8.9 s after. The cache holds 235 MB while SAM 3 is loaded (`MODEL_RESIDENT_GB` 3.6 -> 3.8, peak 7.1 -> 7.3). Today
  only `verify_presence` (detect, then count on a miss: SAM 3 only once) and `crowd_range` after `detect_objects` on one
  image reuse it; it is what makes per-noun checks (`CAP-3`, `CNT-2`) affordable.
- **`CNT-0` and `CAP-0`** (cached data, no model calls): recorded in the plan's §0.5 and in
  `Caption_Improvement_Plan_2.md`'s "Screen results". In short: CNT-1's guarded zero-rescue has no items (dropped),
  1024 image tokens for flat counts advances (16 of 31 misses are LFM3 undercounting), the point-box fix is dropped
  (4); on round 38's 34 surviving absent look-alikes, 24 are agreeing counts of 1-2 that C3 never checks (advances),
  6 are 3+ (dropped). Caption A1, A2 and A5 all failed the tune screen; only the type line on `deep` (+0.9, CI 0.0 to
  2.1, seen images) goes on to a fresh round.

## `caption(deep=true)` starts with the `Image type:` line too (Wave 1 CAP-4, shipped 2026-12-04)

CAP-0 closed A5 (LFM3 as `deep`), leaving the type line on shipped `deep` (+0.9, CI 0.0 to 2.1, on the 120 seen tune
images). The user chose to reuse round 21 (it had confirmed the line on the default caption, never on `deep`).
VisionBench `wave1_cap4_deep_type.py` (rules committed before the run, the bar the default's line passed): shipped
`deep` prose made fresh on all 194 (`LfmCaptioner`, 36.5 s median), the cached CLIP pick in front: 69.6 -> 71.3% (+1.7,
CI 0.9 to 2.7; bar +1.5), matched +1.3 (CI 0.4 to 2.4), absent named 3 vs 3, game UI 63.6 -> 77.9%, no kind lower; no
type label names a COCO object, so CHAIR is unchanged by construction. Shipped on the user's decision: `caption_parts`
adds the line when the LFM `deep` captioner made the prose (not Moondream2's fallback, not a `region`).

## `caption(verify_objects=true)`: SAM 3 checks the objects the prose names (Wave 1 CAP-3, shipped 2026-12-04)

Opt-in, on the user's go after the fresh confirm. Each COCO category the prose names (`caption_objects.mentioned`, a
verbatim port of VisionBench `caption_hallucination.py`'s matcher) is queried by category name with SAM 3 at 0.125;
no box puts it in `unverified_objects`. The caption is never rewritten.

- Screen (`wave1_cap3_screen.py`, rules `f383ea5`; coco_chair, 606 nouns, 71 invented): unboxed invented 81.2% vs
  boxed 7.8%, gap 73.4 (CI 58.7 to 86.2); 36.6% of inventions flagged, 1.1% of present objects.
- Confirm (`wave1_cap3_confirm.py`, rules committed before the run; coco_chair3, never seen by SAM 3, cached shipped
  prose; 685 nouns, 81 invented): 92.7% vs 6.7%, gap 86.0 (CI 76.9 to 93.4); 46.9% of inventions flagged, 0.5% of
  present objects; CHAIR-i over unflagged nouns 6.7% vs 11.8% overall; SAM 3 7.2 s median per caption.
- Parity: the ported matcher equals VisionBench's on all 300 confirm captions; the shipped function's split equals the
  confirm rows on 60 of 60; none of the 300 routes as flat.
- Limits written into the tool: only the 80 COCO types are checked (`objects_checked`); photos only (round 21 flagged
  a third or more of named objects on charts, documents and signs, with no truth labels there); SAM 3 only, no
  Grounding DINO fallback; an empty unverified list is not proof (half of inventions pass).

## `caption(verify_text=true)` reads its spans with the `ocr` engine, not Florence-2 (Wave 1 CAP-1, shipped 2026-12-04)

Shipped on the user's go after the CAP-1 screen passed V1-V5 (VisionBench `wave1_cap1_screen.py`, rules `6e0c14c`,
result `8cd66dd`; figures in the sprint 4 section below). `analysis.caption_parts_with_regions` returns the first
reading's spans (`ocr_pages(sharpened=False, lfm_read=False)`, the reading the `Visible text:` line is built from) and
`tools/text.py` passes them to the unchanged `ocr_fusion.fuse_caption_ocr`; with `read_text=false` the reading is made
for `verify_text` alone. Florence-2's `<OCR_WITH_REGION>` is no longer called and Florence-2 no longer loads for
`verify_text`. Parity: on all 62 screen items the new path's spans and fused output equal the screen's VP rows (62/62,
the captioner stubbed with the cached prose). Tests pin V1 (the banner's spans include "FusionVisionMCP") and V2
(`sample.jpg` gives no spans; Florence-2 gave one).

Also decided 2026-12-04: the sharpened `Visible text:` line gated on blur (LSB, `wave1_cap1b_blur_line.py`, rules
committed first; step C3's Laplacian test at 118.89, unchanged) fails L1: it flags 1 of 150 round 20 pages and 4 of
300 COCO photos, gain 0.0. LS's +1.2 comes from dense text on sharp pages, not from blur. Nothing ships for the line.

## Wave 1 (Lagging_Tools), sprint 4: `caption` CAP-1 verify_text and CAP-3 pass their screens, CAP-2 fails; nothing ships yet (2026-12-04)

Four screens on seen sets, each with rules committed in VisionBench before its run (Opus 5.5).

**CAP-1, `verify_text` on PP-OCR** (`wave1_cap1_screen.py`, rules `6e0c14c`, result `8cd66dd`). Shipped `verify_text`
reads text with Florence-2 `<OCR_WITH_REGION>`; the arm passes `ocr_pages(sharpened=False, lfm_read=False)`'s spans
(the reading the text line already makes) to the same `ocr_fusion.fuse_caption_ocr`. On the 60 phase 11 text images
plus the banner and `tests/sample.jpg` all five rules held: banner "FusionVisionMCP" exact, 0 spans on `sample.jpg`
(Florence-2 1), key phrases in spans 54.9 -> 74.2%, correction precision 0.78 both (7 right, 2 wrong each; 15 and 17 unjudged),
key phrases in `caption_corrected` 39.3% both. Reading 1.9 s vs 12.4 s. Not built yet.

**CAP-1, the `Visible text:` line.** LS (line from the sharpened reading): round 20 key phrases 67.8 -> 69.0% (+1.2,
CI 0.6 to 2.0), absent named level, COCO CHAIR-i/-s level (11.7 / 20.0), 0 new lines on 165 text-free pages, but the
median rose 16.8 -> 20.1 s against a +1.5 s limit: fail. LW (cap counted in real words): +0.1 (CI 0.0 to 0.3), passes,
changes 15 r20 lines. Neither shipped yet; LS on the user's decision.

**CAP-2** (`wave1_cap2_screen.py`, rules `eab0206`). The parked text-aware prompt (2026-10-22, +2.9 on tune under
llama-server) re-measured on the shipped ONNX path, "Describe this image in detail." on pages whose first reading has
10+ words (63 of 120 tune, 149 of 150 r20, 12 of 300 COCO, 0 of 165 text-free): tune 74.5 -> 75.6% (+1.1, CI -0.7 to
2.9), matched -0.7, r20 68.9 -> 68.8%, median 16.1 -> 21.1 s, CHAIR 11.7 -> 11.5 / 20.0 -> 20.0. Fails T1, T3, T7.
The longer prose (162 vs 110 words on r20) does not name more. Closed. The CLIP probability floor under
`Image type:` (0.2-0.5, on round 21 + the 280 confirm images, re-made probabilities matching the cached top picks
474/474) failed too: no floor both hid 40% of kind-disagreeing lines and kept 85% of agreeing ones.
Note: live shipped prose on r20 matched the older cached rows on only 6 of 150 (they were made with another seed);
both CAP-2 arms were generated live in this run, so the comparison is paired.

**CAP-3** (`wave1_cap3_screen.py`, rules `f383ea5`). Each COCO category CHAIR's matcher finds in a cached shipped
caption (coco_chair, 300 photos, 606 nouns, 71 invented) queried with SAM 3 at 0.125: unboxed nouns invented 81.2% vs
boxed 7.8% (gap 73.4, CI 58.7 to 86.2; bar 15, n 32 / 574). Catches 36.6% of inventions; flags 1.1% of present
objects. Round 21 (generalist, no truth) flag rates by kind: photos 13.9%, charts 3/4, documents 31.6%, signage 33.3%.
Next would be a fresh confirm on `coco_chair3`.

## Wave 1 (Lagging_Tools), sprint 3: `ocr` OCR-1a and OCR-1b fail; OCR-2 is confirmed but not shipped (2026-12-04 / 12-06)

All three on seen sets (r22_tune 146 TextVQA photos, the OT gate's controls, 165 text-free pages), rules committed in
each script before it ran; scored against today's shipped reading (r22_tune any-answer 82.2%).

- **OCR-1a** (`wave1_ocr1a_screen.py`; parity 8/8 regenerated LFM2.5 replies, every SHIP reading equal to its cache).
  A1, the sharpened reading turned like the first with OT0's word-run dedup and 2+ characters: +1 net, and one
  text-free page made non-empty. A2, LFM2.5 reading a padded crop around the text instead of the whole page (91 of 146
  pages zoomed): -4 net (1 gained / 5 lost). Both fail; the zoom loses context more than it gains pixels.
- **OCR-1b** (`wave1_ocr1b_screen.py`): PP-OCRv6 det + rec medium on photo pages already read non-empty, keeping Latin
  spans >= 0.85 that are 3+ characters or in LFM2.5's reply. +1 net (an answer "s" matched by stray letters), median
  7.36 -> 9.98 s, 18.3% of the 300 added lines repeat a line already read. Track 4's +8 (2026-10-25) was against the
  reading before `lfm_read` and the sharpened pass; those now find what the medium models added.
- **OCR-2 passes its screen** (`wave1_ocr2_screen.py`): on a photo page read empty, SAM 3 "text" at 0.125 gates;
  LFM2.5 (shipped `lfm_read` call) and LFM3 (512 tokens, thinking off) both read it, and only LFM2.5 lines of 3+
  characters whose words appear consecutively in LFM3's reply are emitted. Controls: 0 of 165 text-free pages made
  non-empty, but SAM 3 boxed only 2 of the ~140 empty text-free photos and LFM3 was asked on 1, so the safety shown is
  mostly SAM 3's gate, not the two-model agreement. Tune: r22 +2 ("CYCLONES", "CZECH AIRLINES"), pool_tune +1 phrase
  ("59/100"), +3 net against a +2 bar; one p11_text page gained "2018". Its reach is small: 9 of 146 r22 pages and 3
  of 32 blurred photos are read empty. Cost: SAM 3 on every empty photo page (median +6.7 s on the 20 empty tune
  photos), plus both VLMs when it boxes text.
- A passing screen does not ship: OCR-2 needs a fresh confirm round, with enough empty-reading text photos (they are
  rare) and fresh text-free photos to test the agreement rule itself.
- **OCR-2 confirm on fresh round 41** (2026-12-06; VisionBench `wave1_ocr2_confirm.py`, rules `c54fe12`, result
  `329cf51`). Round 41: 400 Commons photos from the Gemini worker (250 hard-to-read text, 150 text-free look-alikes),
  398 built, checked blind by Sonnet 5.5 (472 of 601 key phrases and 149 of 150 text-free calls confirmed) and then by
  the owner on 190 cards (random confirmed phrases 39/40 `yes`, text-free 20/20); 247 text photos (578 phrases) and 150
  text-free kept. R2 ran as screened (`_stage` and `emitted` unchanged). All three rules held: 0 of 145 empty text-free
  photos made non-empty; +3 key phrases (250 -> 253 of 578; "MINUTE", "PARKING", "JCB" on 2 photos, every emitted line
  in the worker's transcription); both lists in full. **Not shipped, on the user's decision:** only 31 of 247 hard-text
  photos read empty, SAM 3 boxed 7 and both VLMs agreed on 2 (+0.5 points); SAM 3 boxed none of the text-free photos,
  so the two-model agreement was again never exercised on one; and it adds 6.75 s median to every empty photo page,
  which most text-free photos are. OCR-2 is closed.

## Wave 2 (Lagging_Tools): `ocr` OCR-3, Restormer deblurring, stops at Stage 0 (2026-12-06)

OB3 (plan's `OCR-3`): a learned deblurring model on blurred text-band crops before PP-OCR, the one lever left for heavy
real blur (62.2%, where 12 classical filters gained nothing). Restormer (MIT; MBZUAI + Google Research; non-Chinese),
official v1.0 weights, exported to ONNX opset 18 with dynamic size (max abs diff vs torch 1.3e-6), onnxruntime CPU.
Stage 0 (VisionBench `wave2_ocr3_stage0.py`, rules `5976897`): S1 median <= 1.5 s per 65,536-pixel crop passed
(1.30-1.39 s); S2 peak < 1.0 GB failed at 1.000 GB (motion) and 0.999 GB (defocus). The first run read the peak after
a larger, reported-only 768x192 crop (1.9 GB, 3.3 s); the code was fixed to read it where the rule says and re-run
(run 1 kept as `wave2_ocr3_stage0_run1_peak_after_768.json`). No screen was run, so there is no accuracy figure.
Weights and the ONNX files are in VisionBench `scratch/restormer/` (untracked).

## Wave 2 (Lagging_Tools): `query_image` VQA-4, a new VLM, fails Stage 0 (2026-12-06)

VQA-4 asked whether a non-Chinese VLM could replace LFM2.5-VL in `query_image` (6.7 points behind Sonnet 5.5 on r29).
Stage 0 (VisionBench `wave2_vqa4_stage0.py`, rules `e0a5dcd`) is Q4b's speed/memory test plus the plan's yes/no format
check ("Is there a giraffe in this image?" must start yes/no): median <= 8.0 s on 20 probe questions, peak <= 8.5 GB,
0 errors, 0 format failures. Granite Vision 5.0-4B (official IBM GGUF, Apache-2.0) came closest: Q4_K_M at 768 px
7.8 s but 2 format failures (it answers "There is no giraffe..."), Q8_0 at 768 px clean but 11.5 s; peak 5.6 GB.
Granite Vision 3.2-2B, the plan's named model, was about 3x too slow (22.8 s on 4 items; the rest not run). Phi-4-
multimodal's ONNX release is CUDA-only. No accuracy figure exists for either Granite.

## PDF render scale: 72 dpi stays (2026-12-08)

Step 4 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md). VisionBench
`pdf_render_scale_screen.py`, rules committed before the run (`3b03c01`): `pdf_round42`, 31 born-digital PDFs (US
government forms and reports, Wikimedia Commons), 58 pages, each rendered at pdfium scale 1, 2 and 3, read by the
shipped `ocr`, word recall against the PDF's own text layer, paired per page, CI by bootstrap over PDFs. Rule: ship
the smallest scale gaining >= +5.0 with CI > 0 at <= 1.5x scale 1's median latency.

Nothing passed. Scale 1 already reads 98.6% of the words; scale 2 +0.05 (CI -0.72 to 0.81), scale 3 +0.17 (CI -0.53
to 0.97); latency level. The first reading alone gains +1.96 at scale 3 (CI 0.56 to 3.55, reported, not gated), so
`caption`'s text line and `query_image`'s OCR context might gain a little from a higher scale; that would need its own
gate. `images._pdf_pages` keeps `page.render()` at its default. A first run on 2026-12-07 died after 19 rows on a
memory refusal while another process held about 24 GB; it was set aside and the screen re-run clean.

## `diff_images` fails its screen: pixel thresholds cannot tell an edit from compression (2026-12-07)

Step 17 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md). The plan's review
required a measured screen before this new tool could ship, because its `noise_floor` and minimum region size are new
thresholds.

**How the tool worked.** A pixel counted as changed when a channel differed by more than `noise_floor`. Changed
pixels were closed (3 px) into regions, and regions under a share of the frame were dropped.

**The screen** (VisionBench `diff_images_screen.py`, rules `dcc210d`, result `b993ce6`):
- **Bases:** 60 images, 40 generalist (`mixed_round34`) and 20 flat (`flat_round35`).
- **Negatives:** JPEG re-saves at quality 95, 85 and 75; a half-size resize; an identical PNG.
- **Positives:** a solid patch, the text "SALE 50%", and a +40 brightening, each saved as JPEG 85.
- **Arms:** 6 noise floors x 3 minimum region shares.
- **Pass rule:** at most 5% false alarms on each negative kind; found on at least 90% for patch and text and 70%
  for brightening.

**No arm passed.** Wherever edits were found, compression alone raised regions:
- At floor 32 / share 0.0005: patches 95% found, text 63%, brightening 67%. But JPEG false alarms were 37-47%, and
  resizes 92%.
- At floor 48 / share 0.002: JPEG false alarms 5-8%, but resizes 42%, text 23% and brightening 5%.

The identical PNG never alarmed. Raising the floor removes the subtle edits before it removes the compression edges,
and a resize differs everywhere.

**Nothing shipped.** The module is kept as VisionBench `image_diff_17.py` (sha1 `aa67a451`), so the screen can be
re-run. It is the screened code, except that one unused variable was renamed and one list annotated after the run
(no behaviour change). A diff that holds up would need to compare at the scale of structure (blocks or features)
rather than per pixel; that would be a new plan.

## `structured_analysis`: boxes as fields, `image_size`, and generators' own metadata records (2026-12-07)

Step 14 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md);
`structured_analysis` is opt-in.
- **Boxes as fields.** `Observation` and `Anomaly` gain optional `box` and `part`, left out when None. They are set
  on the defect probe's observation and anomaly (the top crop), on the per-person part count (the person box) and
  on the EasyOCR gibberish check (`part: "text"`). Each entry gains `image_size`. A caller no longer has to parse
  coordinates out of prose.
- **The metadata check reads more.** Besides the `Software` keyword list, it now flags:
  - generator names in `Software`, matched as whole words (`flux`, `firefly`, `imagen`, `ideogram`, `recraft`,
    `grok`, `gpt-image`, `dall·e`, `novelai`, `invokeai`, `leonardo.ai`);
  - Automatic1111/Forge `parameters` chunks (`Steps:` with `Sampler:` or `CFG scale:`);
  - ComfyUI `prompt` / `workflow` JSON graphs;
  - InvokeAI metadata chunks;
  - an XMP IPTC digital source type of `trainedAlgorithmicMedia` / `compositeWithTrainedAlgorithmicMedia`.

  Each check needs something present; nothing is inferred from an absence.
- **What it changes:** what `defect_status` flags. An image carrying one of these records is now "flagged for a
  look", which is the purpose. It was not measured on a set: VisionBench's AI images were not read for metadata.
- **Negative controls** in `tests/test_forensics.py`, all returning `[]`:
  - ordinary `Software` tags: Photoshop, GIMP, Lightroom, a Pixel camera, iOS, Imagenomic, Windows Photo Viewer,
    darktable, Snapseed, and "Fluxus Editor";
  - a scanner's `parameters` chunk;
  - a plain-text or non-ComfyUI JSON `prompt`;
  - a camera's XMP `digitalCapture`;
  - a `Comment` mentioning steps;
  - an empty InvokeAI chunk.
- **Not done:** reading C2PA manifests (JUMBF boxes). PIL does not put them in `image.info`, and parsing them would
  need a new dependency.

## `return_annotated`: readable boxes, a null path when nothing was boxed, old files pruned (2026-12-07)

Step 16 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md); this only
changes the opt-in annotated image.
- **A null path when nothing was boxed.** `_attach_annotated_images` sets `annotated_image_path: null` on such a
  result. Before, the key was left out.
- **`detect_objects`' description was wrong.** It said `return_annotated` turns the return into a dictionary. It
  never did: each result gains the key.
- **The drawing (`annotator.py`):**
  - Line width and font size scale with the image's longest side. Before, every image got a 3 px line and Pillow's
    10 px bitmap font.
  - Each label reads `#i label (score)`.
  - `detect_objects` draws its first box in cyan and the candidates in amber. Counted boxes are all cyan.
  - A label sits above its box, or inside it when the box touches the top edge.
- **Pruning:** `annotated_*.jpg` files older than 24 hours are deleted from `.fusion_vision_temp` whenever a new
  image is saved. This is said in the description: a returned path lasts at least 24 hours.
- **Tests:** `tests/test_annotator.py`.

## Speed plan: a timing hook, LFM3 stops growing, LFM2.5 encodes once, SAM 3 in bf16 (2026-12-15 / 16)

[Speed_And_Memory_Plan.md](../Future_Ideas/archive/Speed_And_Memory_Plan.md). **B0** (VisionBench `speed_b0_baseline.py`) ran
every tool on 20 images through fresh servers, with and without a new opt-in hook (`idle.record_timing`, on when
`FUSION_VISION_TIMING_FILE` names a file): 293 of 294 results identical, the other `measure_framing`'s critique, which
Moondream2 samples unseeded (temperature 0.5) and so is not repeatable whatever the code. At 13-15 GB free, reloads
were about half of a warm `count_objects` (393 s over 19 calls), and LFM2.5-VL ONNX held most model time.

**M2** (`speed_m2_ort_memory.py`, ONNX Runtime session options, one fresh process per arm): turning off memory
patterns on **LFM3-VL ONNX** kept every box reply identical (20/20) and stopped it growing with each new input shape:
resident after 20 calls 4.74 -> 3.96 GB, peak 5.4 -> 4.5 GB, speed x0.99. Shipped; `MODEL_MEMORY_GB` 5.0 -> 4.5,
`MODEL_RESIDENT_GB` 4.4 -> 4.0. On LFM2.5-VL ONNX it saved nothing and was not applied. Turning off the arena saved
0.8 GB resident on LFM2.5 (1.6 on LFM3) but cost 5.6% (14%) speed, so it failed the gate's speed rule and went to
the user. Turning off weight prepacking made LFM2.5 about 30x slower.

**M1** (cost-aware eviction) was dropped on a simulation (`speed_m1_sim.py`, B0's 799 model calls replayed through a
model of `MemoryManager`): at 13-15 GB free no policy cut reload time by 20%, most made it worse, because one count needs
more than fits whatever is kept. **S3** shipped: the ONNX captioner keeps the last image's vision tokens
(`_features`), 100/100 replies identical, a repeat ask about one image 4.10 -> 2.37 s (`speed_s3_lfm_encode_cache.py`).

**Q3** shipped SAM 3 in bf16 on CPU (`speed_q3_sam3_bf16.py`): peak 6.4 -> 3.3 GB, resident 4.5 -> 2.5, encode speed
level; on the sets it shipped on, detect recall 76.4 -> 76.1% (CI -0.8 to +0.3), absent objects boxed unchanged, P2's zero
decision changed on 1 of 174 round 40 rows. `MODEL_MEMORY_GB` 7.3 -> 3.8. **Q1** (`deep` on ONNX) was already settled by
`deep_onnx.py` (2026-10-23, -2.5 to -3.8 points on tune) and not re-run; **Q2** (Moondream2 bf16) was neither faster nor
smaller; **S4** (a saved optimised LFM2.5 graph) could save at most ~1.9 s of a 12 s reload for ~4 GB on disk, left to the
user; **S5** (caption stages in threads) was x0.96, under its 10% screen.
**Q4** moved LFM3-VL ONNX from 18 to 12 intra-op threads (`speed_q4_threads.py`: replies identical, x0.928); LFM2.5-VL
ONNX was flat from 12 to 24 threads (identical replies) and moved to 12 too on the user's choice, to leave threads to a
second client. The user declined M2's `no_arena` (slower, no lower peak) and S4's saved graph (~1.9 s for ~4 GB on C:).
**Moondream2 is seeded** (`MOONDREAM_SEED`, `torch.manual_seed` before each image's `query`): it samples, so
`measure_framing`'s subject name, busy hint and critique varied run to run (unseeded critiques repeated 15/20). Re-scored
on existing sets (`speed_seed_moondream.py`, rules `37db2c6`): subject box 83.9% both (224), busy 75.2% both (77),
critique F1 18.1 -> 18.2 (CI -0.1 to +0.4), seeded repeats 20/20. The plan is done and archived.

## `detect_objects(max_boxes=N)` (2026-12-07)

Step 15 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md); opt-in, and the
default output is unchanged.
- **What it does:** keeps the first N boxes in `bboxes`, `bboxes_norm`, `points`, `labels`, `scores` and `trust`. The
  boxes already come best first. It adds `total_candidates` and `boxes_truncated`.
- **What it leaves alone:** `count`, the detector's raw candidate count, stays as it was.
- **Where it applies:** on every name with `object_names`, and before `return_annotated` draws, so the picture shows
  the boxes returned.
- **Validation:** `max_boxes` below 1 is refused when the arguments are checked.
- **Tests:** `tests/test_detect_max_boxes.py`.

## `measure_framing`: the reference looks for the caller's subject; `subject_source` and `framing_diff` (2026-12-07)

Step 13 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md).
- **`compare_with` with `target_subject`.** The reference was measured with `""`, so Moondream2 named its own subject.
  That loaded a model the caller had made unnecessary, and could box a different thing. The reference now looks for
  the caller's subject too. If it is not found there, the reference auto-picks as before and says
  `target_subject_not_found`. This changes a default output under the plan's exception for wrong values, and only
  when both `target_subject` and `compare_with` are set.
- **Additive fields:**
  - `subject_source`: `caller`, `moondream_named`, or `dense_region_fallback`, which covers both the region pick when
    nothing was named and the whole-frame rule.
  - `subject_box_norm`.
  - `target_subject` in the soft-failure shape.
  - `framing_diff` (`analysis.framing_diff`, arithmetic on the two results) when both sides located a subject.
- `tests/test_framing_compare.py` covers these.

## `ocr(detail=true)` says which reading found each span; `dense_region_caption` gets `points` and `image_size` (2026-12-07)

Step 12 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md). The additions
are additive. The text `ocr` returns is unchanged.
- **`analysis.ocr_pages`** tags each span with `source`: `ocr` (the first reading), `ocr_sharpened` (`_sharpened_extra`)
  or `lfm` (already set). Each page carries `image_size`, and `rotated_degrees` (90 or 270, counter-clockwise) when
  `_read_upright` read it turned. The turn now comes from `_read_upright_turn`; `_read_upright` keeps its signature for
  VisionBench's direct callers. The `ocr` tool's `detail=true` returns these pages as they are.
- **`dense_region_caption`** and batch `"dense_caption"` share `analysis.dense_regions`. It adds `points` (box
  centres) and `image_size`, the last box-returning tool without them.
- The unit tests that replaced `_read_upright` now replace `_read_upright_turn`.

## `caption(structured=true)`, and `verify_objects` keeps SAM 3's boxes (2026-12-07)

Step 11 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md). The default
`caption` still returns `list[str]`, byte-identical. Every addition is opt-in and adds no model call.
- **`structured=true`** returns one dict per page. Its fields come from `caption_parts_with_regions(meta=...)`:
  - `caption`, the same text;
  - `caption_model`, so the Florence-2 and Moondream2 fallbacks show;
  - `image_type_detail`, CLIP's pick and its probability over the 24 types (`image_type_picks`);
  - `visible_text_info`, words shown and left out by the text line (`visible_text_line`'s own cut, now
    `_visible_text_parts`);
  - with `region`: `crop_box` (`images.region_box`, the box `crop_region` crops) and the page's `image_size`.

  The `verify_text` and `verify_objects` dicts carry the same fields.
- **`verify_objects`** now returns `verified_object_boxes`: per verified noun, SAM 3's top box, its 0-1000 form, its
  score and the candidate count, with `image_size`. With `region`, the boxes are moved into the page's pixels, so
  they share `crop_box`'s coordinates.
- The type probability is CLIP's softmax over the 24 types. It is not a calibrated chance of being right: the line
  matched the labelled kind about 7 times in 10.
- `tests/test_caption_structured.py` covers these. The default's text is unchanged.

## `spatial_relations` names what it did not report, and gives scale-free gaps (2026-12-07)

Step 10 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md). The new fields
are additive.
- **One locating step.** `analysis.locate_related` now serves both the tool and `query_image`'s spatial cross-check.
  The cross-check used to call Grounding DINO directly, without `execute_detection`'s generic-name guard and adaptive
  threshold. It now finds objects exactly as the tool does. That can change which box a `check_consistency` spatial
  cross-check measures; the cross-check was never measured on its own.
- **Names not reported.** `not_found` lists names with no box. `truncated_objects` lists names past the 12-object
  ceiling, which are never asked. Before, both were dropped silently.
- **Per object:** `score` (Grounding DINO's, on the box kept) and `box_norm` (0-1000).
- **Per pair:** `gap_diagonal_share` and `embed_depth_diagonal_share`, pixels over the image diagonal.
- **Pages:** `assessed_page` / `assessed_page_count` on a PDF of more than one page, which step 3 had missed.

`tests/test_spatial_output.py` checks these, including that a 2x-scaled pair gives the same gap share.

## `count_objects`: a count the crop check lowered says so; `vqa_estimate` always answers (2026-12-07)

Step 7 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md), as amended in
its review.
- **When C3/P2's crop check drops a box**, `count` falls, but `count_agreement` still compared the count before and
  `count_reliability` quoted C1's table for the new count. No table measured a count the crop check lowered. Now:
  - `crop_check.boxes_dropped` says how many boxes it dropped;
  - `count_agreement.note_after_crop_check` says what the agreement compares;
  - `count_reliability` is absent, and `crop_check.count_reliability` says why (`CROP_CHECK_RELIABILITY_NOTE`).

  `count_basis` keeps naming the count before the check, as documented. Three VisionBench parity scripts read it.

  This is a default output changed under the plan's exception for wrong values. Counts and decisions are untouched:
  the C3 and P2 replays still pass.
- **`vqa_estimate=true` was attached only beside a rosette outline** (`separable: "no"` and `by_radial > 1`), so most
  requests silently returned nothing. It now attaches `estimates.vqa` to every result. Not done, by the review: an
  `estimates.outline` from `by_distance`. That number was never validated as a count, and `silhouette` already reports
  it.

## `caption(verify_text=true)`: `ocr` key, and the consensus the warning is about (2026-12-07)

Step 9 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md); an opt-in output.
- **`text_consensus.florence_ocr` is now `ocr`.** Since Wave 1 CAP-1 (2026-12-04) the span text comes from the `ocr`
  engine, not Florence-2. No VisionBench script reads either key (its `florence_ocr` hits are arm names), so it was
  renamed, not duplicated.
- **`text_consensus` agrees with `caption_text_warning`.** The warning checked every quote, but `text_consensus` was
  always the first match. So a caption whose first quote agreed and whose second differed reported a warning beside
  an agreeing consensus and no correction. `text_consensus` is now the first quote that differs, else the first match.
  The new `text_matches` lists every match. Nothing about which quotes warn or get corrected changed.
- Left as it was: a difference in case alone raises the warning but counts as `agreeing_sources: 2` (they compare
  differently). Pinned in `tests/test_ocr_fusion.py`, not changed: changing it would change the warning.

## `query_image` says when Moondream2 answered; batch `"query"` matches `query_image` (2026-12-07)

Step 6 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md). Both are default
outputs changed under the plan's exception for wrong values.
- **Moondream2's answers quoted LFM's figures.** When `--vqa-model moondream` is set, or LFM2.5-VL fails to load
  (`OSError`, `ImportError`, `MemoryError`), Moondream2 answers without the OCR reading or the presence check. Those
  answers still carried `kind_reliability` and the 93.0% "there is none" note, both measured on LFM2.5-VL (round 32).
  Now such an answer carries `kind`, `model: "Moondream2"`, `fallback: true` when LFM failed, and
  `VQA_MOONDREAM_NOTE` in place of the figures (`analysis.answer_metadata`). No figure is given for Moondream2: none
  was measured on this path. `include_context`'s record gains the same `fallback`. LFM answers are unchanged.
- **Batch `"query"` returned plain strings.** It now returns `query_image`'s default per-image dict, the last
  operation Wave 0A had not brought in line. No VisionBench script reads it. `tests/test_batch_parity.py` covers both
  paths.

## Tool results are valid JSON: `null`, not `NaN` (2026-12-07)

This was step 8 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md).
`geometry` returns `nan` for values it could not measure. Examples:
- a relation between empty masks;
- the lobe strength of a convex or elongated outline;
- the thirds offsets when there is no box.

The MCP SDK encodes results with `pydantic_core.to_json`, which writes a bare `NaN` / `Infinity`. That is not JSON,
so a strict client could not parse the whole reply. It reached `spatial_relations`, `count_objects`' `silhouette` and
`measure_framing`.

**Every tool result now passes through `jsonsafe.finite_json` once, on the way out.** `tools.register_all` wraps each
tool, so a new tool gets this without extra code. Any non-finite float becomes `null`; nothing else changes.
- Inside the server, `nan` stays. The `isnan` / `isfinite` guards in `geometry` and `analysis._separability` depend
  on it.
- This changes a default output under the plan's exception for wrong values. Only the unmeasurable values change.
- The tool listing is byte-identical. `tests/test_jsonsafe.py` checks the listing, `geometry`'s unmeasurable cases,
  and a tool called through the real MCP call path.
- The ten VisionBench scripts that read these keys import `geometry` / `analysis` directly, below the wrapper, so
  they still see `nan`.

## OCR groups built from the OCR boxes fail the owner's screen (2026-12-07)

This was step 5a of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md): the
retry of the failed 12-05 block ids, this time with no image pixels. Each `ocr` span's box was grouped into lines,
lines into paragraphs, and paragraphs into columns where 2 or more stacks of 3+ lines stand side by side. Paragraphs
were numbered in a proposed reading order.

It was judged on the same 43 pages as 12-05 (VisionBench `ocr_groups_review.py`, rules `61839a3`, result `e699520`):
- **16 b of 36 cards with 2+ groups**, against a limit of 3;
- 1 b of 7 for the rest, against a limit of 1.

Every layout fixture passed: 2 / 2 / 3 columns, and none on the paragraphs. But on real pages it did worse than the
ink zones it was meant to replace.

Nothing shipped. The module moved to VisionBench (`text_groups_5a.py`), and the fresh-page confirm (5b) does not run.

## `measure_framing` and `compare_with` say which PDF page they used (2026-12-07)

This was step 3 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md). Two tools
quietly use one page of a multi-page PDF:
- `measure_framing` assesses the first page it gets;
- `compare_with` compares against the reference's page 1.

They now say which page:
- `measure_framing` adds `assessed_page` and `assessed_page_count`, on both sides of its comparison.
- Each `score_aesthetics(compare_with=...)` entry adds `reference_page` and `reference_page_count`.

How it works:
- `get_images` tags each rendered PDF page with its number and the page count in `Image.info`.
- `images.page_scope` turns those tags into the fields, and only for PDFs of more than one page, so single images
  and one-page PDFs are unchanged.

The fields are named differently from the draft's `pages_assessed: [1]`: a single page number reads more plainly, and
with step 1's `pages` the assessed page can be any page.

Tests:
- 2 new unit tests in `tests/test_images.py`.
- 2 wire tests in `tests/test_server.py`, using a 2-page PDF made from `sample.jpg`, with `pages=[2]` on
  `measure_framing`.

## `query_image(include_context=true)`: what the answering model was given, per answer (2026-12-07)

Step 2 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md).

The problem: a text or name question gets the `ocr` reading in its prompt, but the result never said what that
reading was. So a quoted name could not be told apart from a made-up one.

Now an opt-in `include_context` adds `context_used`:
- `route`: `ocr_text`, `presence_check` or `question_only`.
- `ocr.text`: the exact quoted excerpt, `""` for the "no readable text" prompt.
- `ocr.words` and `ocr.excerpted`.
- `presence_check.reply` and `said_absent`.
- `model`.

`vqa_answers` fills it through an optional `context` list, only for the path that produced the answers. On the
Moondream2 fallback it reports `question_only`, because that path gets no OCR.

Checks:
- `lfm_vqa_prompt` now builds on `vqa_ocr_quote`, the function that also gives `ocr.text`. VisionBench
  `vqa_v8_src_parity.py` still finds 1,712 of 1,712 routed prompts identical.
- New tests in `tests/test_vqa_answers.py` check that the reported text is the quoted text for routed, empty,
  one-character, CJK-noise and excerpted readings. They also check that passing `context` changes no prompt or
  answer, and that the presence-check and fallback records are right.
- `tests/test_server.py::test_query_image_include_context_reports_the_ocr_route` checks the wire response, and that
  the default response is the same without the field.
- No accuracy gate: no prompt or answer changed.

## Image loading: PDFs recognised by content, `pages=` on every tool, a 100 MB download cap (2026-12-07)

This was step 1 of [Future_Ideas/Output_And_Ingestion_Plan.md](../Future_Ideas/archive/Output_And_Ingestion_Plan.md). It
fixes three things in `images.get_images`:

- **How a URL was recognised as a PDF.** Only an exact `Content-Type == "application/pdf"` counted. A response with no
  Content-Type raised `KeyError`, and a PDF served as `application/pdf; charset=...` or `application/octet-stream`
  went to Pillow and failed.
  - Now the media type is parsed (parameters dropped), and a body starting with `%PDF-` is a PDF whatever the header
    says.
  - A local file is a PDF by its `.pdf` extension or by that signature.
- **No way to process part of a PDF.** Every page of a PDF was rendered and processed; a 100-page PDF sent to
  `caption` is about 25 minutes. Every tool that takes `src` now has `pages` (`params.Pages`, numbered from 1, in the
  order given), and `batch_analyze_images` applies it to each source. A page out of range is an error that states the
  page count, and a plain image accepts only `[1]`. **No page limit** was added, at the user's choice.
- **No limit on downloads.** A URL body was read whole. It is now streamed and stops at `MAX_DOWNLOAD_BYTES` (100 MB),
  a constant rather than the plan's CLI flag.

Default output is unchanged. `tests/test_images.py` (16 tests, no network or models) checks that `sample.pdf` and
`sample.jpg` load to the same pixels as pdfium and Pillow give directly, alongside the new cases. Every one of the 12
tools lists `pages` in its schema. Render scale is still pdfium's default of 72 dpi; step 4 measures it.

## Counting flat chart marks from colour regions fails its ceiling check (2026-12-07)

The idea: count flat marks (bars, boxes, dots, slices, rays) as same-colour connected regions, taking the colour from
LFM3's boxes, and replace C1's count when that gives 3 or more
([Future_Ideas/archive/Chart_Counter_Plan.md](../Future_Ideas/archive/Chart_Counter_Plan.md)).

Stage 0 was VisionBench `chart_geometry_stage0.py` (rules `4af5d8d`, result `df17026`), run on round 35's cached rows
with no model calls. It used an oracle that picks, out of all LFM3 boxes, the colour candidate closest to the truth.

- **Fixed: 4 of 38 target misses** (charts and flat 6+). The bar was 8.
- **Broke: 44 items** that shipped had exact (36 of them not charts).
- Charts exact stayed at 51.5%. Flat 6+ fell from 40.0 to 17.8%.

Why it fails:

- The shapes of one class are not always one colour. In the synthetic set each shape gets a random colour.
- Marks touch each other. Logo rays join the disc.
- Commons chart renders are not flat at pixel level: half the images hit the 32-colour cap.
- Seven misses are shipped 0s, which the plan never raises.

Closed at Stage 0. A retry needs a different definition of "one mark".

## Wave 2 (Lagging_Tools) screens on existing images: VQA-4a, K3, VQA-5 and OCR-3 fail (2026-12-07)

Three screens of the Wave 2 options, on images already seen, rules committed before each run (VisionBench):

- **VQA-4a** (`wave2_vqa4a_screen.py`, rules `49eea05`): Granite Vision 5.0-4B Q4_K_M at 768 px with one instruction
  appended, "Begin with Yes or No if the question is a yes/no question." The format failures went 2 -> 0, but the
  median rose 7.8 -> 9.15 s (bar 8.0) and the instruction leaked: 10 of the 20 probe questions, all What-questions,
  got a bare "Yes" or "No" ("What product name is written ...?" -> "Yes"). VQA-4 is closed.
- **K3 with LFM3** (`wave2_k3_lfm3_screen.py`, rules `66d1a78`): LFM3-VL-2B (q8, 512 image tokens, thinking off)
  asked `measure_framing`'s two Moondream2 questions verbatim. Subject naming, boxed by the shipped Florence-2 rule on
  K1 confirm + box2: IoU>=0.5 on 74.1% of 185 subject photos vs 84.3%, -10.3 (CI -16.2 to -4.9; bar > -5); faster
  (2.5 s vs 9.4 s). Busy background: 42.3% agreement with the owner's calls on K1's 52 confirm photos (bar 69.2%); it
  answered "no" on all 77. Like LFM2.5 in K3, it does not answer the busy question at all. Moondream2 stays.
- **VQA-5** (`wave2_vqa5_screen.py`): a DINOv2-base probe with the shipped recipe had already been trained and scored in
  round 10 (`dinov2-base-clspmean__r7__std`), so the screen read those results rather than retrain: AUC on the 94
  unseen images 0.737 vs DINOv2-large's 0.810 (bar within 0.02), round 10 specificity 69.7% vs 84.1%. Fails both.
- **OCR-3** (`wave2_ocr3_screen.py`, rules `f4547db`, result `e172d13`): Restormer's single-image defocus model (ONNX,
  CPU) on every PP-OCR detection band, padded by half a line height, then re-read by PP-OCRv6 at the 0.75 floor; a line
  of 3+ normalised characters not already read is appended after the shipped first + sharpened reading (no LFM). On the
  342 deciding pages: 21.9 -> 22.7% of key phrases, +0.8 (CI 0.3 to 1.4; bar +5.0 with CI above 0). Per set: pool_tune
  +1.6 (its heavy-blur pages +0.0), ladder_g3 +0.8, ladder_motion15 +0.7. It costs ~41 s a page (3-7 s per band;
  median +14.5 s, p90 +56 s). Run order (`8b3e290`): p11_blur and the text-free controls only after a pass, so neither
  ran. Learned deblurring on the bands adds a few lines, not readings of heavy blur.

Two archived folders were copied back from D: for these runs (`VisionBench-labels/scratch/composition_images`,
`VisionBench/scratch/ocr_gate0`); the D: copies remain.

## Structured outputs: image geometry and several names per `detect_objects` call (2026-12-05)

An external spec asked for summaries, relation predicates and wrapped JSON on every tool; reviewed against `src/`,
most of it already shipped and the rest would have turned candidates into verdicts (`Future_Ideas/archive/Structured_Output_Plan.md`
records each rejection). What shipped, none of it moving a measured output:

- **`image_size` and `bboxes_norm`** (each box on a 0-1000 grid) on `detect_objects`, `count_objects` and the batch's
  "detect"/"count" (`analysis.add_image_geometry`, called last; C1's `detector_boxes` get their own `bboxes_norm`).
  Pixel boxes and every other key are untouched.
- **`detect_objects(object_names=[...])`**, up to 12 names, a dict keyed by name whose values are each what a
  single-name call returns: the tool calls the same per-name code (`_detect_one`) over the same image list. Live
  parity on 22 images (16 round 39 photos, `sample.jpg`, 5 flat fixtures) x 4 names: 88/88 identical on SAM 3 and
  88/88 with SAM 3 forced unavailable (Grounding DINO and Florence-2). Speed: SAM 3's encode cache already serves
  consecutive single-name calls on one image (about 1 s per name after the first), so the gain is round trips, not
  compute: 4 names in one call took a median 12.3 s against 35 s for 4 calls each after a different image. On the
  fallbacks, level.
- Dropped: typed `outputSchema`s. Claude Code gives the calling model a tool's description and parameters only, so a
  schema helps no LLM caller, and the SDK validating every return through Pydantic would risk tool errors and dropped
  keys. Measured for later: the `tools/list` reply is ~72K characters (~18K tokens), `count_objects` alone 12.3K.
- Failed, not shipped: OCR block ids (`block` per `ocr(detail=true)` span, the `layout.reading_blocks` zone it was
  read in). Text was unchanged on 43/43 pages, but the owner's look (VisionBench `ocr_blocks_review.py`, rule fixed
  before any verdict) found 6 of 24 multi-block pages and 8 of 19 single-block pages grouped wrongly, against limits of
  3 and 1: the ink-based zones follow pictures, not text. A retry would zone from the OCR boxes themselves.

## Lagging_Tools P2 ships: `count_objects`' crop check on agreeing low-confidence counts (2026-12-04)

Sprint 1's CNT-2 screen failed as a package, but its P2 half (+7.7 on seen round 38) got a fresh round from the user.
Round 40: 320 Commons photos from the labelling worker (look-alike absent and present 1-2), 318 past the Commons API,
blind-counted by Sonnet 5.5 (7 disagreements) and checked by the owner (36/40 random agreed): 192 absent, 118 present.
The gate (VisionBench `wave1_p2_gate.py`, rules committed before any tool ran on the set) runs the crop check on a
Grounding DINO count of 1-2 that `count_agreement` agrees with when the best counted box scores under 0.55 or SAM 3
boxes nothing. Look-alike absent counted 0: 55.7 -> 72.9% (+17.2, CI 12.0 to 22.4); present exact 93.2 -> 92.4% (one
tractor 1 -> 0). The SAM 3 half made 23 of the 33 fixes, so the cheaper score-only trigger would have lost most of it.
Overall effect depends on the query mix: P2 only lowers counts of 1-2, so it helps look-alike absences and costs
present 1-2 counts a little; crowds and flat images are untouched. Shipped on the user's decision with its cost: SAM 3
on most agreeing 1-2 photo counts, +14.8 s median where P2 does not fire and +12.4 s where it does (parity 71/71 live,
81/81 cached, `wave1_p2_src_parity.py`, `tests/p2_replay.json`).

## Wave 1 (Lagging_Tools), sprint 2: `query_image` VQA-1, VQA-2 and VQA-3 all fail; nothing ships (2026-12-03)

**VQA-3 (route physical "how many" through `count_objects`) cannot pass.** On a count of 1+ the tool's answer is C1's
LFM3 box count, which plan 3's Q1 cached on all 311 `all3789` count questions (-7.1, 34 gains / 56 losses). Detector
and LFM check can only zero a count and C3 can only lower a 1-2 count, and 40 of the losses are LFM3 undercounts, so
even with every fixable loss fixed the best case is -1.9 points under the plan's physical-noun filter against a +5.0
bar (VisionBench `wave1_vqa3_bound.py`). `count_image` keeps its pre-C1 count; its docstring already says so.

**VQA-2 (selective 4-tile on empty-OCR photos)**: the cached `vqa_premise.py` single vs 4-tile rows (Phase 11, 325
routed questions) hold 47 on VQA-2's trigger set; 4 tiles changed one answer (+1 / -0), under the +2 net fixed before
reading it (`wave1_vqa2_t4_prescreen.py`). **VQA-1**: 256 tokens dropped (1 routed answer at the 128 cap, right); the
2D excerpt (278 questions), sharpened reading and `GUARDED_TEXT_SUFFIX` were screened by `wave1_vqa1_screen.py` on
the 1,712 routed `all3789` questions (rules fixed in its docstring; parity held, 957/957 OCR and 20/20 answers). No arm
passes; pooled text + no_text (n=1,332): spatial neighbours +0.2 (CI -0.2 to +0.5, 5 / 1), sharpened +0.5 (CI -0.2
to +1.1, 15 / 11, median 6.97 s of a 7.0 cap), guarded suffix -2.4 (CI -4.2 to -0.6, 65 / 245; +10.8 on no_text and
+5.9 on no_object, paid for by refusing real text). The two OCR-context levers are too small to see on seen sets, and
the guarded suffix's ROUND34 gains were LFM3's, not LFM2.5's.

## Wave 1 (Lagging_Tools), sprint 1: two `count_objects` screens fail (2026-12-02 / 03)

Both on seen sets, rules committed before each run; nothing shipped.

- **`CNT-2`** (`wave1_cnt2_screen.py`): run C3 also on agreeing photo counts of 1-2 when SAM 3 boxes nothing or the
  top Grounding DINO score is under 0.55 (P2), and skip C3 when the silhouette says a count of 1 is a collapsed
  rosette (P1). Round 38's absent look-alikes zeroed 63.0 → 67.4% (bar +5.0, fail); no present object lost; the
  sample flower's "petal" back to 1. P1 is what sank it: the silhouette also calls an ambulance, a forklift and broccoli
  collapsed rosettes, shielding three look-alikes P2 had zeroed (P2 alone +7.7, a sub-arm, not gated). The
  silhouette's `separable: "no"` is not a safe signal to skip a check on photos.
- **`CNT-1`** (`wave1_cnt1_screen.py`): LFM3's box count at 1024 image tokens instead of 512 on crowded flat images.
  Flat 6+ 40.0 → 42.2% and charts 51.5 → 51.5% (arm A), 40.0 → 40.0% / 51.5 → 52.9% (arm B); bars +10 each. Its
  undercounts on crowds and charts are not a resolution limit.

## Wave 1 Step #3: OT0 and C3 ship, C-Crowd is dropped (2026-11-28 / 29)

Three candidates from `Future_Ideas/Wave1_Peer_Review_Package.md` (revision 7, peer-reviewed twice) went to single-shot
confirm gates in VisionBench, each with its rules copied verbatim into the gate script before the run. C-Part v2 had
already been withdrawn under its stop rule.

**OT0, `ocr`'s LFM2.5 line merge (`token_dedup_2char_or_digit`): shipped.** `_lfm_extra` used to drop a line whose
letters appeared anywhere in the reading's letters, and every line under 3 characters; now a line is a repeat only
when its words appear consecutively in the reading, and 2-character and digit-only lines are kept
(`OCR_LFM_MIN_CHARS` 3 -> 2). Because the old test was the looser one, the new merge keeps every line the old one
kept, so recall cannot fall; the user re-registered bar 1 to ">= 1 net gain and 0 losses" on that ground before the
run. `step3_ot_gate.py` (625 items, one LFM2.5 reply per page scored both ways): round 22 confirm (154 TextVQA
questions) any-answer 73.4 -> 78.6% (+8 / -0, CI 1.9 to 9.1), >= 3-annotator +7 / -0; rendered 98.6 -> 98.7, lines
83.1 -> 83.6, p11 text 78.3 -> 79.7, rotated level; no text-free image newly non-empty; 0 superset violations. Noise:
+0.44 added lines a page, 5.2% of added lines exact repeats (bar 10%). Read the 8 gains: one is chance (a ruler's
"19" matched one annotator's answer); the rest are real reads, mostly short numbers. The written-only sub-bar had 20
labelled questions. Parity: all 625 cached replies give identical added lines in src (`tests/ot0_replay.json` keeps 30).

**C-Crowd, `crowd_range`'s 2-of-3 display rule: dropped.** `step3_ccrowd_gate.py` on fresh round 36 (72 crowds,
true 4-30) and round 37 (118 photos of 1-3): bar 1 (real-crowd coverage >= 85%) failed at 80.6%, exactly level with
shipped; the screen's +6.6 on Gate K did not repeat. Bars 2-4 passed (false 1-3 banners 5 -> 2, SAM 3 trigger +1.7
points, coverage when shown level at 98.3%). The misses are crowds every model undercounts (mahjong tiles: Grounding
DINO 1, SAM 3 0, truth 14), which no display rule can fix. It also measured shipped `crowd_range`, with its SAM 3 run
gate, at 80.6% on fresh crowds (80.4% on Gate K): the "86%" in the tool text was the always-on figure and was
corrected to about 80% with this entry.

**C3, `count_objects`' crop check (`c3_lfm3_plus_clip`, photos only): shipped.** On a Grounding DINO count of 1 or
2 that `count_agreement` disputes, each box is cropped (`images.crop_region`), LFM3-VL-2B is asked
`COUNT_CROP_CHECK_TEMPLATE` (256 image tokens, no thinking, 32 answer tokens, `VQA_SEED`), and on an explicit
"NO: <other>" CLIP zero-shot over ("a {name}", "a {other}", "something else") drops the box when the name loses.
`step3_c3_gate.py` on fresh round 38 (92 look-alike absent, 114 present): absent zero rate 43.5 -> 63.0% (CI 12.0 to
28.3; 18 items 1-2 -> 0, none partial), present 1-2 exact 89.9 -> 88.4% (one statue 2 -> 1), no present object sent to
0, the 18 C0 controls held (none triggered, so bar 4 was not a real test). Triggered on 24% of absent and 9% of present
counts. **It missed its latency budget**: 4.36 s median on triggered calls against 3.5 s (LFM3 ~2.3 s a box, CLIP
0.5-3.9 s); the user accepted the overrun 2026-11-29. Parity: all 242 cached items (206 + 36 control queries) give the
gate's count and trigger in src (`tests/c3_crop_check_replay.json` keeps 39). Not in `count_image` (the `query_image`
cross-check), where it was not measured. **Found at merge:** the full suite's flower test failed, because C3 zeroes
"petal" on `tests/sample.jpg` (LFM2.5 counts 12 against the detector's 1, LFM3 calls the crop "color wheel", CLIP 0.98
agrees): a present object sent to 0, on a synthetic rosette no gate set held. The user kept C3 (option 1): the
collapse-estimate test now passes `lfm_check=false`, and a new test pins the zeroing as a known gap.

**Sets.** Rounds 36-38 are fresh Wikimedia Commons photos (405 proposed by the labelling worker, every licence and URL
checked against the Commons API, no pHash duplicate among 7,170 existing images). Labels: the worker's count where a
blind Sonnet 5.5 count agreed; the user's own count on all 23 disagreements; the user matched 37/40 sampled agreed
items (3 can't tell). The worker's crowd counts were the weak point (14 sushi rolls for 3, 8 pepperoni slices for 1).

## `count_objects` re-makes a count of 1 or more from LFM3-VL-2B's boxes (C1, 2026-11-27)

Counting_Improvement_Plan_2 step C1, arm `gate_shipped0_lfm3_boxes`, handed over in
`Future_Ideas/C1_LFM3_Count_Handoff.md`. Today's count (the detector plus `lfm_check`) runs first; a 0 is returned as
is and LFM3 is never asked; otherwise LFM3-VL-2B (`LiquidAI/LFM3-VL-2B-ONNX`, bundle `q8`, revision `66c9ffa`, CPU) is
asked for `[0, 1000]` JSON boxes of the object and the count becomes the boxes left after the envelope and nested
filters. An unparsed reply keeps today's count. The prompts, token budgets (512 image, 1536 answer), decoding and
parser were ported verbatim from VisionBench `d2a30f4` (`plan_c0_controls.py`, `lfm3_stage0.py`).

**Gates** (VisionBench, rules committed before each run): photos, `plan_c1_confirm_gate.py` on round 33 (n=231,
truth-free budget), exact 44.6% -> **55.4%**, +10.8 (95% CI +6.5 to +15.6); flat images, `plan_c1_flat_confirm.py` on
round 35 (n=300), 62.0% -> **78.0%**, +16.0 (CI +11.0 to +21.3), absent objects (n=100) 88.0% both. The user's blind
checks of the truth agreed 29/38 (round 33) and 27/30 (round 35), and the gains survive both. An LFM3 call takes about
5 s (median 5.17 s on photos, 5.38 s flat), and runs only on a count above 0.

**Controls, and the waiver.** Under the photo gates' literal names 7 of 8 negatives hold: `neg_spotted_ball` asked for
as "ball" counts **19** (LFM3 boxes every spot). **The user waived this on 2026-11-26.** It is the failure this
section's rules warn about (anything that reads appearance turns the spotted ball into many objects), so a
patterned object can be counted part by part. Run through the shipped tool (`plan_c1_src_parity.py`), every fixture
routes to Florence-2, so the gate's control file (which fused LFM3 with Grounding DINO's count) is not what the tool
does under the fixture names: there the flat presence check zeroes the "petal" negatives before C1 runs, as it did
before C1 (the 2026-10-29 amendment in `count_gate_flat_lfm.py` reads flat controls under the literal names). Under
the literal names the shipped tool matches the gate file exactly (7/8 negatives, 9/10 positives, none zeroed), and on
all 28 queries LFM3 was asked its raw reply was byte-identical to the gate's.

**Parity**: all 231 round 33 and 300 round 35 cached replies give identical counts through the `src` parser and rule
(`tests/c1_lfm3_replay.json` keeps 25 of them), and 3 live round 33 items gave byte-identical answers.

**What moved with it.** `count_agreement` was re-measured against the fused count (user's choice of the handoff's
Option 2; `plan_c2_fused_agreement.py`, the original C2 rule committed before the run, each path on its own): photos
round 33, agree exact 85.6% (n 97) vs disagree 29.8% (n 47); flat round 35, 87.8% (n 131) vs 44.9% (n 69). Both pass,
so it now runs on flat images too. `count_reliability` for a count LFM3 made uses round 33/35 tables on present
objects (`plan_c1_reliability.py`). `possibly_more` and `crowd_range` stay relative to `detector_count` (user's choice;
they were calibrated on Grounding DINO). `query_image`'s count cross-check (`count_image`) stays on today's path: C1
was not measured inside `query_image`, and `query_image` itself did not change (ROUND34 failed).

## Counting is a separate tool from detection, and it is still not solved

`detect_objects`' region count was never a tally (see the `wing` and `sword blade` cases in
[README_DETAILED.md](../README_DETAILED.md#detect_objects-)), so `count_objects` routes "how many" elsewhere.

**Grounding DINO backs it, chosen by measurement rather than taste.** Moondream2's detect head held the job
first; both were built and benchmarked against the same cases before either shipped. They tie on eight shapes
separated (8) and touching (8), but Moondream collapses to **1** when those same *separated* shapes are asked
for as `pink circle` instead of `petal`, where Grounding DINO still returns 8 — the class-name sensitivity is
gone. It is also ~4x faster (2.1s vs 8.6s per call). Both pass the negative controls (one blob → 1, a rod → 1).

Grounding DINO returns one box around the whole arrangement *in addition to* the instances — 68% of the frame
when they are separated, and carrying the **highest** score, so a confidence cut removes the real instances
first. `grounding_dino.py` drops boxes that swallow most of the others' centres and reports
`group_boxes_dropped`. Without that filter every count is one too many.

**Tune counting against `benchmarks/`, never against one image.** The fixture suite draws its synthetic cases
programmatically, so their counts are exact by construction, and it includes eight negative controls that are
each exactly one object. Two settings were chosen from it and should not be nudged without re-running it:
the box threshold (0.25 → **0.15**) and the envelope filter's floor (4 → **3** boxes, since two instances plus
their envelope is only three). Together those took exact positives from 6/10 to 9/10 and mean absolute count
error from 1.07 to 0.10, holding all eight controls.

The sweep is also the clearest illustration of why this repo insists on negative controls. Thresholds of 0.125
and 0.10 score a **perfect 10/10 on positives** — and fragment a spotted ball into 3–4 objects and a rough-edged
rod into 2. Optimising on positives alone would have shipped exactly the failure mode the project exists to
avoid. 0.15 is the *lowest* threshold at which every control still holds, and that is the reason it is the
default.

**2026-10-12: `count_objects` now counts at 0.425 (`COUNT_BOX_THRESHOLD`), not 0.15.** 0.15 was right for the
fixtures and wrong for photos, where counts ran high. VisionBench sprint R picked 0.425 on the tune half of its
photo counts under the same rule (most exact counts with all 8 controls held). On 427 held-out counts it went
43.8% -> 61.8% exact (+18.0, CI 14.1 to 22.2), with the controls holding under both the "petal" and literal-name
prompts (positives 8/10 -> 7/10). `DEFAULT_BOX_THRESHOLD` stays 0.15 for every other Grounding DINO caller
(spatial relations, structured analysis's part crops, the defect probe's hand and face boxes), because those were
not re-measured. Gate 2 also showed SAM 3 cannot take over counting: on the literal-name controls it returns 0
boxes for "ball", "rod", "shape" and "blob" at every threshold.

**2026-10-15: `possibly_more` says when a photo count may be too low; `count` is unchanged.** VisionBench gate
C1 (`count_gate_c1.py`, Future_Ideas/archive/counting_plan.md) found the missed 2- and 3-object counts are undercounts whose
extra objects are mostly boxed just under 0.425, while lowering the floor overcounts single objects (a learned box
scorer that tried to tell them apart failed, 51.5 vs 57.3% on round 14). So `count_objects` reports the gap instead:
Grounding DINO's unreturned boxes in [`COUNT_RANGE_FLOOR` 0.18, threshold), each kept only if it is neither on (IoU)
nor inside a counted or accepted box at 0.5 (`analysis.possibly_more`), give `possibly_more: {upper,
extra_candidates, reliability}`. On 953 photo counts the truth lay in [count, upper] 78.6-79.4% of the time against
55.6-61.8% exact; when `upper` > `count` the truth was higher about half the time (38-58%), and when they are equal
it was too low only 7-14%. No negative control gets an extra. The boxes come from the same pass
(`candidates_floor` on `GroundingDino.detect_objects`); the server reproduced the gate's replay on 20 of 20 round 14
images. The user chose to ship it as a hedged hint.

**2026-10-16: `crowd_range` brackets crowds with SAM 3.** Grounding DINO's count runs low on crowds and SAM 3's
(`detect_objects`' model, at `CROWD_RANGE_SAM3_FLOOR` 0.3 with its NMS and envelope filter) runs high, so photo counts
at the default threshold carry `crowd_range: {low, high, sam3_count, reliability}` when either is at least
`CROWD_RANGE_SHOW` 4 (`analysis.crowd_range`). VisionBench gate K (`count_range_gate.py`; round 17, 160 fresh Open
Images crowds of 4-30, counted by the worker and blind-checked by the user, who agreed with its exact counts on only 18
of 25): truth inside 85.9% vs `possibly_more`'s 64.1%, +21.8 (CI 13.0 to 30.4), on every band from 4-6 to 21-30;
median width 0.61 of the count; shown on 17.5% of sprint R's counts of 1-3; on the user's own 27 counts 25 inside vs
18. One gate bug was fixed after the first score and recorded: its raw cache was not sorted by score, which NMS
depends on; sorting moved `possibly_more` 65.2 -> 64.1 and nothing else, and the server then reproduced the gate 12 of
12. Costs SAM 3's ~7 s on every photo count. The 0.3 was picked on sprint R's tune half by looking; changing it means
a fresh set.

**2026-10-20: on a generalist set the range is mostly a false alarm, not a crowd.** Phase 11 (2026-10-19) scored it
right on only 60.0% of the 16.1% of counts where it showed. Its cached count rows explain why: of 747 exact counts, 675
are single objects and only 13 are 4 or more, so at least 107 of the ~120 ranges shown were on 1-3 objects, where it
appears because one model overcounted. Where Grounding DINO itself said 4+ (39 counts), the truth was under 4 in 38 (a
planter as 5, a logo as 5, a pie chart as 4; many are JPEG screenshots and charts, which take the photo path). On the 13
real crowds Grounding DINO was low 12 times and never high, gate K's pattern, too few to re-measure its 86%. The tool
description now says its appearance does not mean a crowd. The exact non-crowd figure (about 55-60%) would need SAM 3
re-run on phase 11's count images; it would not change the wording, so it was not run.

**2026-10-21: flat-image counts drop Florence-2's group box too.** Flat images (synthetic shapes included) count on
Florence-2's grounding head, which returns a box around the whole arrangement besides the instances, and only the
Grounding DINO path dropped it: eight separated petals counted 9 on the live server, and the "9 of 10 fixtures" in the
tool description dated from before flat routing (the fixtures were 0 of 10 exact). `count_objects` now passes
`drop_group_box=True`, applying the same rule (`geometry.envelope_indices`, moved there from `grounding_dino` so the
torch-free path can use it). VisionBench `flat_count_envelope.py`: fixtures 0 -> 5 of 10 exact with all 8 controls
held; phase 11 flat counts 46.6 -> 54.4% exact (MAE 1.04 -> 0.75); confirmed on round 13's 187 fresh flat counts,
47.6 -> 50.8% (MAE 1.08 -> 0.84). Dropping exact duplicates first (Florence-2 has no NMS; a banner went to 0 on
phase 11) tied on round 13 and was not shipped. Still wrong: touching or overlapping shapes merge into one Florence-2
box (rings of 8 touching discs count 1), and nested shapes (concentric circles) lose the outer ones.

**2026-10-27: a box that is a part or near-duplicate of another counted box is dropped, on both paths
(counting plan Track 1A/4A, `geometry.nested_indices`, applied in `count_objects` and the batch `count`).** In score
order (Florence-2: output order) a box IoU >= 0.55 with a kept box goes; then a box 90%+ inside a larger kept one
(and under 0.85 of its area) goes, unless that larger box holds 2+ barely-overlapping nested boxes, which makes it
the group box that goes instead. VisionBench `count_gate_track1.py` (six variants, rule fixed before scoring, all sets
seen): 709 -> 782 exact of 1,243 (+5.9, CI 4.4 to 7.3), phase 11 photos 60.9 -> 65.4%, phase 11 flat 54.4 -> 68.9%,
round 13 flat 50.8 -> 68.4%, all of it single objects; multi-object COCO -1.4, round 14 -1.0; every control and
fixture positive held on both paths; server parity 1,297 of 1,297. A concentric exemption scored lower. The same
day, by the user's decision: SAM 3 runs for `crowd_range` only when `possibly_more.upper >= 3`
(`CROWD_RANGE_RUN_UPPER`; round 17 replay 85.9 -> 80.4%, 428 of 644 phase 11 photo counts skip it), and `consensus`
is opt-in, with `separable` always reported (on phase 11 the count was right 43% when the dense-region tally agreed
and 66% when it disagreed). Round 26 is the fresh confirmation for all three
(`Future_Ideas/archive/Counting_Improvement_Plan.md`, Section 0).

**2026-10-28: LFM2.5-VL may move a photo count by one step (`lfm_check`, default on; `analysis.lfm_count_check`).**
At the default threshold only, after `possibly_more`/`crowd_range`: a count of 1 whose box scores under
`COUNT_CHECK_WEAK` 0.6 becomes 0 when `app.answerer` answers "no" to `COUNT_CHECK_PRESENCE` (V1w); a count of 0 with a
distinct candidate in [0.18, threshold) becomes 1 (the best candidate) when `COUNT_CHECK_COUNT` parses to 1+ *and*
presence says "yes" (P1). Nothing else changes `count`; `detector_count`, `count_basis` and `count_check` (replies, or
`skipped` when LFM cannot load or is refused for memory) report it. Gates 1b/1c on seen sets (counts 61.2 -> 70.3%,
absent non-zero 34.6 -> 17.5%, controls 16/16), Gate 2 on fresh round 26 (227 photo counts; 1-5 exact 63.9 -> 68.1%,
CI 0.8 to 8.4; hard negatives non-zero 74.5 -> 69.1%). LFM alone rescuing zeros (Gate 1) failed the absent rule
(34.6 -> 43.1%); the presence question is what makes the rescue safe. VisionBench `count_lfm_parity.py`: the server's
function reproduces the gates' decisions from their cached replies on 1,696 of 1,696 rows, and live replies match the caches 8 of 8. The prompts,
0.6 and the reply parsing were fixed before the gates; changing any of them means a fresh set. Hard negatives are the
open gap: Grounding DINO still counts a verified-absent object about 7 times in 10.

**2026-10-30: on flat images LFM2.5-VL can zero any count (`lfm_check`; `analysis.lfm_flat_check`, F3).** On a
Florence-2 count (`detector == "florence2"`, routed or `clip_art=true`), any count of 1+ becomes 0 when `app.answerer`
answers "no" to `COUNT_CHECK_PRESENCE` (all boxes to `vetoed_boxes`); a zero is never raised. Florence-2 has no scores,
so there is no weak-box guard to lean on. Phase 8 screen on seen flat sets (`count_gate_flat_lfm.py`: absent 0 -> 87%,
counted 55.4 -> 53.8; its controls first failed only on "petal" names and were re-run with literal names, 18/18
unchanged), then Gate 5 on fresh round 28 (`count_gate5_round28.py`, 103 flat images, the user's blind check 34 of 38
agreeing): absent answered 0 1.9 -> 89.3% (CI 80.6 to 93.2), counted exact 34.8 -> 34.8%, controls unchanged. Parity
(`count_flat_lfm_parity.py`): 1,045 of 1,045 cached decisions, live 8 of 8. **Round 28 exposed the flat path's own
weakness: exact counts of present objects 34.8%** (77% at 1, 26% at 2-5, 0% at 6+) on screenshots, game UI and charts,
against 68.4% on round 13's simpler flat images. `clip_art=true` on a photo also gets the check; that case was not
measured. The guarded photo veto (V2g, t = 0.6) was not taken to a fresh round: the user chose not to (plan 0.16).

**The honest negative result: the flower is not counted by anything here.** `tests/sample.jpg` — a paper flower
with overlapping petals — returns 1 from *every* approach tried: Florence-2 grounding, Moondream's detect head,
Grounding DINO (at every box threshold down to 0.10), the `count_lobes` outline measurement, SAM2 in
segment-everything mode (one mask for the whole flower), and a CIELAB interior-colour experiment.

Two measurements explain it, and together they close the case. Its silhouette has **solidity 0.984**, so the
outline is essentially a smooth disc — nothing there. And its interior colour boundary strength is **0.87**,
barely above a plain textured blob's 0.52, because the petals are pastel and low-contrast; the interior
experiment returns 1 even with its validity gate disabled entirely, so that is an absence of signal rather than
a threshold rejecting one. See `benchmarks/interior_structure.py`, which is kept *only* to make this
reproducible. Don't spend another pass on silhouettes, detectors, or colour for this image.

That experiment also failed the controls it had to pass: a striped ball came back as **7** objects and a
four-colour logo as **4**. Interior colour cannot distinguish a pattern from a group of parts, and fixing that
would still not deliver the flower, because the contrast is not there to begin with.

**CountGD was ported and measured, and is worse than what ships.** It was the counting plan's recommended
candidate, and the port turned out easy: its checkpoint is Grounding DINO Swin-B plus a single 1x1 conv for
visual exemplars, so HF's own conversion mapping loads it onto stock `GroundingDinoForObjectDetection` with zero
substantive missing keys, CPU-only, no compiled ops — none of the GCC/CUDA/Python-3.9 apparatus its repository
demands. On identical fixtures it scores 8/10 positives against 9/10, holds **4 of 8** negative controls against
8/8, and triples the mean count error. It misses a rough-edged rod entirely (0 objects), and the flower comes
back as 11, 4 and 5 at three resolutions of the *same image* — a spread that is noise, not a count. Rejected;
see `benchmarks/countgd_spike.py`, which is kept only to make that reproducible. **Tried again on real crowds
2026-12-24** (VisionBench `countgd_crowd_screen.py`, rules `acb28e0`): in place of the shipped count on the 64 photos where
`crowd_range` shows, exact fell 40 -> 34 and mean error rose 1.45 -> 2.95 (4 mangoes counted as 85). Closed there too.

**Tiling and exemplar prompting were also tried, and fail the same way.** Tiled inference (2x2 and 3x3
overlapping crops, merged by IoU) buys one point on the heavy-overlap case and costs 5-12x the latency while
dropping to 7/8 and then 5/8 negative controls. CountGD's visual-exemplar path, reimplemented onto the HF graph,
breaks five of six controls. See `benchmarks/tiling.py` and `benchmarks/countgd_exemplar.py`.

**All four rejected approaches failed in exactly the same place, and it is worth naming.** Interior colour,
tiled crops, and exemplar matching each raise recall by attending to sub-object detail — and each one turns the
**spotted ball**, a single object covered in high-contrast spots, into many objects: 6 at 2x2 tiling, 15 at 3x3,
and 31 with an exemplar. Any future method that zooms in, matches appearance, or reads interior contrast will
meet the same wall. A spot, a stripe, a logo segment and a petal are the same thing to a detector; what
separates them is knowing what the object *is*, which is the calling model's job and not a measurement this
server can make. Test any new idea against `neg_spotted_ball` first — it is the cheapest possible disproof.

One trap the text-only spike recorded is worth knowing generally: **safetensors deduplicates shared tensors.** CountGD's
six `bbox_embed` heads are stored once with the aliases in `__metadata__`, so a naive `load_file` leaves 66
decoder box-head tensors missing and randomly initialised. HF ties those weights, so the outputs looked fine
anyway — restore aliases from the metadata before converting any checkpoint, and check *substantive* missing
keys rather than trusting that inference produced plausible numbers.

Two rules follow, both stated in the tool's own MCP description because a calling agent reads that and not this
file. A low count on something expected to be many means *"could not separate them"*, not a tally. And `count`
is never rewritten by the silhouette check — `count: 1` beside `silhouette.lobes: 8` reports two methods
disagreeing, which is information, rather than hiding one behind the other.

The Moondream pin still moved `2025-01-09` → `2025-06-21` (`src/fusion_vision_mcp/moondream.py`) and stays there
for `query_image`: it fixed a measured *self-consistency* failure, where asked to count the petals in
`tests/sample.jpg` the old pin answered 12 then listed 6 colors for them, and the new pin answers 10 and lists
exactly 10.

## `spatial_relations` takes the caller's boxes (P6, 2026-12-23)

Ergo's CV plan, step 1 (`Future_Ideas/archive/Ergo_CV_Quality_improvment.md`, R.4 and R.5). `locate_related` keeps the
best-scoring box per name, so a second instance of the same thing can be measured instead of the one meant: on round
12, all 23 separate pairs wrongly called touching had located a wrong instance. The P5 screen had already failed to pick
better automatically (distractor contacts 51 -> 53 of 67, false touch 23 -> 27 of 53).

VisionBench `p6_oracle_boxes.py` (rules `51df035` before the run, result `8431035`) gave SAM2 the labelled boxes:

| Arm | Contacts (106) | with a distractor (67) | one of each (39) | Separate called touching (53) |
| --- | --- | --- | --- | --- |
| Shipped | 88 | 51 | 37 | 23 |
| Correct boxes | 99 (+10.4, CI 4.7 to 17.0) | 62 | 37 | 5 |
| Edges moved up to 10% (reported only) | 91 | 60 | 31 | 4 |

All four rules passed, the last exactly at its limit of 5. It is an upper bound on seen photos. Shipped as the opt-in
`boxes` argument on the user's decision; ship parity `p6_ship_parity.py` 159 of 159 (rules `3bc3962`).

## `spatial_relations` measures; it does not judge

`spatial_relations` (Grounding DINO boxes → SAM2 masks → `geometry.py`) reports numbers and deliberately stops
there. That split came out of testing, not taste: Moondream answered a plain "describe anything wrong in this
image" with a flat `"None"` on six different images that all contained a real, human-visible defect, and closed
yes/no questions gave the *same* answer across genuinely different images often enough that the answer was
clearly a default rather than an observation. A small VLM does not reliably supply that judgement. The calling
model does — and what it cannot do is measure, so that is what the tool provides.

**Locating the named objects doesn't reliably use color to discriminate, and this was found the hard way.** A
usage-quality pass (2026-08-26) built a synthetic scene with one red, one blue and one green circle and asked
`spatial_relations` for `['red circle', 'blue circle', 'green circle']`. Every query returned the *same three
boxes* — the detector (both Florence-2's grounding head and Grounding DINO were tested; both do this) found
"circle" and largely ignored the color word. The relations computed from that were nonsense: "red circle" vs
"blue circle" came back `overlapping` with `a_inside_b: 1.0`, because both labels pointed at the same physical
region compared against itself.

What made this fixable: the correctly-matching box scored highest for its own query, every time, in every test
run (5/5 on the color case, plus the pre-existing size-disparity case in `spatial_containment.png`). Switching
the detector from Florence-2's `detect_objects` (no per-box confidence available) to Grounding DINO (which
already backs `count_objects` and does carry scores) and keeping only the single best-scoring match per
requested name turned that ranking signal into a real filter. Verified end-to-end through a freshly spawned
server on both fixtures: three distinct, correctly-colored boxes with clean `touching`/`separate` relations, and
`b_inside_a: 1.0` on the containment case with no more self-comparison noise. Regression tests:
`test_spatial_relations_discriminates_same_shaped_objects_by_color` and `test_spatial_relations_measures_containment`
in `tests/test_server.py`, against `tests/spatial_touch_separate.png` and `tests/spatial_containment.png`.

The real cost of this fix: `spatial_relations` now assumes **one instance per requested name**. A scene with two
swords and you ask for `'sword'` twice gets you the same single best match twice, not two different swords —
give them distinguishing names, or use `count_objects` for an actual tally. This wasn't a real regression so
much as making an already-fuzzy assumption explicit: the tool never had a principled way to pair multiple
same-label instances (it just returned everything and computed every pairwise relation), so this trades that
loosely-defined behavior for one clear, documented rule.

**A companion finding from the same pass turned out not to be a bug.** `score_aesthetics` scored a crisp flat
vector-style graphic and a heavily blurred, noised version of it almost identically (4.19 vs 4.16). Re-run on an
actual photograph (`tests/sample.jpg`) at four blur levels, the score dropped monotonically (5.23 → 4.40 → 4.08
→ 3.95) — blur sensitivity works fine within the tool's already-documented scope ("rates photography, not fine
art"). The flat-graphic test was invalid, not the tool; see the `score_aesthetics` section of
`README_DETAILED.md` for the numbers. Recorded here so it isn't re-investigated as if it were still open.

Two things follow for anyone extending this:

- **Prefer aggregate statistics over a mask to fine topological derivatives of one.** Overlap fractions,
  distance transforms, principal axes and per-band centroids all average over many pixels and were stable on
  real photographs. Skeleton-based measures were tried first for curvature and for counting branch tips: both
  produced *inverted* results on real images, because `skeletonize` on a rough silhouette turns bark-level
  texture into spurious branches. `geometry.straightness` gets its centreline from band centroids for exactly
  this reason.
- **Validate any new metric against a negative control, not just a positive one.** Every check in `geometry.py`
  was measured on a known-good image as well as a known-bad one; two candidate checks were dropped precisely
  because the "good" case scored worse than the "bad" one, which a positive-only test would have hidden.

`geometry.py` is pure numpy/scipy and is unit-tested against synthetic masks in `tests/test_geometry.py`, so
its behaviour can be checked without downloading a model.

## v0.6.0: four tools got an opt-in flag that surfaces unreliability instead of hiding it

Four gaps against Claude's native vision were tracked as open: `caption` misreading embedded text (this
project's own banner logo came back "FusionVisionMP"), `query_image` on open-ended judgment (documented flat
"None" on six images with real defects), `count_objects`/`detect_objects` on overlapping cases (the flower — see
above), and `score_aesthetics`'s photography bias. None of these are fixable locally — a caption head that
paraphrases can't be made to transcribe, a small VQA model can't be made to reason reliably, a detector with no
notion of object identity can't separate a spot from a petal, and a CLIP head trained on photographs can't be
retrained into a fine-art critic without new weights. What shipped instead, on all four existing tools with no
new tools and no new models: an opt-in parameter that either cross-checks the unreliable output against a second
signal, or surfaces the disagreement instead of masking it. Same philosophy as the "`spatial_relations` measures;
it does not judge" section above — measure and flag, don't paper over.

- **`caption(verify_text=true)`** also runs Florence-2's `<OCR_WITH_REGION>` head and returns verbatim
  `text_regions` alongside the caption. Re-verified live against the actual `FusionVisionMCP-Dark.jpg` banner:
  the caption still reads "FusionVisionMP" (the head itself is unchanged and still wrong), but `text_regions`
  correctly returns `[{"text": "FusionVisionMCP", "box": [562, 211, 1493, 300]}]` in the same call. This closes
  the gap of having to guess or make a second blind call, not the gap of the caption head misreading text.
- **`query_image(check_consistency=true)`** asks a rephrased control question and returns
  `{answer, control_answer, consistent, confidence}`.
- **`count_objects(consensus=true)`** (default on until 2026-10-27, opt-in since) adds a `dense_region_caption`-based second opinion and a
  `separable` flag reading `count` against the silhouette's `by_distance`/`by_radial`/`agreement` fields.
- **`score_aesthetics`/`critique_composition`(`style_context=true`)** classifies the image's medium via
  zero-shot CLIP (16 style prompts, reusing the already-loaded aesthetic backbone) and returns it alongside the
  score, so a non-photographic result is read with the documented caveat instead of as an absolute verdict.

**Both of the first two shipped once already wrong, and both were caught by testing against the specific
documented case rather than a generic unit test.** `separable` originally read only `by_distance` (the
silhouette's `lobes` field), so on the flower/petal case — the canonical example the flag exists to catch — it
returned `separable: "yes"` sitting directly next to `consensus.agree: false` in the same response: two fields
in one payload contradicting each other. The fix makes `by_radial` (the rosette-specific angular-harmonic
estimator) and `agreement` load-bearing: `by_distance=1, by_radial=8, agreement=false` — a detector collapse the
outline's angular structure still catches — is now the one case documented to return `"no"`. Separately,
`_vqa_consistency` originally scored `confidence: "low"` only when both answers reduced to the *same* short
default token (e.g. "None"/"None"); asked to "describe anything wrong" on `tests/sample.jpg`, one answer invented
a missing centerpiece and the control answer said nothing was wrong — a direct, substantive self-contradiction —
and the original logic scored that `"normal"`. Fixed so `confidence` is `"low"` whenever the two answers
disagree, not only when they agree on a default. The lesson both cases share: a flag meant to catch a known
failure mode has to be tested against that exact failure mode, not just checked for producing *a* valid-shaped
value — the original `count_objects` test only asserted `separable in ("yes", "no", "unknown")`, which the buggy
version also satisfied.

**What this does and does not buy.** All four are opt-in (default `false` except `count_objects`'s `consensus`,
which is cheap and on by default) and none of them make the underlying model more capable. They convert a
silent wrong answer into a flagged one a calling agent can act on — decline to trust it, fall back to
`spatial_relations` or its own reasoning, or ask the user. That is the ceiling for what a local model stack can
do about a gap that is genuinely about semantic understanding rather than measurement.

## v0.8.0: The "Agentic Implementation" Refactor (Sprints 6–16)

Sprints 6 through 16 shifted the project from raw model wrappers to "agentic" capabilities—making the server smart enough to route, measure, and cross-check its own answers rather than just passing VLM hallucinations through to the user.

**The Routing Cascade (Sprint 5) & Adaptive Thresholding (Sprint 6)**
We needed `count_objects` to handle both real photographs and flat vector art without the caller explicitly passing `clip_art=True`. We originally tried zero-shot CLIP (SigLIP2, Sprint 4) for domain routing, but found it confidently misclassified real photographs as clip art. The fix was model-free (Sprint 15): a simple pixel-statistics check (unique RGB colors per 1,000 pixels) cleanly separates the two domains.
Similarly, `count_objects` using Grounding DINO on photographs originally used a static threshold (`0.30`). On dense scenes (like a flock of birds), it failed entirely. Sprint 6 introduced adaptive thresholding: it sweeps the threshold down to `0.10` if no boxes are found at `0.30`. This introduces a known risk (the "danger zone" of hallucinated boxes), so it is strictly gated: the lower thresholds are only accepted if `score_aesthetics` (or rather, its internal confidence) confirms the image is actually densely populated. We measure, we don't blindly lower the bar.

**Specialist OCR & Text Fusion (Sprints 7 & 8; specialist replaced in v0.8.1)**
Florence-2's caption head paraphrases and misspells text in the image, so `caption(auto_verify_text=true)` scanned
the generated prose for signage words and, if it found any, cropped and upscaled those regions, cross-checked them
against a specialist OCR model, and substituted the verbatim text back into the caption.

**Retired 2026-10-15.** Once every caption ended with the `ocr` engine's `Visible text` line (2026-10-10), the
reliable text was already in the caption. VisionBench `caption_text_recheck.py` re-measured it on 60 phase 11 text
images: key text phrases 52.9% -> 52.9% (+0.0), firing on 73% of them, median 31.6 s against 14.5 s. The parameter,
its caption-wording trigger (`textmatch.contains_likely_text`) and the crop-and-upscale re-read are gone;
`verify_text` (Florence-2's text regions, `corrections`, `caption_corrected`) is unchanged, its `text_consensus`
now comparing the caption with Florence-2 alone (`agreeing_sources` 1 or 2; it never had the third reading). Nothing
outside this machine called it: the server is not in the MCP registry.

The specialist was originally `ibm-granite/granite-docling-258M`, then **EasyOCR** (`easyocr_engine.py`), and
from 2026-09-29 the `ocr` engine, PP-OCRv6 English (see the `ocr` section above). The `granite_docling`
module is gone. If you find a reference to Granite-Docling anywhere, it is stale — two
test files importing the deleted module survived the swap and broke `pytest` collection outright until v0.8.2.

**Ground-Truth Suites (Sprints 15 & 16)**
We historically relied on synthetic, geometric fixtures. We realized this was a massive blind spot. We pulled 35 real photographs from COCO val2017 and 24 from Open Images v7 into `benchmarks/`. Every structural change is now regression-tested against real-world complexity, not just white backgrounds.

**Technical IQA & Reasoner (Sprints 11 & 12)**
We needed to split aesthetics into `photographic_aesthetic`, `technical_quality`, and `artistic_judgment`.
- `technical_quality` uses MUSIQ via ONNX. We chose MUSIQ over CLIP-IQA because it produces a native 0-100 score and uses 20% less memory, and we siloed it behind an `[iqa]` optional dependency so we don't force ONNX binaries on everyone.
- `artistic_judgment` uses `VisionReasoner` (`reasoner.py`), an optional Ollama-backed LLM backend. A strict invariant here: the LLM is allowed to interpret, but it is explicitly forbidden from silently overriding direct physical measurements (like object counts). The code discards LLM-fabricated measurements and re-attaches the raw deterministic ones.

**Structured Visual Inspection (Sprint 10)**
VLMs are notoriously blind to generative AI artifacts (e.g., humans with 3 arms). We built `structured_analysis` into `query_image` to physically measure anatomy using Grounding DINO (`person`, `arm`, `leg`, etc.) and evaluate against physiological ratios (e.g., `arm > persons * 2 + 1`). If the ratio fails, it raises an `Anomaly` backed by a physical `Observation`, overriding the VLM's hallucination. (Sprints 17-19 later refined this by enforcing strict part-to-person association and bounding-box deduplication to ensure the anomaly flags aren't just detector noise).

**2026-10-06: the part count no longer raises anomalies; a learned probe does.** Measured on VisionBench's
user-reviewed round 7 (149 images, 49 defective) the part count flagged 38.8% of defective images and 30.0% of
clean ones, near chance, and 47 of its 69 anomalies were leg counts. It can only say "too many", so a fused or
misshapen hand passes it. `defect_probe.py` replaces it as the anomaly signal: every Grounding DINO `hand` and
`face` crop (padded 20 px) is embedded with the CLIP ViT-L/14 `score_aesthetics` already loads, and a logistic
regression trained on round 7's reviewed crops scores it (`data/defect_probe.json`, written by VisionBench's
`probe_rounds_7_9.py --round7-only`, threshold set on round 7 alone at 85% specificity). The part count still
reports an over-count as a `detector` observation.

Three things were load-bearing, each measured:

- **Train on the reviewed rounds, not SynArtifact.** The published probe (AUC 0.88 on SynArtifact, one generator)
  scored round 7 at image AUC 0.65 and rated real photos as *more* defective than defects -- it had learned a
  generator's look. Trained on round 7 it reached 0.885 on the held-out round 8; adding SynArtifact made it worse.
- **The embeddings must be the unnormalised `image_embeds`**, which is what `Aesthetic.image_embeddings` returns
  (`get_image_features`), not the normalised features the aesthetic head uses. Parity with the training
  embeddings was checked to 4e-6.
- **Round 7 is training data now.** Measure the shipped tool on what the probe never saw: VisionBench
  `ai_defect_e2e.py` (round 8, phase 10, phase 11; 95 images). There, defective images flagged went 41.9% ->
  59.7% and clean images left alone 72.7% -> 66.7%. Specificity is the open gap.

**2026-10-08: retrained with the user's crop calls; more data stopped helping.** The user called every round 7
crop the defect boxes did not cover (216), and re-graded phase 11 themselves (the e2e set is now 94 images, 47
defective). Retrained on round 7's boxes plus those calls (261 defect, 772 clean crops): 72.3% of defective images
flagged and 63.8% of clean left alone, against 63.8% / 63.8% for the first probe on the same 94 images (image AUC
0.720 -> 0.741). VisionBench `ai_defect_rescore.py` re-scores the e2e set from cached boxes and embeddings, so a
candidate probe is checked in minutes rather than a two-hour server run. Adding round 9 (246 user-graded Stable
Diffusion 1.x images) made it *worse* on the unseen images (51.1% / 76.6%, AUC 0.699) while its own CV looked
fine, so the CLIP crop probe has plateaued: the next gain has to come from what the probe looks at (a different
backbone, landmarks), not from more of the same labels.

**2026-10-09: the probe reads DINOv2-large, not CLIP.** Same crops, labels and training rule; only the features
changed (`dinov2.py`: CLS token + mean patch token, 2,048 floats; `data/defect_probe.json` names its backbone).
Chosen on VisionBench round 10, 299 user-graded images from six generators no probe trained on (DALL-E 2,
Midjourney, RealVisXL, SDXL base, FLUX.2 Klein, SANA; 154 defective), by a rule committed before the run
(`defect_round10.py`, a5efb20): image AUC 0.686 vs CLIP's 0.612, +0.074 with a 95% interval of 0.013-0.135. At
each probe's own threshold: 44.8% of defective images caught, 84.1% of clean left alone, against 47.4% / 68.3%.
MediaPipe landmarks were tried too and gave nothing on hands (landmarked on 17% of crops, defective or not).

Four things to know:

- **Feature parity is load-bearing.** The probe was fitted to the slow `AutoImageProcessor` in float32; the server
  matches the research features to 7e-6 (probe scores to 3e-6). Don't switch to the fast processor or fp16
  without re-checking.
- **It is a new model in memory**, ~1.2GB, loaded only by `structured_analysis` when a hand or face is found and
  idle-released like the rest. CLIP is no longer loaded by `structured_analysis` at all.
- **Rollback is a data-file change.** `inspection._probe_features` reads the probe file's `backbone`: a CLIP probe
  file (or one without the field) still runs on CLIP.
- **DINOv2-base is the open question.** It scored as well on round 10 (0.709) at a quarter of the size, but it
  was not the candidate named before the run, so it waits for a fresh test set rather than being picked after
  seeing results.

## Tool descriptions and outputs trimmed for release (2026-12-24)

Descriptions went from 92,852 to about 45,000 characters (15 tools), on the user's approval of all four decisions in
`Future_Ideas/archive/Release_Tool_Contract_Plan.md`. No model, threshold or prompt changed.

- **`separable` and its companions removed.** On the cached C4 rows (`absent_c4_rows.jsonl`, non-zero counts): "no" wrong
  for 17 of 23, "yes" right 60 of 79, "unknown" right 85 of 101; a "measured tally" label on 31 of 68 counts of absent
  objects. C4's own figures, which the old descriptions quoted: `detect_objects` boxed 21.0% of 229 checked-absent objects
  and found 84.3% of present ones; `count_objects` 29.7% and 94.8%; `query_image` said yes to 41.9%.
- **Tool-choice check** (approved; expected tools and arguments fixed before the run): 40 requests, one run per arm, with
  isolated fresh models that saw only the tool list. Old and new descriptions both scored 40 of 40 on Sonnet 5.6 and on
  Haiku 5.5. A ceiling: it shows nothing was lost, not that the new text is better.
- **Same measurements.** 11 fixture calls replayed on the old and new code: every kept field equal apart from rounding, the
  only differences the removed and reworded fields and `same_box` on the flower/zebra pair. Text size fell 30-60%.
  71 of the 107 live-server tests (every one touching a changed tool) and all 901 fast tests passed.
