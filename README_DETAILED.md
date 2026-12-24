# FusionVisionMCP

> **🚧 Work in progress — not ready for use.** This project is still being built out and is not
> published as a release. Nothing here is stable yet; expect breaking changes without notice.

[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Python Application](https://github.com/Whoawhen/FusionVisionMCP/actions/workflows/python-app.yaml/badge.svg)](https://github.com/Whoawhen/FusionVisionMCP/actions/workflows/python-app.yaml)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![GitHub License](https://img.shields.io/github/license/Whoawhen/FusionVisionMCP)](https://github.com/Whoawhen/FusionVisionMCP/blob/main/LICENSE)

An MCP server fusing [Florence-2](https://huggingface.co/florence-community/Florence-2-large),
[Moondream2](https://huggingface.co/vikhyatk/moondream2), [SAM2](https://huggingface.co/facebook/sam2.1-hiera-small),
[Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny) and a
[CLIP](https://huggingface.co/openai/clip-vit-large-patch14)-backed
[LAION aesthetic predictor](https://github.com/christophschuhmann/improved-aesthetic-predictor) into one
computer-vision toolset. Originally derived from
[jkawamoto/mcp-florence2](https://github.com/jkawamoto/mcp-florence2) (MIT), which provides exactly three
tools — `ocr`, `caption`, `process` — all against Florence-2; this is no longer a fork of it, though its
copyright notice stays with what remains of its code. Everything else was added here: Florence-2's other
task heads exposed as their own tools (`detect_objects`,
`dense_region_caption`), Moondream2 for open-ended visual question answering (`query_image`, since Florence-2 has
no VQA head), Grounding DINO for instance counting (`count_objects`, since Florence-2's grounding head's region
count is not a tally), a CLIP/LAION aesthetic scorer (`score_aesthetics`), a batch dispatch convenience
(`batch_analyze_images`), and configurable memory release. Two tools aren't just a new model wired in: no model
here answers "does this actually touch that" on its own, so `spatial_relations` is built from Florence-2 boxes,
SAM2 masks, and a from-scratch geometry module; and no model combines localization, framing, and a quality
score into one answer, so `measure_framing` combines Florence-2, a rule-of-thirds geometry function, the
aesthetic predictor, and (for low-scoring images) Moondream2. See the tags on each tool below.

**Legend:** 🔼 inherited from `mcp-florence2` · ➕ added here (wraps a model already in the
stack) · ✦ novel (new capability — see [spatial_relations](#spatial_relations-) and
[measure_framing](#measure_framing-)).

You can process images or PDF files stored on a local or web server to extract text using OCR (Optical Character
Recognition), generate descriptive captions summarizing the content of the images, locate named objects and
return their bounding boxes or centre points, caption every salient region, ask free-form questions about an
image, and rate how aesthetically pleasing an image looks.

Florence-2 handles captioning, OCR, detection and grounding. Moondream2 backs the `query_image` tool, because
Florence-2 has no open-ended visual question answering task. Grounding DINO backs `count_objects`, because a
sequence-emitting grounding head cannot produce a reliable tally and is sensitive to how the object is named.
SAM2 backs `spatial_relations`, because bounding boxes cannot answer questions about contact or containment.
A CLIP ViT-L/14 backbone plus a small trained head backs `score_aesthetics`, because none of the other models has
any notion of how good an image looks.

Each model loads on first use and is released independently, so a request only pays for what it needs: OCR never
loads Moondream2, SAM2, Grounding DINO, or the aesthetic predictor. Weights are not bundled in this repository — the CLIP backbone
downloads from the Hugging Face Hub on first use and is cached locally by `transformers`, the same as any other
Hugging Face model; the small aesthetic head downloads separately from a pinned commit of its original GitHub
repository and is cached locally after the first request, with its checksum verified on every download.

Every default model is loaded at a fixed commit, so a later change to its repository does not reach you until a new
release of this server has checked it. A model you choose yourself with an option such as `--model` follows that
repository's latest version. Only Moondream2 runs Python code from its repository, at a fixed commit. That also applies to
whatever `--moondream-model` and `--moondream-revision` name, so point them only at a repository you trust.

> **`ocr` handles every kind of text, and there is no longer a second path.** This used to be a routing
> decision: Florence-2's OCR head was built for dense printed text and would confidently misread stylized,
> cursive or low-contrast text (watermarks, logos, signage) rather than fail visibly, so that kind of text
> was sent to `query_image` instead. EasyOCR replaced that head and handles both cases, and it returns a
> per-span confidence score the old head could not. Send text to `ocr`; `query_image` paraphrases rather
> than transcribing, so it is not an OCR fallback. **An image with no text returns an empty result, and
> that is the correct answer** — this repository's own test suite once asserted the opposite and was
> pinning a hallucination.

## Installation

Clone the repository, install it with `uv`, and point your client at the checkout: the
[Quick start](README.md#quick-start) has the commands and ready-to-paste configs for Claude Code and JSON-configured
clients (Claude Desktop, Cline, Cursor, VS Code, LM Studio). Problems: [docs/troubleshooting.md](docs/troubleshooting.md).

Don't install straight from git with `uvx --from git+https://github.com/Whoawhen/FusionVisionMCP`. That installs no
PyTorch (it is behind the `cpu` / `cu130` extras), and it ignores the project's PyTorch index and OpenCV override,
which only apply when `uv` runs inside the checkout.

The `.mcpb` bundle on the [Releases](https://github.com/Whoawhen/FusionVisionMCP/releases) page is v0.8.2
(2026-09-17) and predates LFM2.5-VL, SAM 3 and PP-OCRv6.

### [goose](https://block.github.io/goose/)

In `~/.config/goose/config.yaml`, with your checkout's path:

```yaml
extensions:
  fusionvision:
    name: FusionVisionMCP
    cmd: uv
    args: [ --directory, /path/to/FusionVisionMCP, run, fusion-vision-mcp, --memory-mode, standard ]
    enabled: true
    type: stdio
```

For more details, see [Using Extensions | goose](https://block.github.io/goose/docs/getting-started/using-extensions#mcp-servers).

## Tools

Every tool that takes `src` (and `batch_analyze_images`, for each of its `srcs`) also takes `pages`: PDF pages
to process, numbered from 1, in the order given (e.g. `[3, 1]`). Omit it for every page. A plain image has one page,
so only `[1]` is accepted there, and a page out of range is an error that states the PDF's page count. URLs and network
shares work only when the server was started to [allow them](#where-images-may-come-from). A URL is read as
a PDF when its Content-Type says so (parameters such as `; charset=` ignored) or its body starts with `%PDF-`; a URL
body stops at 100 MB or 120 seconds. `measure_framing` and `spatial_relations` use one page, the first in `pages`; `compare_with` always uses the reference's
page 1. When that input is a PDF of more than one page, the result says which page was used: `assessed_page` and
`assessed_page_count` on both (`measure_framing` on both sides of its comparison), `reference_page` and
`reference_page_count` on each `score_aesthetics(compare_with=...)` entry. Single images and one-page PDFs are
unchanged.

Images are read as you would see them: turned upright when the camera recorded a rotation (boxes are in the upright
image's pixels), transparency put on white (or on black when the artwork's edges are nearly white), and 16-bit images
scaled to 8 bits. A TIFF with several pages works like a PDF, `pages` included.

Images can be PNG, JPEG, WebP, GIF, BMP, TIFF, AVIF or ICO, recognised by their content. Other formats (JPEG 2000, PSD,
EPS, TGA and so on) are refused: convert them first. One image may have at most 178 million pixels, and the pages asked
for from one PDF at most 500 million together (about 1,000 Letter pages); ask for a larger PDF in parts with `pages`. A
question may have at most 2,000 characters.

### ocr 🔼

Process an image file or URL using OCR to extract text. The tool name is inherited from `mcp-florence2`, but
nothing under it is: Florence-2's `<OCR>` head was replaced by EasyOCR, and column splitting and per-span
confidence scores were added here.

> **Multi-column layouts are detected automatically.** A page laid out in side-by-side columns (a form, meeting
> notes, a resume) breaks naive raster-order OCR: reading strictly left-to-right interleaves unrelated fields
> from different columns. `ocr` finds the column gutter (a blank vertical strip, pure numpy/PIL, no model call)
> and OCRs each column independently before joining the results in reading order. A ruled divider line down the
> real gutter doesn't defeat this, and a page's own title/heading can't mask a gutter that starts below it. A
> table's column gaps don't trigger a false split — see `src/fusion_vision_mcp/layout.py` and `docs/history.md` for
> the measured case that motivated this and the negative controls it holds.
>
> **v0.7.1: a short paragraph of small text no longer gets false column splits.** A dense, small-font single
> paragraph was previously scrambled into word fragments — not a legibility problem (Florence-2 reads the
> original text correctly on its own), but a column-detector false positive: with only two real text lines
> landing in the analyzed page body, word-gaps coincidentally lined up closely enough to look like column
> boundaries, producing six spurious splits. `find_column_splits` now counts independent text lines first and
> skips splitting when there are too few (fewer than three) for that kind of alignment to mean anything real —
> every existing multi-column fixture (five or more lines) clears this floor easily and is unaffected.
>
> **This fixes the scrambling, not small-text accuracy in general.** Verified live through the real MCP server
> on the same fixture: the transcription now comes back in the correct order with nothing interleaved, but
> Florence-2's OCR head still drops a couple of words, duplicates one, and merges two across punctuation at this
> font size, against the fixture's known-exact source string. That's an ordinary, separate small-text
> transcription limit this fix doesn't touch — treat verbatim output at small text scale as approximate, not
> confirmed, until it's been checked.

> **2026-10-30: every page is also read sharpened.** After the normal reading, `ocr` reads the whole page again
> after an unsharp mask (radius 1.5, 220%) and appends, top to bottom, the lines only that reading found (3+
> letters or digits, not already in the text). On 89 held-out really blurred images key phrases found went 47.9%
> -> 51.9% (CI +2.1 to +6.2; motion blur +9.1, defocus +3.6, heavy blur unchanged), Gaussian-blurred photos 37.0%
> -> 45.1%, sharp pages 73.0% -> 74.8%, and no text-free photo gained text. About 1.4 s more per page. `caption`'s
> `Visible text` line and `query_image`'s OCR context keep the first reading, which is what their gates measured.

> **2026-10-30: LFM2.5-VL transcribes pages with text (`lfm_read`, default on).** On a page where any text was read,
> the default caption's LFM2.5-VL-3B (ONNX) is asked to transcribe it, and lines it reads that are not already in the
> text (3+ letters or digits) are appended at the end, with no box or confidence (`source: "lfm"` under
> `detail=true`). A page read empty is never sent, so text-free images stay empty. Confirmed once on the same 89
> real-blur images: key phrases 51.9% -> 62.2% (+10.3, CI 6.7 to 14.3; heavy blur +8.3, the first gain there),
> Gaussian-blurred photos +7.1, TextVQA photos 57.4% -> 68.5%, sharp pages +2.6 to +3.5, no text-free image gained
> text. Median time per TextVQA photo 2.7 -> 7.6 s; `lfm_read=false` for the fast reading. `caption` and
> `query_image` keep the first reading. Without LFM (`--vqa-model moondream`, a failed load) and on EasyOCR it is skipped.

#### Arguments:

- **src**: A file path or URL to the image file that needs to be processed.
- **lfm_read** (default `true`): append LFM2.5-VL's transcription lines the OCR missed, on pages where text was
  read. `false` gives the PP-OCRv6-only reading (about 5 s faster per page with text; every line has a box).
- **detail**: When `true`, return verbatim text *and* the box and confidence score for each span, instead of
  flat strings. Output becomes one `{text, text_regions}` dict per page, `text_regions` being
  `[{text, confidence, box}, ...]` in page coordinates — offset back out of any column crop, so a box indexes
  directly into the original image. Defaults to `false`. Use this to point at a phrase, to cross-check text a
  `caption` call quoted (see below), or to spot generated gibberish, whose confidence scores collapse.
  (This argument was called `with_regions` while Florence-2's `<OCR_WITH_REGION>` head backed the tool.)

### caption 🔼

Describe what an image shows, as one detailed prose caption of the whole scene. No coordinates. Use
`dense_region_caption` instead for a separate caption and box per region, `query_image` to ask something
specific, and `ocr` to transcribe text rather than describe it. Returns one caption per page for a PDF.

**Since 2026-10-23 the caption is LFM2.5-VL-3B on ONNX Runtime, not Florence-2.** `lfm_onnx.LfmOnnxCaptioner` runs
Liquid AI's ONNX export (`LiquidAI/LFM2.5-VL-3B-ONNX` at `020f931`: fp32 vision encoder and embeddings, q8 decoder)
on CPU with one image of at most 256 tokens (no tiles), the prompt "Describe only what is clearly visible in this
image.", the model card's decoding (temperature 0.1, min_p 0.15, repetition penalty 1.05) seeded with 0, so a caption
repeats. The export has no generation loop; the wrapper is one (image tokens spliced into the prompt, the decoder on
its own conv and KV state). Chosen by VisionBench (`caption_default_lfm.py`, `caption_default_prompt.py`,
`lfm_onnx.py`, rules fixed before each run): on the 280 held-out images, with the text line, **71.0%** of labelled
key facts against **64.8%** for Florence-2-large bf16 (+6.2, CI 4.0 to 8.5; +9.1 at equal length), ahead or level on
all nine image kinds (charts +12.8, documents +11.5, signage +10.7, everyday photos level); on 300 fresh COCO photos
it names absent object categories less often (CHAIR-i 12.4% vs 13.3%, CHAIR-s 23.0% vs 27.7%). The cost is time and
memory: a median 11.4 s for the caption on CPU (Florence-2: 6.6 s), 14.1 s with the text line, ~8.3 GB at peak and a
~6.3 GB download on first use. The cautious prompt is what keeps it below Florence-2's hallucination rate ("Describe
this image in detail." named 78% of key facts on tune but absent objects at 16.7%), and fuller "clearly visible"
prompts did not beat it on the held-out images. The server's wrapper reproduced the gate's captions on 8 of 8 images.
`--caption-model florence2` keeps Florence-2's caption, and a server that cannot load the ONNX model (no network for
the first download) falls back to it. The weights are under the LFM Open License v1.0 (see `deep`).

> **Don't trust text a caption quotes back.** A caption that mentions a name, brand or label is *describing*
> it, not transcribing it, and Florence-2 misspells text here that it reads correctly elsewhere. Tested live
> on this repository's own banner image: `caption` rendered the logo "FusionVisionMCP" as **"FusionVisionMP"**
> mid-sentence, while `ocr` read the identical image exactly right. When a specific piece of text matters,
> confirm it with `ocr` — which handles stylized and cursive text as well as printed text — rather than
> quoting the caption.
>
> **`verify_text=true` does this cross-check in the same call.** It runs the OCR-with-region head alongside
> the caption and returns each verbatim span with its box, so a name the caption quoted can be checked without
> a second round trip. Re-verified live on the same banner (v0.6.0): the caption still mis-transcribes it as
> "FusionVisionMP" — this does not make Florence-2's caption head read correctly — but `text_regions` comes
> back `[{"text": "FusionVisionMCP", "box": [562, 211, 1493, 300]}]`, the correct string, in the same response.
> The gap this closes is having to make a guess or a blind second call; it does not close the gap of the
> caption head misreading text in the first place.
>
> **v0.7.0: `verify_text=true` now also corrects the close misses.** New pure-Python `textmatch.py` extracts
> candidate tokens from the caption (quoted strings, CamelCase, all-caps runs, capitalized words ≥5 chars),
> fuzzy-matches each against a verbatim OCR span (difflib ratio in `[0.6, 1.0)` — below that they're unrelated,
> at `1.0` the caption already got it right), and substitutes the verbatim text into a `caption_corrected`
> copy. Every substitution is listed in `corrections` (`quoted_in_caption`, `verbatim_from_ocr`, `box`,
> `similarity`) so it's auditable rather than silent. Re-verified live on the same banner: `caption` still
> says "FusionVisionMP" — the head itself is unfixed — but `caption_corrected` now reads "...reads
> FusionVisionMCP." and `corrections` records the one substitution at similarity 0.97. Negative controls:
> a caption with no misses, or no OCR spans at all, returns an empty `corrections` list and
> `caption_corrected == caption` unchanged. Limit: correction is best-effort and only fires for
> high-similarity same-word matches — it does not attempt to correct paraphrased or dropped text, only close
> misses of something the caption did quote.

#### Arguments:

- **src**: A file path or URL to the image file that needs to be processed.
- **verify_text**: When `true`, also run the OCR-with-region head and return `text_regions`, a `corrections`
  list of the close misses it fixed, and a `caption_corrected` copy with the verbatim OCR text substituted in.
  Defaults to `false`, which keeps the original `list[str]` return shape; `true` returns one
  `{caption, text_regions, corrections, caption_corrected}` dict per page.
- **deep**: When `true`, caption with **LFM2.5-VL-3B** (Liquid AI; LFM2.5 language model with a SigLIP2 vision
  encoder) in bf16 with up to 4 tiles and a fuller prompt. Since 2026-10-22; Moondream2's long caption held the slot
  before. **Against today's default (the same model on ONNX) it adds detail, not accuracy per word:** 74.8% vs 71.0%
  of key facts on the 280 held-out images, but -1.3 at equal length (CI -3.5 to 0.8), 142 vs 94 words, and behind on
  documents (80.5 vs 83.2%). About 3x slower: the caption itself takes a median ~35 s on CPU (p90 ~50 s) against
  ~11 s for the default, plus the shared text reading for the `Visible text` line. (A rule fixed before the default
  was confirmed would have retired `deep` had it gained under 2.0 points raw; it gained 3.5, CI 1.6 to 5.4.) The
  figures below compare it with Florence-2, the default when it shipped. The model is loaded only by `deep` (~6.4 GB in bf16, released
  on the idle timer like the rest). It runs at revision `35a118d`, bf16, the prompt "Describe this image in
  detail.", the model card's decoding (temperature 0.1, min_p 0.15, repetition penalty 1.05) and at most 4 image
  tiles of 512 px plus a thumbnail (the default 10 tiles gave no more recall and took 46.8 s, over the 45 s cap).
  Chosen by VisionBench caption plan Track 4 (`caption_track4.py`, rules fixed before each run): of four
  non-Chinese candidates, Gemma 4 E2B (11.2 GB, 48.8 s) and Granite Vision 4.1 (8.4 GB) failed the memory or time
  screen and LFM2.5-VL-1.6B was too terse. On the 280 held-out generalist images, with the text line, it named
  **74.8%** of labelled key facts against 69.0% for Moondream2 (+5.7, CI 3.4 to 8.0) and 64.5% for the default
  caption; cut to equal length it still led Moondream2 by +8.0 (CI 5.8 to 10.3), so it is sharper per word, not
  just longer. It led on eight of nine image kinds (illustrations +12.3, screenshots +9.9, game UI +5.7; signage
  -1.8) and named a labelled absent object no more often (3 vs 3). On 300 COCO photos it names an absent object
  category about as often as Moondream2 (CHAIR-i 16.5% vs 17.1%, CHAIR-s 31.0% vs 30.3%); the default caption is
  more cautious (12.1% / 22.3%), and cut to the default's length LFM is still above it (14.1% / 25.0%), which is
  why it is not the default captioner. Its weights are under Liquid AI's LFM Open License v1.0, not Apache: free for
  personal, research and commercial use, except commercial use by an organisation with $10M or more in annual
  revenue; downloaded from Hugging Face on first use, not redistributed here.
  Moondream2 stays for `measure_framing` (and `query_image` with `--vqa-model moondream`); without the LFM captioner (a hand-built context)
  `deep` falls back to Moondream2's long caption, at 6 crops on pages under 30 OCR words and 12 above (plan
  step 1C-b).
- **image_type** (default `true`, since 2026-10-24): start the default caption with `Image type: <x>.`, CLIP
  ViT-L/14's top pick (the `score_aesthetics` model, ~0.35 s) among 24 kinds of image (`CAPTION_IMAGE_TYPES`:
  photograph, website / mobile app / desktop application screenshot, video game screenshot, chart or graph, diagram,
  infographic, map, satellite image, scanned or text document, poster, logo, product packaging, street sign, oil or
  watercolor painting, drawing or sketch, cartoon or comic, anime or digital illustration, 3D render, pixel art).
  About a third of the default's misses were the kind of image, and asking for it in the prompt shortened the caption
  and lost on confirm (two rounds), so it is a separate line. VisionBench `caption_type_line.py`, rules fixed before
  each run: CLIP beat asking LFM the question (tune 74.5 vs 74.0%, 0.35 vs 4.4 s, its line matching the labelled kind
  76 vs 49%); on round 21 (194 fresh images) key facts 64.6 -> 67.0% (+2.4, CI 1.4 to 3.6; +1.1 at equal length),
  game UI +10.4, app and web screenshots +6.2, no kind worse; on the 280 held-out images 71.3 -> 73.2%. No type
  names a COCO object, so it cannot add a hallucinated object. It is a guess: it matched the labelled kind on 69% of
  round 21, and there is no "AI-generated" type (nothing here detects that). The server reproduced the gate's line on
  20 of 20 images. Not added with `deep`, a `region` or the Florence-2 fallback (none measured), and a CLIP that
  cannot load drops the line, not the caption.
- **region**: `[x1, y1, x2, y2]` in the image's pixels: caption only that part, so it gets the captioner's whole
  input resolution (the default caption sees about 512 px; Florence-2 shrank every image to 768 px). The box is widened by 15% on each side, to at
  least 32 px, and clipped to the image; the caption then describes the region, not the image. Measured
  2026-10-15 (VisionBench gate R): for 528 questions, a worker drew where it would look without seeing the
  answer, and the region's caption named the answer 80.3% of the time against 67.8% for the whole image
  (+12.5, CI 8.3 to 16.9), measured with Florence-2 as the captioner. Not offered on `ocr` (the same crops cut words at the edge: 71.6 → 54.5%) or
  `query_image` (no measurable change).
- **structured** (since 2026-12-07): return one dict per page instead of a string: `caption` (the same text),
  `caption_model` (which captioner wrote the prose, so a fallback shows), `image_type_detail` `{label, probability}`
  (CLIP's pick and its softmax probability over the 24 types, still a best guess), `visible_text_info`
  `{words_shown, words_omitted}` when there is a text line, and with `region` the `crop_box` actually captioned and
  the page's `image_size`. The `verify_text` and `verify_objects` dicts carry the same fields. No model call is added.
  `verify_objects` also returns `verified_object_boxes` (per verified noun: SAM 3's `top_box`, `top_box_norm`,
  `top_score`, `candidate_count`) and `image_size`: boxes SAM 3 had already returned, in the page's pixels even with
  `region`.

### detect_objects ➕

Locate a named object in an image, returning `bboxes` (`[x1, y1, x2, y2]` each), `points` (the centre of each
box) and `labels`, all index-aligned.

On photographs this runs **SAM 3** (`facebook/sam3`, gated: accept its licence on Hugging Face and log in, or
`detect_objects` falls back to Grounding DINO at 0.35 and says so in `detector`). Since 2026-10-14 flat images
(clip art, logos, vector charts, lossless UI captures) use SAM 3 too: on 88 fresh flat images it boxed an absent
object on 11% against Florence-2's 100%, and found 54% of labelled objects against 41%. Without SAM 3 they fall
back to Florence-2's grounding head, which has no scores.

**2026-10-12: SAM 3 replaced Grounding DINO on photos.** VisionBench sprint R measured both on the same queries,
thresholds chosen on one half of the images and confirmed once on the other (`replacement_gate1.py`,
`replacement_gate2.py`, rules committed before each run). On the held-out half:

| | Grounding DINO (0.35) | SAM 3 (0.125) |
| --- | --- | --- |
| Labelled objects found (COCO + generalist images) | 60.2% | **76.4%** (+16.2, CI 10.5 to 21.9) |
| Plausible-but-absent neighbour boxed (166 images) | 65.7% | **9.0%** (-56.7, CI -64.5 to -48.8) |
| Absent COCO category boxed (80 scenes) | 3.8% | **0.0%** |
| Boxes landing on a labelled instance (COCO / generalist) | 83.1% / 38.6% | 33.1% / 22.3% |
| Median seconds per call (CPU) | 3.4 | 7.3 |

So it finds more and, unlike any detector before it here, can say "not here" for something plausible -- but it
returns more stray boxes, so read `scores`. SAM 3 does not count: asked for the synthetic counting fixtures by
literal name ("ball", "rod", "blob") it returns no box at all, so `count_objects` stays on Grounding DINO. It needs
transformers 5, which Moondream2 supports only from its commit `5d6c926` (same weights as the old pin).

#### Arguments:

- **src**: A file path or URL to the image file that needs to be processed.
- **object_name**: Name of the object to locate, e.g. `person`, `car`, `face`.
- **max_boxes** (since 2026-12-07): keep only the first N boxes (best first) in every per-box field, and add
  `total_candidates` (the boxes there were: candidates, not an object count) and `boxes_truncated`. For crowded
  scenes, where SAM 3 can return over 100 candidates; default every box.
- **masks** (since 2026-12-19): add `masks`, a SAM2 segmentation mask for each box (prompted with the box),
  index-aligned with `bboxes`, as COCO RLE (`{size: [height, width], counts}`; `pycocotools.mask.decode` reads it), and
  `mask_format: "coco_rle"`. On 281 COCO photos the first box's mask overlapped COCO's outline at 0.81 IoU, against 0.61
  for the box filled in; small objects 0.71, large 0.82. About 0.9 s more per image. `max_boxes` cuts the masks too.
- **cutouts** (since 2026-12-20): add `cutouts`, index-aligned with `bboxes`: for each of the first 10 boxes (after
  `max_boxes`) a transparent PNG of the object written to a local temp file (kept at least 24 hours), as
  `{path, box, alpha, fallback_reason?}`. `box` is where the crop sits in the image (`[x1, y1, x2, y2]`, end-exclusive),
  and `cutout_format` is `"png_rgba"`. The alpha is the box's SAM2 mask with its edge refined by ViTMatte-small
  (`alpha: "vitmatte"`), matted with the image's longest side at 1024 over a ±10 px band. On 492 AIM-500 photos with
  true alpha mattes its summed alpha error was 11.8% lower than the raw mask's (26% lower inside the edge band, 22% lower
  even on hard-edged objects), where pymatting's closed-form matting gained 3%. About half the error left is the mask's
  own shape away from the edge, which matting cannot fix, and that test used a box drawn from the true outline, so a
  detector's box adds its own error. The raw mask is the fallback (`alpha: "raw_mask"`) when ViTMatte cannot run, or
  the mask is thinner than the band or fills its crop. Colours are the image's own, so a soft edge can keep a tint of
  the old background. About 0.5 s per cutout.

> **Box count ≠ object count** on an ambiguous class name. Tested live on `wing`: a griffin with
> one wing missing still returned 3 overlapping boxes (a whole-body box plus two sub-part boxes,
> all labelled `wing`). Tested on `sword blade` against an image with two fused blades: one box
> spanning both, not two. Prefer a more specific `object_name`, and treat results as candidates to
> inspect, not a reliable count. When the question is genuinely "how many", use
> [`count_objects`](#count_objects-) instead — but read its limits first, since neither tool can
> separate heavily overlapping instances.

> Boxes cannot tell you whether two objects actually touch, or whether one is inside another — they overlap the
> moment one object is merely in front of another. Use [`spatial_relations`](#spatial_relations-) for that.

> **Merged here.** Centre points used to be a separate `point_objects` tool. It ran the identical
> Florence-2 grounding call and only averaged the boxes afterwards, so a caller who wanted points paid for a
> second, redundant model pass. The centres now ride along with the boxes at no extra cost.
>
> **v0.8.0-dev: a maximally vague `object_name` no longer returns a false full-frame match.**
> `detect_objects("object")` on a blank canvas previously returned a box spanning nearly the
> whole frame — Florence-2's grounding head has no explicit "nothing here" output for a query
> with nothing distinctive to point to, and falls back to the whole image instead. Only the
> exact vague vocabulary itself ("object", "thing", "item", "stuff", "something", "shape",
> "entity", and their plurals — see `query_policy.py`) now suppresses that fallback box; a
> specific noun that genuinely fills the frame (a close-up of wood, asked for "wood") is
> returned exactly as before, since the guard is triggered by the query's wording, not by how
> much of the frame a box covers.

### count_objects ✦

Count how many instances of a named object an image contains. Backed by **Grounding DINO**, which scores a fixed
set of parallel object queries and suppresses duplicates, so overlapping instances stay separate detections —
unlike `detect_objects`, whose region count is explicitly not a tally. When only one instance is found, the
region is segmented with SAM2 and its outline measured by `geometry.count_lobes`, adding a second, independent
estimate of how many parts it contains.

**Since 2026-11-27 (C1), a count of 1 or more is then re-made from LFM3-VL-2B's own boxes** (Liquid AI, ONNX `q8` on
CPU, about 5 s, ~5 GB at peak; a 0 is never sent). LFM3 is asked for `[0, 1000]` JSON boxes of the object, and the
count becomes the boxes left after the same envelope and nested-box filters (`count_basis: "lfm3_boxes"`, `bboxes`
LFM3's with `scores` null, `count_model`, `detector_boxes` keeping the boxes it replaced, `box_check` its reply).
`detector_count` stays the detector's number, and `possibly_more` and `crowd_range` describe it, not the new `count`.
On 231 fresh photo counts (VisionBench round 33) exact went 44.6% -> 55.4% (+10.8, CI +6.5 to +15.6); on 300 fresh
flat-image counts (round 35) 62.0% -> 78.0% (+16.0, CI +11.0 to +21.3), with absent objects unchanged at 88.0%. Known
failure: a patterned object can be counted part by part (a spotted ball asked for as "ball" came back 19; the user
accepted this one). If LFM3 cannot load, the count before it stands and `box_check.skipped` says why.

#### Arguments:

- **src**: A file path or URL to the image file that needs to be processed.
- **object_name**: Name of the object to count, e.g. `person`, `petal`, `car`.
- **verify_silhouette**: Run the outline measurement when only one region is found. Defaults to `true`; set it
  false to keep a run off the segmenter entirely.
- **consensus**: When `true`, also tally how many `dense_region_caption` labels match `object_name` (a different
  Florence-2 head). Off by default since 2026-10-27: on 644 phase 11 photo counts the tally matched the truth 13% of
  the time, and the count was right less often when the two agreed (43%) than when they disagreed (66%).
- **lfm_check**: Let LFM2.5-VL confirm a weak single box or rescue a zero on photos at the default threshold, and
  zero a flat-image count it says is not there (see below); then let LFM3-VL-2B's boxes re-make a count of 1 or more
  (above). Defaults to `true`; set it false to skip both models (about 4-8 s per photo count, about 4 s per non-zero
  flat count, plus about 5 s for LFM3). It also asks LFM2.5's own count every time and reports `count_agreement`
  (about 5 s more): LFM2.5's count, the reported count, whether they agree, and how often the reported count was exact
  in that case. On present objects it was exact 85.6% (photos, round 33, n 97) and 87.8% (flat, round 35, n 131) when
  they agreed, 29.8% (n 47) and 44.9% (n 69) when they did not (VisionBench `plan_c2_fused_agreement.py`, the original
  C2 rule fixed before the run). If LFM3 cannot load, photos fall back to the 2026-11-07 comparison with the
  detector's count (rounds 26 and 27: 89.7% / 97.8% agreeing, 35.7% / 27.6% not) and flat images get none. It never
  changes the count; a disagreeing count is the one to check another way. Last, on a photo count of 1 or 2 the crop
  check (`crop_check`) crops each box, asks LFM3-VL whether it is `object_name`, and drops a box it calls something
  else when CLIP agrees; it can only lower the count. It runs when `count_agreement` disagrees (C3, 2026-11-29:
  look-alike absent objects counted 0 went 43.5% → 63.0% on 92 fresh photos, about 4 s more), and since 2026-12-04
  also when the counts agree but Grounding DINO's best counted box scores under 0.55 or SAM 3 boxes nothing (P2: 55.7%
  → 72.9% on 192 fresh look-alike photos, present exact 93.2% → 92.4% on 118, one sent to 0; checking it asks SAM 3 on
  most agreeing counts of 1 or 2). `crop_check.trigger` says which (`disputed`, `agreeing_low_score`,
  `agreeing_sam3_zero`).
- **vqa_estimate**: When `true`, also ask
  LFM2.5-VL "how many `object_name` are in this image?" and attach its answer as `estimates.vqa` — a judgment
  estimate, clearly marked, not a tally (Moondream2 answers if LFM cannot load). Defaults to `false`.
- **threshold**: Grounding DINO's box-confidence floor. Defaults to `0.425`, tuned for exact counts on real photos
  (see [Measured accuracy](#measured-accuracy) below). A manual lever for a visually cluttered scene with distractor shapes near
  the target — measured on a scene with a target star among 18 muted-color distractors, `0.5` separated the true
  target (score 0.90) from every distractor (0.19–0.32) for an exact count. Raising it is not automatic or safe
  by default: on an ordinary scene it can just as easily drop real instances, so reach for it once clutter is
  suspected, not as a first move.
- **clip_art**: When `true`, counts with Florence-2's grounding head instead of Grounding DINO. Grounding DINO's
  training distribution is real photographs, and it can over-detect on flat vector art/iconography — measured on
  a mixed clip-art scene, 6 instead of 2 trees and a spurious 4th house past the true 3. Florence-2 got both
  exactly right on the same scene. `scores` are unavailable on this path (Florence-2's grounding head carries no
  per-box confidence) and `group_boxes_dropped` does not apply.

> **v0.8.0-dev: the same generic-noun/full-frame guard as `detect_objects`, extended to this tool's plain
> (non-`clip_art`) path.** Grounding DINO has the same fallback-to-the-whole-frame failure mode on a
> maximally vague name — measured: `count_objects("object")` on `tests/detect_blank_canvas.png` previously
> counted a box spanning nearly the whole frame (score 0.46) as one real instance. Only the exact generic
> vocabulary (`query_policy.is_generic_query`) triggers it, and only the near-full-frame entries it finds —
> a genuine small detection returned alongside a spurious full-frame one for the same generic query is kept.
> `clip_art=true` already had the equivalent guard through Florence-2's own `exclude_full_frame`.

#### Returns:

`count`, plus `bboxes` / `points` / `labels` / `scores` for the instances found, index-aligned and in the same
pixel-space convention `detect_objects` uses. `scores` are per-detection confidences, so a count resting on
marginal detections is visible rather than implied. `group_boxes_dropped` counts detections that enclosed the
whole arrangement rather than one instance (see below). When only one region is found, `silhouette` carries the
box that was segmented and the full `count_lobes` measurement of it.

**`count` is never rewritten by the silhouette check.** The two numbers come from different methods and neither
overrides the other: `count: 1` beside `silhouette.lobes: 8` means the detector could not separate the instances
while the outline shows eight cores.

**`consensus=true` adds `consensus: {detector_count, region_label_count, agree}`.** With `vqa_estimate=true`, an
LFM2.5-VL "how many `object_name` are in this image?" answer is added as `estimates.vqa` (`{value, raw, note}`): an
estimate, not a tally. It was Moondream2's until 2026-10-29: on 457 photo counts LFM was exact 65.4% against 64.1%
(better on 2-5 objects, slightly worse on single ones) in under half the time; Moondream2 is the fallback.

**Removed 2026-12-24: `separable`, `semantic_ambiguity`, `count_semantics`, `ambiguity` and `estimates.outline`.** They
turned the silhouette's lobes into a verdict the outline cannot support: on cached checked counts `separable: "no"` was
wrong for 17 of 23, and "yes" also covered 31 of 68 non-zero counts of absent objects. The measurement itself is still
there: on `tests/sample.jpg` ("petal", `lfm_check=false`) `count` is 1 beside `silhouette.by_radial: 8`.

**2026-10-15: `possibly_more` says when a photo count may be too low.** On the Grounding DINO path every result
carries `possibly_more: {upper, extra_candidates, reliability}`: the boxes Grounding DINO scored between 0.18 and
the threshold that are neither duplicates of, nor inside, a counted box. `upper` > `count` means about even odds
(38–58% across three test sets, 953 photo counts) that there are more than `count`; `upper` == `count` means the
count was too low only 7–14% of the time, though it can still be too high. It only ever points upward, comes from
the same model pass (no extra time), and `count` is never changed by it. VisionBench gate C1 measured it: the
truth lay in [count, upper] 78.6–79.4% of the time against 55.6–61.8% for `count` exact, and no negative control
got an extra.

**2026-10-16: `crowd_range` brackets a crowd.** On crowds Grounding DINO's count runs low (by 6 at 21–30 objects)
while SAM 3's, the `detect_objects` model at a stricter 0.3 floor, runs high, so photo counts also carry
`crowd_range: {low, high, sam3_count, reliability}` = the two counts in order, whenever either is 4 or more. VisionBench
gate K (rules fixed before the images were counted) measured it on round 17, fresh Open Images photos of 4–30 objects:

| | truth inside the range |
|---|---|
| `crowd_range` (92 photos with an exact count) | **85.9%** |
| `possibly_more`'s [count, upper] | 64.1% |
| 4–6 / 7–10 / 11–20 / 21–30 objects | 89 / 79 / 94 / 82% (vs 75 / 57 / 65 / 45%) |

The difference is +21.8 points (95% CI 13.0 to 30.4); the typical range is 0.6 of the count wide ("8 to 13" for 10),
and on counts of 1–3 it appears 17.5% of the time. Running SAM 3 adds about 7 s to every photo count. `count` is still
Grounding DINO's number; prefer the range for a crowd. It is left out when the caller changes `threshold` or turns off
`adaptive_threshold` (the gate measured the defaults) and when SAM 3 cannot load.

**2026-10-28: a language model may move a photo count by one (`lfm_check`, on by default).** Grounding DINO counts
absent objects as present far too often, and misses a single object it boxes just under the threshold. So on photos at
the default threshold LFM2.5-VL-3B (the `query_image` model, seed fixed) is asked about two cases, and only these:

- a count of 1 whose box scores under 0.6: "Is there a `<name>` in this image? Answer yes or no." A "no" makes it 0;
  the box moves to `vetoed_boxes`.
- a count of 0 with a distinct candidate box between 0.18 and the threshold: "How many `<name>` are in this image?
  Answer with a single number." If that is 1 or more *and* the presence question gets "yes", the best candidate is
  counted (its score is under the threshold).

`detector_count` is always Grounding DINO's own number (`possibly_more` and `crowd_range` describe it), `count_basis`
says `detector`, `presence_veto` or `presence_rescue`, and `count_check` carries the replies. VisionBench, rules fixed
before each run: on seen sets (`count_gate_lfm_veto.py`, `count_gate_lfm_presence.py`) counts went 61.2 -> 70.3% exact
and absent objects counted non-zero 34.6 -> 17.5%, with all 16 negative controls held; on round 26, 227 fresh Open
Images photo counts labelled by the worker and blind-checked by the user (`count_gate2_round26.py`), counts of 1-5 went
63.9 -> 68.1% exact (+4.2, 95% CI 0.8 to 8.4) and hard negatives (objects a classifier proposed and a person verified
absent) 74.5 -> 69.1% counted non-zero. That last figure is the open gap: a count of 1 is not proof the object is
there. The model is asked on most photo counts, about 4 s per question (one or two), and loads its ~8 GB if `caption`
or `query_image` has not. If it cannot load or is refused for memory, the detector's count stands and
`count_check.skipped` says why. Set `lfm_check=false` to skip it. The batch `count` operation does not run it.

**2026-10-30: on flat images the same model can zero any count (`lfm_check`).** Florence-2's grounding head, which
counts flat images, has no scores and boxes nearly anything it is asked for: on fresh flat images it boxed an absent
object 98% of the time. So on that path any count of 1 or more is checked with the presence question, and a "no" makes
it 0 (every box moves to `vetoed_boxes`, `count_basis: "presence_veto"`). It never raises a count. VisionBench, rules
fixed before the images were sourced: screened on seen flat sets (`count_gate_flat_lfm.py`), then confirmed on round 28,
103 fresh flat images (screenshots, game UI, charts, documents, illustrations, signage) labelled by the worker and
blind-checked by the user (`count_gate5_round28.py`): absent objects answered 0 went 1.9 -> 89.3% (95% CI of the gain
80.6 to 93.2), exact counts of the 158 present objects 34.8 -> 34.8% (3 zeroed, all already miscounted), the
plain-name fixture controls unchanged. That 34.8% is the open gap on this path: 77% for single objects, 26% for 2-5,
none of 6+. About 4 s per non-zero flat count.

#### Why this backend

Measured head-to-head against Moondream2's detection head, which previously backed this tool, on eight identical
shapes in a ring:

| Case | Moondream2 | Grounding DINO |
| --- | --- | --- |
| Eight separated | 8 ✅ | 8 ✅ |
| Eight touching | 8 ✅ | 8 ✅ |
| Eight overlapping (~⅔ of their width) | 1 ❌ | 2 ❌ |
| Eight separated, asked as `pink circle` | **1** ❌ | **8** ✅ |
| Negative control: one blob | 1 ✅ | 1 ✅ |
| Negative control: a rod | 1 ✅ | 1 ✅ |
| Warm inference, per call | 8.6s | **2.1s** |

Grounding DINO matches on the clean cases, is **not class-name sensitive** where Moondream was badly so, and is
four times faster. It costs a ~690MB checkpoint, loaded on first use and released on the same idle timer as every
other model — a session that never counts never pays for it.

One artifact is corrected rather than passed through: asked for a repeated part, the model returns the instances
*and* one box drawn around the whole arrangement (68% of the frame when the shapes are separated, 38% when
touching, carrying the **highest** score both times, so a confidence cut would remove the real instances first).
Boxes that swallow most of the others' centres are dropped and counted in `group_boxes_dropped`; this is what
turns a 9 into the correct 8.

#### Measured accuracy

Scored by the fixture suite in [`benchmarks/`](benchmarks/), which draws its synthetic cases programmatically so
their instance count is exact by construction. Tuning the box threshold from the upstream default of 0.25 down
to 0.15, and letting the group-box filter apply at three detections rather than four:

| | default (0.25, floor 4) | shipped (0.15, floor 3) |
| --- | --- | --- |
| Positives exact | 6/10 | **9/10** |
| Negative controls held | 8/8 | **8/8** |
| Mean absolute count error | 1.07 | **0.10** |

Two cases drove that: a 30-object grid was undercounted at 15 and is now exact, and every two-instance count was
one too high, because the detector returns both instances plus one box spanning the pair and the filter's floor
excluded that three-box case.

0.15 is a floor, not an optimum. Thresholds of 0.125 and 0.10 score a *perfect* 10/10 on positives, and both
break the negative controls -- fragmenting a spotted ball into 3-4 objects and a rough-edged rod into 2. That is
the failure this project refuses to ship, so the shipped value is the lowest threshold at which every control
still holds. Pass `threshold` explicitly if your images have no such texture.

**2026-10-12: the default is 0.425 now, chosen on real photos.** 0.15 was chosen on these synthetic fixtures
alone, and on real photos it overcounts. VisionBench sprint R (`replacement_gd_tuned.py`, `replacement_gate2.py`)
chose 0.425 on half of its photo counts: the most exact counts that still hold all eight negative controls. On
the other half (427 counts, rules committed before the run) exact counts went **43.8% -> 61.8%** (+18.0, 95% CI
14.1 to 22.2). The controls held under both the "petal" prompts and literal names ("pink circle", "ball", "rod"),
and fixture positives went 8/10 -> 7/10. Other Grounding DINO callers (spatial relations, structured analysis's
part crops) keep 0.15. Pass `threshold=0.15` to count as before.

**2026-10-21: the fixtures are flat images, and flat images count on Florence-2.** Since routing by pixel
statistics arrived, these synthetic shapes go to Florence-2's grounding head, not Grounding DINO, so the tables
above describe Grounding DINO when forced and not what `count_objects` does with them. Florence-2 also draws a box
around the whole group, and until 2026-10-21 nothing dropped it there: eight separated petals counted 9 and every
positive was wrong (0/10). The same group-box filter now applies on that path (VisionBench
`flat_count_envelope.py`): positives **5/10**, controls 8/8; on 187 fresh flat-image counts exact went 47.6% ->
50.8% (mean error 1.08 -> 0.84). Florence-2 still merges touching or overlapping shapes into one box (rings of 8
touching discs and the 30-disc grid count 1), and it cannot tell nested shapes (concentric circles) from a group.

#### Limits

**Heavy overlap still defeats it.** Eight shapes overlapping by roughly two-thirds of their width count as 6, not
8 -- improved from 3 at the old threshold, but still short. A count below what you expect means *"could not
separate them"*, not a real tally.

**Some evidence is simply not in the picture — the honest negative result.** On `tests/sample.jpg`, a paper
flower whose petals overlap, *seven* independent approaches all return 1: Florence-2 grounding, Moondream2's
detect head, Grounding DINO, the `count_lobes` outline measurement, SAM2 in segment-everything mode (one mask for
the whole flower), tiled inference, and a CIELAB interior-colour analysis. Threshold tuning does not touch it
either — it stays at 1 at every box threshold down to 0.10, including values low enough to fragment the textured
controls.

Two measurements explain why, and together they close the case: the flower's silhouette has **solidity 0.984**,
so its outline is very nearly a smooth disc, and its **interior contrast is 0.87**, barely above a plain textured
blob's 0.52. There is no outline evidence and no colour evidence. Ask `query_image` for a count in that situation
and treat the answer as an estimate.

**Everything that raises recall breaks the texture controls.** Four approaches were built and rejected —
interior colour, tiled crops, visual exemplars, and lower thresholds — and each one turns a *single* ball covered
in high-contrast spots into many objects: 6 with 2×2 tiling, 15 with 3×3, 31 with an exemplar, and 3–4 at a box
threshold of 0.10. A spot, a stripe, a logo segment and a petal are indistinguishable to a detector; separating
them requires knowing what the object *is*, which is the calling model's job rather than a measurement. The
evidence for each rejection is reproducible under [`benchmarks/`](benchmarks/).

So: a real improvement for separated, touching, dense, two-instance and awkwardly-named cases, a partial one for
heavy overlap, and none where the evidence is neither in the outline nor the colour. Counting is not solved.

### dense_region_caption ➕

Caption every salient region of an image at once, with bounding boxes. Unlike `detect_objects`, it discovers the
objects itself rather than needing one named, which makes it the tool for inventorying an image you know nothing
about.

#### Arguments:

- **src**: A file path or URL to the image file that needs to be processed.

### query_image ➕

Ask a free-form question about an image (visual question answering). Backed by **LFM2.5-VL-3B on ONNX Runtime**
since 2026-10-24 (Moondream2 before), the same loaded model as `caption`'s default, so it costs no extra memory when
both are used. The question goes in verbatim, except that one mentioning text (written, says, label, title, brand
name, ...: `VQA_TEXT_QUESTION`) gets the `ocr` engine's reading of the image in front of it (at most 160 words, plus up to two windows around the question's
anchors on a longer page; noise such as a lone character is treated as no text) and
"If the question asks about text that is not in the image, answer that there is none." after it.

Measured on VisionBench round 23, 892 questions the Gemini worker wrote for 223 fresh images (three ordinary
questions each and one false-premise question, about text or an object that is not there; the user found 60 of 60
sampled questions right), against a rule fixed before the questions existed (`vqa_round23.py`): **78.5% vs
Moondream2's 66.5%** (+12.0), ahead or level on every kind (text 68.7 vs 62.2, colour 95.8 vs 88.1, object 81.2 vs
75.0, count 75.4 vs 73.8, yes/no 95.3 vs 94.7), at a median 4.9 s vs 9.8 s per answer. The big difference is false
premises: asked what is written somewhere with no text, LFM said there was none 65.7% of the time and Moondream2
13.3%; asked about an absent object, 66.9% vs 49.2%. So LFM still goes along with a false premise about a third of
the time. The server reproduced the gate's prompts and answers on 8 of 8 questions (`lfm_onnx_vqa_parity.py`).

> **Ask yes/no only when the question is yes/no.** Questions that are naturally yes/no were right 94.4% on round 32,
> but rephrasing an open question does not buy that rate: asked "is the answer X?" for the labelled answer and a
> wrong one, round 32's 248 colour and object questions were right on both 84.7% of the time against 81.0% asked
> open (+3.6; the rule fixed in advance needed +5), and it said yes to the wrong candidate 12.5% of the time
> (VisionBench `vqa_yesno_route.py`, 2026-11-07).

`--vqa-model moondream` keeps Moondream2, and a server that cannot load the ONNX model falls back to it. The
`check_consistency` control question goes to the same answerer; that check was designed and verified on Moondream2
(below) and has not been re-measured on LFM.

> **Not reliable for open-ended judgment.** (Measured on Moondream2, the answerer until 2026-10-24.) Moondream2 is a small VLM, and is documented to answer
> "describe anything wrong in this image" with a flat "None" on six different images that all had a real,
> human-visible defect, and to give the same yes/no answer across genuinely different images — a default
> response, not an observation. This is exactly why `spatial_relations` only measures and never judges: a
> small VLM can't be trusted for that call the way frontier-model reasoning generally can.
>
> **`check_consistency=true` makes that visible.** The tool also asks a rephrased control question and
> returns `{answer, control_answer, consistent, confidence}`. `confidence` is `"low"` in either of two
> failure signatures: the two answers agree on a short default token ("None"/"None") — the model isn't
> looking — or the two answers substantively *disagree* — the model is contradicting itself. Verified live
> (v0.6.0) on `tests/sample.jpg` with "Describe anything wrong with this image.": the direct answer claimed
> a missing centerpiece, the control answer said nothing was wrong, and the tool correctly returned
> `consistent: false, confidence: "low"`. (An earlier build only flagged the agreed-default case and scored
> this contradiction `"normal"` — fixed before release.) `confidence: "low"` means don't trust the answer
> without independent confirmation.
>
> **v0.7.0: a low-confidence answer now routes to the measurement that answers the question, when one
> applies.** New pure-Python `question.py` classifies the question's wording into `spatial` (contact/gap/
> containment — touch, inside, overlap, behind, next to, ...), `count` ("how many"), or `ocr` (text/watermark/
> logo wording), and best-effort parses the object names it needs. On a low-confidence answer, the matching
> measurement runs — `spatial_relations` for `spatial`, `count_objects` for `count`, `ocr` for `ocr` — and is
> attached as `cross_check`. **It never guesses**: `names_for` returns `None` (cross-check omitted) when the
> category has no measurable fallback, or when the required object names can't be parsed from the wording —
> `spatial` needs two names, `count` needs one. Re-verified live: "does the hand touch the shield" routes to
> `spatial_relations` and attaches its relation; "describe the mood of this image" has no measurable fallback
> and gets no `cross_check` at all. Known limit: the spatial pattern matches "does/is X touch Y" phrasing but
> not "are X and Y touching" — that case falls through to `None` (omitted) rather than misrouting, but it does
> mean some natural phrasings of a two-object question currently get no cross-check.
>
> **v0.7.1: a `size` category resolves "which is largest/smallest" to coordinates.** "which circle is the
> biggest" (or "smallest") now classifies to `size`, detects every instance of the named object, and picks the
> extremum by bounding-box area — a measurement, not a repeated judgment call. `cross_check` becomes
> `{tool: "detect_objects", object, extremum, box, area, instances_compared, score}`. Verified on a four-circle
> fixture with two deliberately different-sized pairs: correctly resolved the largest and the smallest instance
> by measured area in both directions.

#### Arguments:

- **src**: A file path or URL to the image file that needs to be processed.
- **question**: A free-form question to ask about the image.
- **check_consistency**: When `true`, also ask a rephrased control question and report agreement/confidence
  as above; on a low-confidence answer, also attach `cross_check` when a measurable fallback applies (see
  above). Defaults to `false`, which keeps the original `list[str]` return; `true` returns one
  `{answer, control_answer, consistent, confidence, cross_check?}` dict per image.
- **include_context**: When `true`, each result gets `context_used`, which says what the answering model was given
  besides the image and question. Default `false`. Its fields:
  - `route`: `ocr_text`, `presence_check` or `question_only`.
  - `ocr.text`: the exact OCR text quoted in the prompt. It is `""` when the prompt said no readable text was found.
  - `ocr.words`: the number of words in that text.
  - `ocr.excerpted`: true when a long page was cut to 160 words plus windows around the question's key words.
  - `presence_check.reply` and `said_absent`: the presence check's reply, and whether it told the model to answer
    that there is none.
  - `model`: `LFM2.5-VL-3B` or `Moondream2`.

  It describes the main answer, not `check_consistency`'s control question, and it changes no prompt or answer.
  Without it, the response is unchanged.

### classify_image ➕

Pick which of the caller's labels an image shows, with a probability for each: CLIP zero-shot (the ViT-L/14 that
`score_aesthetics` already loads), each label put in `a photo of {label}` and ranked by softmax. Use it whenever the
possible answers can be listed: which species, which landmark, which art style, photo or screenshot or chart.

Measured in VisionBench before shipping, against `query_image` asked the same multiple-choice question:

| Set | `classify_image` | `query_image` |
|---|---|---|
| Gate Z2 (2026-10-16): 200 fresh images, 20 species, 20 landmarks, 12 art styles | **98.5%** | 77.5% |
| species / landmarks / styles | 100 / 100 / 95.0% | 80.0 / 91.7 / 60.0% |
| Gate Z (2026-10-15): COCO objects and kinds of image | 79.9% | 74.1% |
| Median seconds per image | 0.25 | 10 |

Z2's difference is +21.0 points (95% CI 15.5 to 27.0). Its images were well-known Wikimedia Commons files, which CLIP
may have seen in training, so expect results nearer gate Z's on your own photos. The probability is usable: right 197
of 198 times at 0.5 or more in Z2; in Z, 190 of 230 at 0.5 or more against 29 of 44 below.

It does not answer an open question: it ranks only the labels given and always returns one of them, even when none
is in the image (include a catch-all such as "something else" if that can happen). Use `caption` or `query_image`
for "what is this?".

- **src**: A file path or URL to the image file that needs to be processed.
- **labels**: 2 to 200 candidate labels, as short names. Blank and repeated (case-insensitive) labels are dropped.

Returns one `{label, probability, ranking}` dict per page/image; `ranking` lists every label with its probability,
highest first, summing to 1.

### batch_analyze_images ➕

Run one operation across many images in a single call — the batch form of `caption`, `ocr`, `detect_objects`,
`count_objects`, `dense_region_caption` and `query_image`. Costs one round trip instead of one per image, and loads each model
once for the whole run. Each image reports its own success or failure, so one bad file does not abort the batch;
results come back in the order given.

Each operation runs its named tool's default pipeline (since 2026-12-02; before that `caption` was Florence-2 alone
and `count` Grounding DINO's tally alone): `caption` includes the `Image type:` and `Visible text:` lines, `detect`
carries `trust`, `query` returns `query_image`'s default dicts (`answer`, `kind`, `kind_reliability`, `note`, and
`answer_confidence` since 2026-12-24; plain strings before 2026-12-07), and `count` is `count_objects` at its defaults (LFM checks, LFM3 boxes, `count_agreement`,
`crop_check`, `count_reliability`) without the SAM2 silhouette check, so there are no `silhouette`, `consensus` or
`estimates` fields. An operation outside the list fails the call (before 2026-12-24 it failed each image).

For a single image, call the named tool directly: its arguments are checked up front rather than depending on
`operation`.

#### Arguments:

- **srcs**: File paths or URLs of the images to process.
- **operation**: One of `caption`, `ocr`, `detect`, `count`, `dense_caption`, `query`.
- **question**: Required when the operation is `query`.
- **object_name**: Required when the operation is `detect` or `count`.

### spatial_relations ✦

Measures how named objects sit relative to one another: whether they touch, how far apart they are, how much of
one lies inside the other and how deeply, plus each object's elongation, straightness and end-to-end width
profile. Grounding DINO locates the objects (the single best-scoring match per name), SAM2 segments them, and
the geometry is computed from the masks.

**A located name is not proof that it is there.** Asked for a flower and a zebra on a photo of one flower, it boxed the
"zebra" (score 0.68) on the flower. Since 2026-12-24 a pair whose two boxes are the same region (IoU 0.9 or more) carries
`same_box: true`; treat it as unmeasured.

This answers questions a bounding box cannot. Two boxes overlap as soon as one object is merely *in front of*
another, so boxes cannot tell contact from occlusion; silhouettes can. It reports measurements rather than
verdicts — the caller decides what the numbers mean for the scene at hand.

#### Arguments:

- **src**: A file path or URL to the image file that needs to be processed.
- **objects**: Names of the objects to locate and compare, e.g. `["hand", "sword", "shield"]`.
- **masks** (since 2026-12-19): add each object's `mask`, the SAM2 mask its measurements were made from, as COCO RLE,
  and `mask_format`. 0.80 IoU against COCO's outlines on 281 photos (the box filled in: 0.60). No extra model call.
- **boxes** (since 2026-12-23): which instance you mean when the image shows several of a named object: one
  `[x1, y1, x2, y2]` in pixels per entry of `objects`, in order, or `null` to locate that name as usual. An object
  located this way has `box_source: "caller"` and a null `score`. With the correct boxes supplied, contacts found went
  from 88 to 99 of 106 and separate pairs wrongly called touching from 23 to 5 of 53. Leave it out when there is one of
  each object: boxes 10% off then did worse than the automatic ones (31 of 39 against 37).

> **v0.8.0-dev: a maximally vague name is guarded the same way `detect_objects`/`count_objects` are.**
> A name like `"object"` or `"thing"` with nothing distinctive to point to can come back as one box
> spanning nearly the whole frame rather than nothing — measured on `tests/detect_blank_canvas.png`,
> `objects=["object"]` previously reported that full-frame box as the "located" match for `"object"`.
> Now filtered before the best-scoring-box selection, so it comes back as not found (`objects: []`,
> the existing "none of the requested objects were found" note) instead. Only the exact generic
> vocabulary is affected; a specific name is located exactly as before.

#### Returns:

Per object — `area`, `elongation`, `straightness` (`max_deviation` from a straight line, `kink` from a smooth
curve) and `width_profile` (`end_a_width`, `mid_width`, `end_b_width`, `end_symmetry`).

Per object, also its Grounding DINO `score` and `box_norm` (0-1000 grid).

Per pair — `state` (`separate` / `touching` / `overlapping`), `gap` in pixels, `a_inside_b` and `b_inside_a`
area fractions, and `embed_depth`, how far the overlap reaches from the other object's boundary. `gap` and
`embed_depth` also come as `*_diagonal_share` (pixels over the image diagonal), so 18 px reads the same on an icon
and a photo. A value that could not be measured is `null`.

Names not reported are listed: `not_found` (no box) and `truncated_objects` (past the 12-object ceiling, never
asked). On a PDF of more than one page, `assessed_page` / `assessed_page_count` say which page was measured (the
first of those selected). These fields are new on 2026-12-07.

Worked examples, measured on real images:

| Situation | Signal |
| --- | --- |
| A sword that should be held, but floats free of the hand | `state: separate`, `gap: 54px` |
| A hand gripping a shield's rim | `a_inside_b: 15%`, `embed_depth: 3.3px` |
| A hand pushed through a shield | `a_inside_b: 52%`, `embed_depth: 4.2px` |
| A hand fused into the middle of a shield face | `a_inside_b: 97%`, `embed_depth: 12.6px` |
| A blade with a point at *both* ends | `end_symmetry: 0.94`, versus 0.75–0.83 for blades with one tip and a hilt |

The containment figures separate cleanly and in order. `end_symmetry` separates too, but by a narrower margin —
0.94 against 0.83 — so it is better read as evidence alongside the width numbers themselves than as a threshold
to trust on its own.

Note that `spatial_relations` is the only tool that loads SAM2, and it loads it on first use — a server that is
only ever asked for captions or OCR never pays for it.

#### Limits

Masks are decoded on a fixed 256×256 grid before being upscaled to the image, so detail finer than roughly
`max(image side) / 256` pixels is not resolved. The measurements are also only as good as the detection they
start from: `detect_objects` returns nothing useful for vague classes, and can label the same region two
different ways in an ambiguous pose, which the geometry then faithfully measures.

Locating objects assumes one instance per name. Measured on a synthetic scene with one red, one blue and one
green circle: asking for `red circle` / `blue circle` / `green circle` separately returned the *same three
boxes* for every query — the detector found "circle" and did not reliably use the color word to discriminate.
The correctly-matching box scored highest every time in that test, so taking only the best-scoring match per
name resolves it, but this means several instances of one kind of thing need distinct names — `count_objects`
is the right tool for a tally of one name instead.

`straightness` reliably separates a straight rod from a curved one, but it does not distinguish a naturally
curved object from an unnaturally bent one — on two branch-like staffs it scored 0.057 and 0.065, too close to
threshold on. Treat it as a shape description, not a defect detector.

**v0.7.1: a partially-occluded object is now found at the detector's default threshold.** A rectangle ~60%
hidden behind another shape previously came back with zero detections even though the correct box scored 0.66,
well above the 0.15 default. The cause was not threshold — lowering it never reached the actual bug, which is
in Grounding DINO's group-envelope filter (built to drop a box drawn around a *group* of separate instances,
e.g. all eight petals of a flower). It was misreading the correct high-confidence box as an envelope around
several looser, lower-confidence *duplicate* detections of that same object, and dropping the one real
detection. Fixed in `grounding_dino.py` by requiring a candidate envelope's members to have low mutual overlap
with each other before it's dropped — real group members barely overlap; duplicate re-detections of one object
overlap heavily (measured at IoU ~0.8 here). Re-verified against every ring/row/grid case in
`benchmarks/fixtures.py`: identical envelope decisions on all nine, no regressions.

**v0.7.1: containment recovers from a segmentation occlusion hole, without swallowing a real one.**
`geometry.relation` fills a hole in either mask before measuring containment, but only when it's a minority
(<30%) of that mask's own area. SAM2 commonly segments a container with a hole exactly where something in
front of it occludes it (a circle sitting on a square segments as a square with a circle-shaped bite missing),
which previously measured as barely overlapping instead of contained. A hole large enough to plausibly be real
structure — a ring, a washer — is deliberately left alone; something genuinely sitting in a real ring's hole is
not enclosed by material the way an occluded object is, and there is no way to tell the two apart from mask
geometry alone once the hole gets large. Both the target case and a ring-shaped negative control are regression
tests in `test_geometry.py`.

### segment ➕

Outline whatever is at a box or under your clicks, with no object name: one SAM2 mask per image (since 2026-12-20).
Use it when you know where the object is but `detect_objects` can't name it, or to outline a region you chose. It masks
what is there; it doesn't say what that is, or that it is a single object.

#### Arguments:

- **src**: A file path or URL to the image (a PDF gives one result per page, with the same prompt on each).
- **box**: `[x1, y1, x2, y2]` in pixels around the object, clipped to the image.
- **points**: clicks on the object, `[[x, y], ...]` in pixels, all on the object. Without a box at least 3 are needed,
  spread over the object; with a box any number adds to it. Background clicks are not offered (not measured).
- **cutout**: also write the object as a transparent PNG (`cutout: {path, box, alpha}`), edged by ViTMatte as in
  `detect_objects(cutouts=true)`, with the raw mask as the fallback.

Returns `mask` (COCO RLE, `mask_format`), `prompt` (`box`, `points` or `box_and_points`), `predicted_iou` (SAM2's own
estimate for this mask), `reliability` (the measured mean for the prompt kind), `mask_box`, `area_share` and
`image_size`.

**Measured** on 281 COCO photos with prompts placed on the true object (VisionBench `prompted_segment_gate.py`): mean
mask IoU against COCO's outline 0.80 from a box (the box itself 0.62), 0.72 from three clicks, 0.60 from one click, and
0.80 from a box plus a click. One click often outlines only part of a large object, which is why at least three clicks
are required without a box. Small objects are weaker (box 0.71, three clicks 0.59). `predicted_iou` tracked the true
overlap (rank correlation 0.77 from a box, 0.69 from three clicks), but it is SAM2's estimate, not a measured
probability. About 0.6 s per image.

### estimate_depth ➕

Which parts of an image are nearer the camera (since 2026-12-20): relative depth from one photo, from DPT-Hybrid
(Intel, MiDaS 3.0) on CPU. It gives no distances in metres, and its values cannot be compared between images.

#### Arguments:

- **src**: A file path or URL to the image (a PDF gives one result per page).
- **boxes**: `[[x1, y1, x2, y2], ...]` in pixels, e.g. from `detect_objects`. Each gets the median `closeness` over the
  box and a `rank` (1 = nearest). Background inside a box counts too, so use tight boxes.
- **points**: `[[x, y], ...]` in pixels. Each gets its `closeness` and a `rank`.
- **depth_map** (default true): write the depth map as a greyscale PNG (white = nearest) to a local temp file, kept at
  least 24 hours, and return `depth_map_path`.

`closeness` runs from 0 (the farthest part of this image) to 1 (the nearest), the model's inverse depth rescaled
between its 2nd and 98th percentiles. The result also carries `reliability`, `note` and `image_size`.

**Measured** two ways (VisionBench). Objects (`depth_round47_gate.py`): of two boxed objects a person called clearly at
different distances, in 128 fresh Commons images, the nearer was ranked nearer on 97.3% of 183 photo pairs (indoor 97.9%,
outdoor 96.6%) and 94.1% of 34 pairs in paintings, renders and game screenshots. Misses were thin or open objects (an
arch, a pole, a tree), whose box median takes in what is behind them, so give tight boxes or points. The pairs were
chosen as clear ones, so this is not a figure for hard cases. Pixels (`depth_stage0.py`, DIODE's 771 laser-scanned
photos): of two pixels whose true depths differed by 25% or more, 89.7% (indoor 93.3%, outdoor 87.0%). Things at about
the same distance are not reliably ordered, and outdoor depth maps are rough beyond ordering (far scenery). Depth
Anything V2 Small, which shipped here first, scored 96.2% and 90.3% on the same tests: no measurable difference. About
0.35 s per image, 1.4 GB at peak, 0.6 GB held between calls.

### score_aesthetics ➕

Rate how aesthetically pleasing an image looks, independent of its content. Backed by a CLIP ViT-L/14
backbone plus the LAION "improved aesthetic predictor" head, trained on human aesthetic ratings.

#### Arguments:

- **src**: A file path or URL to the image file that needs to be processed.
- **style_context**: When `true`, also classify the image's medium (photograph, oil painting, digital
  illustration, ...) using the already-loaded CLIP backbone in zero-shot mode, and add `style` +
  `style_distribution` to the result. Defaults to `false`. Doesn't make the aesthetic head understand fine
  art — it's still the same photography-trained score — but it tells you *that* the score is for a
  non-photographic medium, so it's read with the caveat below rather than as an absolute verdict. Verified
  live: a vector-graphic test fixture classifies as `"vector graphic"` (59%) rather than `"photograph"` (4%).
- **compare_with**: Path or URL of a reference image. When set, switches to relative mode — see below.
  Defaults to `None` (absolute scoring).

#### Returns:

One `{"score": float, "rating": str}` object per page/image. `score` is roughly on a 1-10 scale;
`rating` buckets it into `poor` / `average` / `excellent` for quick triage. Reflects visual qualities
like lighting, composition and clarity - not whether the subject matter is correct or matches a
prompt. A technically accurate but flatly-lit, cluttered photo can score low; a blurry but
beautifully lit one can score comparatively higher.

*New in v0.8.0*: With `style_context=true`, `photographic_aesthetic_applicable` says whether the score is being read in the medium it was trained on (since 2026-12-24 only then; `photographic_aesthetic`, a copy of `score`, was removed). If the optional `[iqa]` extra is installed, it also executes a MUSIQ model for `technical_quality`. (An Ollama-backed `artistic_judgment` was retired on 2026-11-06: interpreting the score is the calling model's job.)

Note that `score_aesthetics` is the only tool besides `measure_framing` that loads the CLIP
backbone (~1.7GB), and it loads it on first use — a server that is only ever asked for captions or
OCR never pays for it.

> **Rates photography, not fine art.** Tested live on Hokusai's *The Great Wave off Kanagawa*: a
> world-famous masterpiece still scored only 5.83 ("average"). The predictor is trained on human
> ratings of photographs (LAION/SAC/AVA), so it has no calibrated sense of quality for paintings,
> illustrations, or other non-photographic content — treat scores on that kind of image as noise,
> not signal. A flat vector-style graphic (a plain solid-color circle) falls in the same trap: a
> crisp version and a heavily blurred, noised version of the same graphic scored 4.19 and 4.16 —
> functionally identical, since there was almost no photographic detail there for blur to remove.
> Re-run on an actual photograph (`tests/sample.jpg` at Gaussian blur σ = 0, 2, 6, 15) and the score
> drops monotonically — 5.23 → 4.40 → 4.08 → 3.95 — confirming blur sensitivity works correctly
> within the tool's documented scope. The first result was a test methodology problem, not a
> defect: score on photographs, not flat graphics.
>
> **v0.7.0: `compare_with` routes to the predictor's actual calibrated use — like-with-like comparison —
> instead of a single absolute number.** Set it to a reference image and both are scored; the result becomes
> `{image, reference, delta, preferred}` per page, where `preferred` is `"image"` / `"reference"` / `"tie"`
> (tie when `|delta| < 0.05`, since a smaller gap is noise, not a real preference). With `style_context=true`,
> both images are classified and a `cross_medium_warning` is added when the media differ — comparing a
> photograph against a painting is out of the predictor's calibrated scope even in relative mode. Re-verified
> live: the same image compared against itself returns `delta: 0`, `preferred: "tie"`. This does not
> recalibrate the absolute score — an oil painting still lands around 5.8 on its own — the relative delta is
> the actionable output, and only within a shared medium.

### measure_framing ✦

Measures how an image frames its main subject (named `critique_composition` until 2026-11-03): locates the
subject, says where it sits and how much of the frame it fills, checks it against the rule of thirds, and —
when asked — has Moondream2 say what looks off. It measures framing rather than
judging it: the prose trails frontier critiques by about 7 points of word overlap. Florence-2 locates the subject, a from-scratch geometry function measures its framing,
`score_aesthetics`'s CLIP/LAION predictor scores the shot, and Moondream2 is consulted only when the
score is low enough to need an explanation.

This is the second tool, alongside `spatial_relations`, that isn't just a model wired in: no single
model in the stack combines localization, framing, and a quality judgment into one answer.

#### Arguments:

- **src**: A file path or URL to the image file that needs to be processed.
- **target_subject**: Name of the main subject, e.g. `"the dog"`. Optional — omit it and Moondream2
  names the subject (returned as `subject`) and Florence-2 boxes that name; with no single subject, the
  most prominent dense region (area weighted toward the centre) is used.
- **low_score_threshold**: Aesthetic score below which Moondream2 is asked to explain why. Defaults
  to `0` (off; `5.0` until 2026-12-24). Pass `10` to get the note on every image.
- **style_context**: Same as `score_aesthetics`'s argument of the same name — adds `style` and
  `style_distribution` to the result. Defaults to `false`.
- **check_background**: Adds `background: {busy, reliability}`, Moondream2's yes/no on whether the
  background competes with the subject (agreed with a person's blind calls on 69% of 52 held-out photos;
  about 10 s). Defaults to `false`.
- **compare_with**: Path or URL of a reference image. When set, both the image and the reference are
  critiqued and the result becomes `{image, reference, delta, preferred}` (plus `cross_medium_warning` when
  `style_context=true` and the media differ) — same like-with-like framing as `score_aesthetics`'
  `compare_with`. The reference is critiqued without a `target_subject` (auto-detected). Defaults to `None`
  (single-image critique).

#### Returns:

`image_size`, `subject_box`, `aesthetics` (the same shape `score_aesthetics` returns), and `framing`:
`centroid`, `thirds_offset` (distance from the nearest rule-of-thirds gridline intersection, near 0
for a well-composed shot), `center_offset` (distance from dead-centre, for comparison), and
`nearest_gridpoint` — both offsets normalized by the frame's diagonal, so they are comparable across
image sizes — plus `horizontal` (left, left_third, center, right_third, right) and `vertical` (top,
upper_third, middle, lower_third, bottom), the fifth of the frame the box centre falls in, and `size`
(small < 0.10 of the frame, medium < 0.40, large < 0.75, else fills) with the exact `area_share`. When the aesthetic score is below `low_score_threshold`, a `critique` field carries
Moondream2's plain-language explanation.

If no subject can be located (an empty or genuinely featureless image), returns a soft-failure shape
— `image_size`, `aesthetics`, and a `note` explaining why (with `target_subject`, the name not found, when
one was given) — rather than raising, the same convention `spatial_relations` uses when none of its requested
objects are found.

Since 2026-12-07 a located subject also carries `subject_source` (`caller`, `moondream_named` or
`dense_region_fallback`: how the box was chosen) and `subject_box_norm` (0-1000). With `compare_with`, the
caller's `target_subject` is looked for in the reference too (before, the reference always picked its own
subject); a reference without it auto-picks and says `target_subject_not_found`. When both sides located a
subject, `framing_diff` reports image minus reference for `area_share`, `thirds_offset` and `center_offset`,
and `placement_changed` for `horizontal`, `vertical` and `size`.

#### Limits

Inherits `score_aesthetics`'s CLIP backbone cost, its photography-only calibration (see above), and
`spatial_relations`'s detection caveats: a vague or wrong `target_subject` grounds onto whatever
Florence-2 finds closest, the same way an ambiguous class name misleads `detect_objects` — tested
live with `target_subject="face"` against a photo with no face in it, which still returned a box
spanning most of the frame instead of reporting nothing found.

Auto-detection (omitting `target_subject`) is only informative when the photo has one clear,
smaller foreground subject. Tested live: on a night street scene with a clear light source, it
picked a real, off-center subject and reported meaningfully off-center framing. On a busy
whole-frame composition (a woodblock print, a hand holding a passport), it picked a box spanning
nearly the entire image, which trivially reports as "centered" — not because the composition is
centered, but because a near-full-frame box always is. The rule-of-thirds check only considers the
primary subject's box; it does not account for secondary subjects, leading lines, or other
compositional techniques.

### process 🔼

Processes an image file with a custom prompt using the Florence-2 model. Useful for Florence-2
task tokens this server does not expose as their own tool.

#### Arguments:

- **src**: A file path or URL to the image file that needs to be processed.
- **prompt**: A custom prompt for the Florence-2 model.

## Options

- **--model**: The Florence-2 model used for captioning, OCR, detection and grounding.
- **--ocr-languages**: Languages EasyOCR loads, repeatable. Defaults to `en`; each extra language is another
  recognition model downloaded and held in memory.
- **--moondream-model** / **--moondream-revision**: The Moondream2 model and revision backing `query_image`.
- **--sam2-model**: The SAM2 model backing `spatial_relations`. Defaults to `sam2.1-hiera-small`; measured on
  CPU, `tiny` is ~0.06s faster per call for a slightly worse mask, and `base-plus` roughly doubles inference
  time for a marginal gain.
- **--grounding-dino-model**: The Grounding DINO model backing `count_objects`. Defaults to
  `IDEA-Research/grounding-dino-tiny` (~690MB); `grounding-dino-base` roughly triples the download for a
  marginal gain on the short noun phrases this server sends.
- **--aesthetic-model**: The CLIP model backing `score_aesthetics` and `measure_framing`. Defaults to
  `openai/clip-vit-large-patch14`, the checkpoint the LAION aesthetic head was trained against — swapping this
  invalidates the head's weights, so change it only alongside a matching head.
- **--memory-mode**: How long each model stays in memory after its last use. See
  [Memory modes](#memory-modes) below.
- **--idle-timeout**: Deprecated alias for `--memory-mode` expressed in minutes; overrides it when given.
- **--memory-budget**: Optional cap, in GB, on the total size of loaded models. See
  [Memory modes](#memory-modes) below.
- **--memory-reserve**: Free memory, in GB, every model load and heavy call must leave for everything else on the
  machine (default 2). Raise it if other programs need room.
- **--allow-urls**: Let tools open images and PDFs from public http(s) URLs. Off by default. See
  [Where images may come from](#where-images-may-come-from).
- **--allow-local-network**: Let tools open images and PDFs from Windows network shares and from http(s) URLs of
  devices on the local network, including web services on this computer. Off by default.
- **--transport**: `stdio` (default; each client starts its own server) or `streamable-http` (one long-lived server
  that several clients share by URL, `http://HOST:PORT/mcp`). See [docs/shared_server.md](docs/shared_server.md).
- **--host** / **--port**: Where the `streamable-http` server listens; `127.0.0.1` and `8765` by default. Any
  host other computers can reach also needs **--allow-remote**: there is no authentication, so anyone who reaches the port
  can read any image or PDF you can.
- **--device**: Torch device all models load onto, e.g. `cpu`, `cuda`, `cuda:1`, `mps`. Auto-detected (MPS,
  then CUDA, then CPU) when unset. Set this to pin the server to a specific accelerator, force CPU on a shared
  GPU box, or target a non-default GPU index — including a GPU-equipped cloud VM, since this is a plain local
  process with no separate cloud deployment path of its own.

## Where images may come from

By default every tool opens only files on the computer the server runs on. Two options widen that, and they are
independent:

| Source | Default | `--allow-urls` | `--allow-local-network` |
| --- | --- | --- | --- |
| Local file, or a drive mapped to a letter | yes | yes | yes |
| Public http(s) URL | no | yes | no |
| http(s) URL of a device on the local network, or of this computer | no | no | yes |
| Windows network share (`\\server\share`) | no | no | yes |
| Windows device path (`\\.\...`) | no | no | no |

Three ways to set them:

- **Command line:** add the option to the server's arguments in your client's config.
- **Environment:** set `FUSION_VISION_ALLOW_URLS` or `FUSION_VISION_ALLOW_LOCAL_NETWORK` to `true` in the server's
  `env` block.
- **`.mcpb` bundle:** the **Allow internet URLs** and **Allow local network** switches (in bundles built after v0.8.2).

`server_status` reports the current setting as `image_sources`, and the server tells the assistant at connect time.
A refused source returns an error that says which option would allow it.

A URL is judged by the address it resolves to, not by its name. Every redirect is checked again, and so is the address
actually connected to. If your system uses an HTTP proxy, the proxy makes the connection, so that last check does not
apply. These options cover images the assistant asks for; model weights still download from their hosts on first use.

## Memory modes

The models are large, so a server left running can hold several gigabytes. `--memory-mode` sets where you sit on
the trade between memory and speed. When installing the `.mcpb` bundle, the same setting is offered as the
**Memory mode** configuration field, so it can be chosen without touching a command line.

| Mode | Behaviour | Choose it when |
| --- | --- | --- |
| `aggressive` | Releases after **5 minutes** of inactivity. | Memory is tight, or you work in short scattered bursts. Lowest memory of the presets. |
| `standard` | Releases after **10 minutes** of inactivity. **Default.** | General use — repeat calls stay fast during a burst of work, and the memory comes back once the work stops. |
| `persistent` | Never releases on a timer; models stay loaded for the server's lifetime unless memory runs short (below). | Throughput matters more than memory, e.g. a dedicated machine or a long batch job. Highest memory, fastest. |
| *a number* | Releases after that many minutes, e.g. `--memory-mode 30`. | You know your own working rhythm and want to match it. `0` is the same as `persistent`. |

Every mode reloads automatically on the next request, so none of them can lose work — only time. Releasing is
also per model: a session that only ever captions never loads SAM2 or the CLIP backbone in the first place, so
these settings govern what is held *after* use, not what gets loaded.

**Whatever the mode, a load has to fit.** Before loading a model the server reads the machine's free memory and
compares it with that model's estimated size (`MODEL_MEMORY_GB` in `constants.py`). If it is short, the least
recently used idle models are released first; a model in the middle of a call never is. If a load still cannot fit
in free commit (Windows' RAM + pagefile allowance, past which allocations fail), the call returns a tool error
naming the model, what it needs and what is free, instead of the server dying. Short on RAM alone, it loads anyway
and logs a warning, since the cost there is paging, not a crash. `--memory-budget GB` adds a cap of your own: idle
models are released to keep the loaded total under it. Every load logs its estimate, the free memory and what it
actually took.

The same applies to each heavy call on a model that is already loaded, because a call can need far more than the model
holds between calls (SAM 3 holds about 3.6 GB and briefly needs 3.5 GB more inside every call). A call that fits runs
at once, beside others; one that doesn't waits for other running calls to finish rather than piling its peak on
theirs, and with nothing else running it releases idle models first or returns the same clear error.

Between calls, a background check every 5 seconds releases idle models early when the machine runs short, whatever
is using the memory: any idle model once free commit drops under 4 GB, models idle 30 seconds or more under 4 GB of
free RAM, and models idle 2 minutes or more once free RAM falls under a quarter of the total. It also watches
whether the system is paging other programs out to keep RAM free (Windows' Pages Output/sec, Linux's memory pressure
stall information), which free RAM alone hides: while that lasts with RAM under a quarter free, it releases one model
idle 30 seconds or more every 5 seconds. The memory modes above
are therefore the longest a model stays idle, not a promise that it stays that long.

`server_status` shows the current picture: which models are loaded and what each holds, live free memory, heavy
calls running, and the last 20 loads, releases (with the reason) and refusals. A refusal's message points to it.

There is deliberately no "release after every call" mode. The idle timer is restarted by attribute lookup, so a
timeout short enough to approximate one would also fire mid-inference, while the caller still holds a live
reference and nothing is actually freed. Set a small number of minutes instead if you want memory back quickly.


## License

This application is licensed under the MIT License. See the [LICENSE](LICENSE) file for more details.
