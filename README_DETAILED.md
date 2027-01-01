# FusionVisionMCP reference

Every tool, argument and option, what comes back, and how far each result can be trusted. To install and connect the
server, start with the [README](README.md#quick-start). When something goes wrong, see
[troubleshooting](docs/troubleshooting.md).

> [Images and pages](#images-and-pages) | [How to read the figures](#how-to-read-the-figures) | [Tools](#tools) |
> [Options](#options) | [Where images may come from](#where-images-may-come-from) | [Memory](#memory) |
> [Models](#models) | [Licence](#licence)

## Images and pages

Tools take `src`, the path of a local image or PDF. `batch_analyze_images` takes a list of them as `srcs`. URLs and
network shares work only if the server was started to [allow them](#where-images-may-come-from).

- **Formats:** PNG, JPEG, WebP, GIF, BMP, TIFF, AVIF, ICO and PDF, recognised by content, not by file name. Convert
  others (HEIC, JPEG 2000, PSD, EPS) first.
- **As you would see them:** photos are turned upright when the camera recorded a rotation, and boxes are in the upright
  image's pixels. Transparency is put on white, or on black when the artwork's edges are nearly white. 16-bit images are
  scaled to 8 bits.
- **Pages:** a PDF or multi-page TIFF is read as one image per page. `pages` picks pages, numbered from 1, in the order
  given: `[3, 1]`. Without it, every page is read. `spatial_relations` and `measure_framing` use one page, the first in
  `pages`, and `compare_with` uses the reference's first page; on a longer file the result says which page was used.
- **Limits:** one image may have 178 million pixels, the pages asked for from one PDF 500 million together (about 1,000
  Letter pages), a download 100 MB or 120 seconds, and a question 2,000 characters.

Boxes are `[x1, y1, x2, y2]` in pixels and can be passed from one tool to another. `bboxes_norm` gives the same boxes on a
0-1000 scale per axis.

## How to read the figures

The figures come from the project's own benchmark, mostly on images the tools had not been tuned on. They say how often a
tool was right on those sets, not how often it will be right on yours. Times are for a laptop CPU with the models already
loaded.

Three habits follow from them:

- **No tool proves that something is present or absent.** Small vision models and detectors both report things that are not
  there.
- **An empty `ocr` result on an image with no text is correct.** Asking another tool to supply the text is how invented
  text gets in. About 1 in 17 images with no text returns a stray word or number instead.
- **Results carry their own reliability.** Look for `answer_confidence`, `kind_reliability`, `count_agreement`,
  `count_reliability` and `trust`.

## Tools

| Tool | Answers | Time per image |
| --- | --- | --- |
| [`ocr`](#ocr) | What does the text say? | 5-20 s |
| [`caption`](#caption) | What does this show? | 14 s |
| [`query_image`](#query_image) | A specific question | 5 s |
| [`classify_image`](#classify_image) | Which of these labels fits? | under 1 s |
| [`detect_objects`](#detect_objects) | Where is it? | 7 s |
| [`count_objects`](#count_objects) | How many? | 20 s |
| [`dense_region_caption`](#dense_region_caption) | What is where, without naming anything? | not measured |
| [`segment`](#segment) | What is the outline of the thing here? | 0.6 s |
| [`spatial_relations`](#spatial_relations) | Do they touch? Is one inside the other? | 5-10 s |
| [`estimate_depth`](#estimate_depth) | Which is nearer the camera? | 0.35 s |
| [`score_aesthetics`](#score_aesthetics) | Which shot looks better? | 1 s |
| [`measure_framing`](#measure_framing) | Where does the subject sit in the frame? | not measured |
| [`batch_analyze_images`](#batch_analyze_images) | One operation over many images | the tool's own time |
| [`process`](#process) | Raw Florence-2 tasks | not measured |
| [`server_status`](#server_status) | What is loaded, and why was that slow? | at once |

### ocr

Reads the text in an image verbatim, in reading order. Side-by-side columns are read one at a time.

**How far to trust it.** Pages we generated come back with 99% of lines exact. Real images are harder: 87% of lines on app and
web screenshots, 78% on game screens and 70% on documents. On photos it finds the text a question asks about 78% of the
time, and on blurred photos 70% of key phrases. Text the reader is unsure of is dropped, not garbled, so a missing line does
not mean there is no text. Small or angled text in busy photos can be missed, and handwriting is not read.

| Argument | Default | |
| --- | --- | --- |
| `detail` | `false` | Return a dict per page: `text`, `text_regions` (`text`, `confidence`, `box` and `source` for each line) and `image_size`; `rotated_degrees` when a sideways page was turned. `respells`, on a line added by the sharpened reading or the second reader (`source: "ocr_second"`), gives the earlier line it reads differently |
| `lfm_read` | `true` | On a page with text, a vision model also transcribes it, and lines the OCR missed are added at the end. It finds more on blurred pages (54% to 70% of key phrases) and photos, for about 5 s more. Those lines are its reading: they have no box |
| `tables` | `false` | Also return tables as cells, boxes and Markdown. `true` returns few but dependable tables; `"aggressive"` finds more and is right about half the time |

**The same line twice.** English pages are read a second time, sharpened, and on about a third of the benchmark's pages that reading
spells some lines differently ("Nomal" and "Normal"). Both are returned, the second near the end, because either one may be
right: keeping only one lost correct text. `detail=true` marks them with `respells`. The vision model's lines can repeat text too, and are not
marked.

**The second reader.** On English pages another model, OpenOCRv2, reads each line again from the same pixels. Where its letters or
digits differ, its line is added near the end. On 1,000 new photos that found 69.7% of the words instead of 67.2% and lost
almost none, but only about half of the new words it adds are right, so treat such a line as an alternative and not as more text.
Most pages get a few or none; a page of small, hard text can get dozens. It is an 88 MB download.

**Tables.** With `true`, a table is returned only where two readers agree on its rows and columns. On clean rendered pages
all 59 tables it returned were right, and on real documents 5 of 6, but it finds only about 1 real table in 8 and never a
partly ruled one. `"aggressive"` found 63% of real tables, and about half of those it returned were right; on clean rendered pages 91
of 93 were right. An empty `tables` does not mean there is no table.

**When nothing is found.** The page is read again with larger models (139 MB, downloaded the first time). They find text on some
photos that looked empty, and make an image without text take about 7 seconds. This works for English only.

**Other languages.** `--ocr-languages` sets them. Most Latin-script languages, Chinese and Japanese use the same engine as
English. Any other (Korean, Russian, Greek, Arabic, Hindi and so on) switches `ocr` to EasyOCR. The second readings and
`tables` work for English only.

### caption

Describes an image in one paragraph. By default it starts with `Image type: <x>.` and, when the image has text, ends with
`Visible text: "..."`.

**How far to trust it.** It names 73% of the key facts in an image, and about 1 in 8 objects it names is not there. The
image type is a best guess, right about 7 times in 10. The `Visible text` line is `ocr`'s own reading and is reliable; text
quoted inside the prose is not, because the captioner misspells names. If the OCR engine cannot load, the caption still
comes back, and that line says the text was not read.

| Argument | Default | |
| --- | --- | --- |
| `region` | none | `[x1, y1, x2, y2]`: describe only this part, at full resolution. It named the answer to a question about a region 80% of the time, against 68% for the whole image |
| `deep` | `false` | A longer description, about 142 words instead of 94, in about 35 s. It names more facts by saying more, and more objects that are not there |
| `read_text` | `true` | End with the `Visible text` line, up to 400 words. A longer text says how many words were left out; `ocr` returns them all |
| `image_type` | `true` | Start with the `Image type` line, one of 24 kinds |
| `verify_text` | `false` | Check text quoted in the prose against `ocr`. Adds `caption_corrected`, `corrections` and `text_regions`. Fails if the OCR engine cannot load |
| `verify_objects` | `false` | Look for each common object the prose names with a detector. On fresh photos an object it could not find was invented 93% of the time. Photos only |
| `structured` | `false` | Return a dict with `caption`, `caption_model`, `image_type_detail` and, when there is text, `visible_text_info` |

Returns one string per page, or one dict per page with `structured`, `verify_text` or `verify_objects`.

### query_image

Answers a free-form question about an image. The answer is a small vision model's opinion, not a measurement.

**How far to trust it.** On 916 new questions it was right 94% of the time on yes/no questions, 82% on colours, 75% on
reading text and 81% on the rest. `answer_confidence.probability` is the calibrated chance that this answer is right:
answers with `status: "confident"` were right 95% of the time, `"uncertain"` ones 79%. Asked "is there a X?" about absent
objects, it said yes 42% of the time on a hard set. Don't turn an open question into "is it X?": it agrees with a wrong
suggestion about 1 time in 8.

| Argument | Default | |
| --- | --- | --- |
| `question` | required | Plain English, one thing at a time |
| `verify_presence` | `false` | Check a yes to "Is/Are there X?" with `detect_objects`, then `count_objects`. If neither finds X the answer becomes "No.". Wrong yes answers fell from 17.6% to 6.9%, and 99.6% of present things were still found. About 11 s more on a yes |
| `presence_check` | `true` | Before a What/Which/Who/Where question, check that the thing is there. About 4 s |
| `check_consistency` | `false` | Ask a rephrased question too, and compare. A flagged answer was wrong 4.7 times as often, but only 31% of wrong answers are flagged. A flagged answer may add `cross_check`, a measurement from the tool that fits the question |
| `include_context` | `false` | Add `context_used`: what the model was given besides the image and the question |
| `confidence` | `true` | Add `answer_confidence` |
| `structured_analysis` | `false` | Look for AI-generation defects instead (below). Cannot be combined with `check_consistency` or `verify_presence` |

Returns per image: `answer`, `kind`, `kind_reliability`, `answer_confidence`, and a `note` when the answer is that there is
none or when the fallback model answered.

**`structured_analysis`** scores each hand and face it finds, reads generator signatures in the metadata, and lists text
the OCR could barely read. It returns `observations`, `anomalies` and `defect_status`. An anomaly means "look here". The hand
and face check caught 45% of defective images and flagged 16% of clean ones, so neither result is a verdict. Extra arms and
fused bodies are usually missed, and missing metadata means nothing. `text_check` appears only when the text could not be
checked.

### classify_image

Picks which of your `labels` (2 to 200 short names) an image shows, with a probability for each. Use it whenever you can
list the possible answers: it is faster and more accurate than `query_image`.

**How far to trust it.** About 80% right on everyday photos, and 98% on well-known species, landmarks and art styles. At
probability 0.5 or more it was right about 83% of the time on everyday photos. It always returns one of your labels, even
when none fits, so add a catch-all such as "something else".

Returns per image: `label`, `probability` and `ranking`, every label with its probability.

### detect_objects

Finds a named object and returns boxes and center points, best first.

**How far to trust it.** The first box lands on a real instance 71-73% of the time. The rest are candidates, whatever their
score, so the number of boxes is not a count. A box is not proof that the object is there: it boxed 21% of absent objects
that would fit the scene, and found 84% of present ones.

| Argument | Default | |
| --- | --- | --- |
| `object_name` | | A short noun phrase: "person", "the red mug". Specific names work better |
| `object_names` | none | Up to 12 names in one call, instead of `object_name`. The result is keyed by name |
| `max_boxes` | every box | Keep only the first N boxes, and add `total_candidates` and `boxes_truncated` |
| `masks` | `false` | Add each box's outline as COCO RLE. The first box's outline overlapped the true one at 0.81 IoU |
| `cutouts` | `false` | Add a transparent PNG of the object in each of the first 10 boxes, with refined edges |
| `return_annotated` | `false` | Save a copy with the boxes drawn, and return its path |

Returns per image: `bboxes`, `points`, `labels`, `scores` and `trust` (`"top"` for the first box, `"candidate"` for the
rest), `bboxes_norm`, `image_size`, and `detector`, the model that ran. The figures above are for `"sam3"`. Without
[access to SAM 3](docs/troubleshooting.md#sam-3-access) the fallbacks `"grounding_dino"` and `"florence2"` answer, and they
box absent objects far more often.

Boxes cannot show whether two things touch, because they overlap as soon as one is in front of the other. Use
[`spatial_relations`](#spatial_relations).

### count_objects

Counts a named object. Use this for "how many", not `detect_objects`.

**How far to trust it.** Exact on 64% of photo counts and 81% of flat-image counts (clip art, charts, screenshots),
on images used before. Charts are weaker: 59%, and a wrong count can be far off.
`count_agreement` is the best guide for one result. How often a count of 1 or more was exact:

| | Photos, object present | Photos, absent ones included | Flat, object present | Flat, absent ones included |
| --- | --- | --- | --- | --- |
| Second model agreed | 85% | 67% | 94% | 89% |
| Second model differed | 37% | 31% | 58% | 54% |

You rarely know whether the object is there, so read both. The absent objects in the photo set were chosen to resemble
something visible, which makes that column harder than everyday use. A count of 0 carries no such figure.

| Argument | Default | |
| --- | --- | --- |
| `object_name` | required | A short noun phrase |
| `lfm_check` | `true` | Two vision models check the detector's count. The figures above describe this. `false` gives the detector's own count, faster and less accurate |
| `threshold` | `0.425` | The photo detector's score floor. Raise it when look-alikes are counted. Any other value turns off the model checks on photos |
| `adaptive_threshold` | `true` | Raise the floor when strong and weak detections are clearly apart. `false` also turns off the model checks on photos |
| `clip_art` | `false` | Count with the flat-image detector even if the image was taken for a photo |
| `verify_silhouette` | `true` | When one region is found, measure the notches in its outline as `silhouette`. It never changes `count` |
| `vqa_estimate` | `false` | Also ask a vision model, as `estimates.vqa` |
| `consensus` | `false` | Also count matching region captions. Agreement here is not evidence |
| `return_annotated` | `false` | Save a copy with the counted boxes drawn, and return its path |

Returns per image: `count`, `bboxes`, `points`, `labels` and `scores` (null when the counting model gives none),
`count_basis` (the step that set the count), `detector_count`, `count_agreement` and `count_reliability`. On flat images
no detector runs unless the counting model is unavailable, its reply cannot be read, or the name is as vague as "object",
so `detector` is null and there is no `detector_count`.

- **Crowds:** report `crowd_range` instead of `count` when it is there. It held the true count for about 80% of crowds. If
  you expect only a few objects, its presence suggests `count` is too high.
- **`possibly_more`:** if its `upper` is above `detector_count`, there are about even odds of more. If they are equal, the
  detector's count was rarely too low.
- **Presence:** 0 is the best local sign that something is absent, not proof. Look-alikes are often counted.
- **Known failures:** overlapping objects merge into one, so a low count can mean "could not separate them". A patterned
  object can be counted part by part: a spotted ball asked for as "ball" came back as 19.

### dense_region_caption

Lists what is in an image without naming anything first: a short caption and a box for each region.

**How far to trust it.** It finds about 74% of labelled regions, but the boxes are loose (about 25% overlap with the true
ones) and the captions are hints. Returns per image: `labels`, `bboxes`, `points` and `image_size`.

### segment

Outlines whatever is at a `box` or under your clicks (`points`), without naming it. Use it when you know where something is
but `detect_objects` cannot name it.

**How far to trust it.** Overlap with the true outline averaged 0.80 IoU from a box, 0.72 from three clicks and 0.60 from
one, so without a box at least three clicks on the object are needed. Small objects are weaker. `predicted_iou` is the
model's own estimate, not a probability.

`cutout=true` also saves the object as a transparent PNG. Returns per image: `mask` (COCO RLE), `prompt`, `predicted_iou`,
`reliability`, `mask_box`, `area_share` and `image_size`.

### spatial_relations

Measures how named objects sit relative to one another: whether they touch, the gap between them, and whether one is inside
another.

**How far to trust it.** Contact was right 92% of the time and containment 84%. It locates each name and measures whatever
it found, so a name that is not in the image can land on something else. `same_box: true` on a pair means both names landed
on the same region: treat that pair as unmeasured.

| Argument | Default | |
| --- | --- | --- |
| `objects` | required | The names to compare. It uses one instance per name and at most 12 names. One name alone is measured, with nothing to compare |
| `boxes` | none | Which instance you mean when the image shows several: one box, or null, per name. With the correct boxes, contacts found went from 88 to 99 of 106. Leave it out when there is one of each |
| `masks` | `false` | Add each object's outline as COCO RLE |

Returns `objects` (each with `id`, `box`, `score`, `area` and shape measurements), `relations`, `not_found`,
`truncated_objects` and `image_size`. Each pair in `relations` has:

- `state`: separate, touching or overlapping.
- `gap` and `embed_depth` in pixels, and as a share of the image diagonal.
- `a_inside_b`: the share of a's area that overlaps b's own material.
- `a_enclosed_by_b`: the share of a within b's outline. Use this for "is X in Y", such as tea in a cup seen from above.
  Something held in front of an object also counts as enclosed.

Outlines are worked out on a 256 x 256 grid, so detail finer than about 1/256 of the longer side is lost.

### estimate_depth

Ranks which parts of an image are nearer the camera. It gives relative depth, not distances, and values cannot be compared
between images.

**How far to trust it.** Of two objects clearly at different distances, the nearer was ranked nearer 97% of the time. Of two
pixels whose depths differed by 25% or more, 90%. Things at about the same distance are not reliably ordered. A box is read
by its median, background included, so give tight boxes, or points on thin and open objects such as a pole or a tree.

Give `boxes`, `points` or both. Each gets `closeness`, from 0 (farthest) to 1 (nearest), and a `rank` (1 is nearest).
`depth_map` (default `true`) also saves a greyscale depth map (white is nearest) and returns `depth_map_path`.

### score_aesthetics

Scores how good a photo looks, on a scale of about 1 to 10. Use it to compare edits or shots of one subject.

**How far to trust it.** Its ranking agrees moderately with reference ratings (rank correlation about 0.5). Scores a few
tenths apart are not a reliable preference, and one score on its own is not a verdict. It was trained on photographs:
Hokusai's *The Great Wave* scores 5.83.

- `compare_with`: a reference image. Adds `delta` (image minus reference) and `preferred`, which is `"tie"` under 0.05.
- `style_context`: also name the medium, and say whether a photographic score applies to it.

Returns per image: `score`, `rating` and `technical_quality` (0-100: sharpness, noise and exposure).

### measure_framing

Measures where the main subject sits in the frame and how much of it the subject fills. It does not say whether the shot
works.

**How far to trust it.** Its subject box matched a person's 84% of the time, the position 80-90% and the size class 76-82%.
On a busy picture with no single subject it can box nearly the whole frame, which then reads as "centered".

| Argument | Default | |
| --- | --- | --- |
| `target_subject` | none | The subject's name. Without it a small model picks one, in about 10 s more, and can pick the wrong thing |
| `compare_with` | none | A reference image. Both are measured, with `delta`, `preferred` and `framing_diff` |
| `check_background` | `false` | Add a yes/no on whether the background competes with the subject. It agreed with a person on 69% of photos |
| `style_context` | `false` | Also name the medium |
| `low_score_threshold` | `0` | Below this aesthetic score, a small model writes a short critique. A weak opinion; `10` always writes one |

Returns `subject`, `subject_box`, `subject_source`, `aesthetics`, `image_size` and `framing`: `horizontal` and `vertical`
(the fifth of the frame the subject's center is in), `size`, `area_share`, `thirds_offset` (near 0 on a rule-of-thirds point)
and `center_offset`. If no subject is found, a `note` says so.

### batch_analyze_images

Runs one `operation` over many images: `caption`, `ocr`, `detect`, `count`, `dense_caption` or `query`. Each image gets what
the matching tool returns at its default settings (`count` without `silhouette`). `detect` and `count` need `object_name`;
`query` needs `question`.

Returns one entry per image, in order: `src`, `success`, and `result` or `error`. One failure does not stop the rest.

### process

Runs a raw Florence-2 task token such as `<OD>` or `<REGION_PROPOSAL>`, given as `prompt`, for tasks the other tools don't
cover. Plain English does not fail: it returns confident nonsense.

### server_status

Reports which models are loaded, what memory they hold and what is free, heavy calls running now, and recent loads,
releases and refusals with their reasons. `image_sources` says whether URLs and the local network are allowed. It loads no
model.

## Options

Add these to the server's arguments in your client's config. `fusion-vision-mcp --help` lists them too, and
`fusion-vision-mcp --version` prints the version.

**What it may open and who may connect**

| Option | Default | |
| --- | --- | --- |
| `--allow-urls` | off | Open images from public web addresses. See [below](#where-images-may-come-from) |
| `--allow-local-network` | off | Open images from network shares and devices on your network |
| `--transport` | `stdio` | `streamable-http` runs one server that several clients share. See [the shared server guide](docs/shared_server.md) |
| `--host`, `--port` | `127.0.0.1`, `8765` | Where the shared server listens |
| `--allow-remote` | off | Needed for any `--host` other computers can reach. There is no password: anyone who reaches the port can read any image or PDF you can |

**Memory and hardware**

| Option | Default | |
| --- | --- | --- |
| `--memory-mode` | `standard` | How long idle models stay loaded. See [Memory](#memory) |
| `--memory-budget` | none | Cap, in GB, on the total size of loaded models |
| `--memory-reserve` | `2` | GB every load must leave free for other programs |
| `--idle-timeout` | none | Old name for `--memory-mode`, in minutes |
| `--device` | automatic | `cpu`, `cuda`, `cuda:1` or `mps`, for the PyTorch models. These always use the CPU: the ONNX models (default LFM2.5-VL, PP-OCRv6, OpenOCRv2, MUSIQ), LFM3-VL, DPT-Hybrid, ViTMatte, Table Transformer and Heron |

**Models and languages**

| Option | Default | |
| --- | --- | --- |
| `--ocr-languages` | `en` | Repeat it for several, using EasyOCR's language codes |
| `--caption-model` | `lfm-onnx` | `florence2` is faster and names less |
| `--vqa-model` | `lfm-onnx` | What answers `query_image`. `moondream` is slower and less accurate |
| `--model` | Florence-2 large | |
| `--sam2-model` | `sam2.1-hiera-small` | `base-plus` takes about twice as long for a small gain |
| `--grounding-dino-model` | `grounding-dino-tiny` | |
| `--aesthetic-model` | CLIP ViT-L/14 | The scoring head was trained on this one, so another model gives meaningless scores |
| `--moondream-model`, `--moondream-revision` | Moondream2, fixed commit | Runs Python code from the repository you name: use only one you trust |

Changing a model means the figures on this page no longer describe your results.

## Where images may come from

By default every tool opens only files on the computer the server runs on. Two options widen that. Neither turns on the
other.

| Source | Default | `--allow-urls` | `--allow-local-network` |
| --- | --- | --- | --- |
| Local file, or a drive mapped to a letter | yes | yes | yes |
| Public http(s) URL | no | yes | no |
| http(s) URL of a device on the local network, or of this computer | no | no | yes |
| Windows network share (`\\server\share`) | no | no | yes |
| Windows device path (`\\.\...`) | no | no | no |

You can also set the environment variables `FUSION_VISION_ALLOW_URLS` or `FUSION_VISION_ALLOW_LOCAL_NETWORK` to `true`, or,
in `.mcpb` bundles from v0.9.0 on, use the **Allow internet URLs** and **Allow local network** switches.

A URL is judged by the address it resolves to, not by its name. Every redirect is checked again, and so is the address
actually connected to. If your system uses an HTTP proxy, the proxy makes the connection, so that last check does not apply.
These options cover the images your assistant asks for; model weights still download from their publishers on first use.

## Memory

Each model loads the first time a tool needs it and is released after a period without use. The next call loads it again, so
releasing costs time, never results.

| `--memory-mode` | Releases a model after |
| --- | --- |
| `aggressive` | 5 minutes idle |
| `standard` | 10 minutes idle |
| `persistent` | Only when memory runs short |
| a number, such as `30` | That many minutes idle |

Whatever the mode:

- **A load or heavy call has to fit.** The server compares what the model needs with what is free, and releases the least
  recently used idle models to make room. A model in the middle of a call is never released. If it still cannot fit, you get
  an error naming the model and the shortfall instead of a crashed server.
- **It watches between calls.** When the machine runs short, whatever is using the memory, idle models are released early.
- **`server_status` explains it:** what is loaded, what is free, and why each release or refusal happened.

## Models

[How it works](README.md#how-it-works) lists which model does what. Weights are not part of this repository: each model
downloads from its publisher on first use and is kept in the usual Hugging Face cache.

Every default model is loaded at a fixed commit, so a change to its repository cannot reach you until a new release of this
server. A model you choose with an option follows that repository's latest version. Only Moondream2 runs Python code from its
repository.

If the captioning model cannot load, `caption` falls back to Florence-2 and `query_image` to Moondream2. If SAM 3 cannot
load, `detect_objects` falls back as described [above](#detect_objects). To see which model answered, look at `detector`, at
`query_image`'s `note`, or at `caption_model` with `caption(structured=true)`.

## Licence

MIT; see [LICENSE](LICENSE) and [CREDITS.md](CREDITS.md). Model weights keep their own licences. LFM2.5-VL and LFM3-VL use
the LFM Open License v1.0, which restricts commercial use by organisations with $10 million or more in annual revenue. SAM 3
uses Meta's SAM licence and needs approval on Hugging Face.
