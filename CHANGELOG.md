# Changelog

What changed for people who use the server. Figures are from the project's own benchmark, on images the change was not
tuned on, unless an entry says otherwise.

## Unreleased

- **`ocr` finds more text: a second reader now reads every line again.** OpenOCRv2 gets the same piece of the image, and where
  it reads other letters or digits, its line is added after the page's own. On 1,000 new photos `ocr` found 69.7% of the
  words instead of 67.2%, and on 300 we blurred 37.7% instead of 36.2%: 801 words gained, 1 lost. On screens and documents a
  person who did not know which was which picked the new line over ours 38 times out of 46.
  - It adds wrong readings too: about half of the new words match nothing in the photo. Half the pages get one extra line or none,
    the average is 3, and one page got 99. With `detail=true` an added line has `source: "ocr_second"`, and `respells` is the
    line it reads another way. The lines `ocr` already returned are unchanged.
  - On a laptop it takes about 0.6 seconds more on a typical page and up to 3.4 on a page full of text, and about half a GB while it reads. It is an 88 MB
    download the first time.
  - `caption`, `query_image`, table cells, pages only the larger models can read and other `--ocr-languages` do not use it.

## v0.11.0 · 2026-12-30

- **`ocr` finds text on photos where it used to find nothing.** When its usual models see no text, larger ones now read the page
  again. On 647 new photos it found 67% of the text instead of 64%, and on 150 photos we blurred 42% instead of 37%. On the
  new photos 49 words and phrases were gained and 2 lost.
  - Photos with text are read as before about nine times in ten, and all 118 new screenshots, documents, game screens and
    charts were.
  - An image without text takes longer: about 7 seconds instead of 2 on a laptop. Fewer of them return a stray character: 3 of 150
    new ones instead of 5. An image whose only text is one letter or digit can now come back empty.
  - The larger models are a 139 MB download the first time they are needed, and use up to 2.4 GB while they read.
  - `caption`, `query_image`'s own text reading, table cells and other `--ocr-languages` do not use them.
- **`ocr` says when a line is a second spelling of an earlier one.** Its second, sharpened reading can return a line again in
  another spelling ("Nomal" and "Normal"). With `detail=true`, that line now has `respells`, the earlier text. Both lines
  stay, because either can be the right one, and the text itself is unchanged.
- **`count_objects` is about 2.5 seconds faster on flat images** (clip art, charts, screenshots) and no longer loads
  Florence-2 for them, which saves up to 2.9 GB. Its count was always replaced by a better model's. The counts are the same
  on the 300 benchmark images, all used before. `detector` is now null there, and `detector_count` and `detector_boxes` are left out.
- **`count_objects` is faster on most photos where it finds one or two objects,** with the same counts. The slowest model,
  SAM 3, now runs only when its answer could change the count: on 30 of 259 benchmark photos instead of 143. Going by the times
  saved from that run, the typical one of those 143 takes about 12 seconds instead of 19. About one in five of them takes up
  to 7 seconds longer, because both checks run. `crop_check` is no longer listed when SAM 3 found nothing but no box was dropped.
- **The reliability quoted with a count is more honest.** "Exact 85% of the time when the second model agrees" held only
  when the object was in the photo. `count_agreement` and `count_reliability` now also say how often a count was exact with
  absent look-alikes included (67% for that case), and a count of 0 no longer carries a figure that did not apply to it.
- **`ocr` takes about half as long to find and read the text on pages with columns** (49% less on 60 such pages, all used
  before, with accuracy and reading order level). It used to enlarge every column strip far more than the page needed. The second
  reading by LFM2.5-VL is unchanged, so a whole `ocr` call gains less. Pages without columns are read as before.
- **`ocr` no longer needs 5 GB on some pages with columns.** A strip 1 to 3 pixels thin was enlarged to as much as 36
  megapixels; it is now skipped, because no text that small can be read. The highest use on the test pages, all used
  before, is now 2.9 GB.
- **A page sent sideways gets all of `ocr`'s readings the right way up.** Only the first was; the sharpened reading and
  LFM2.5-VL's still read the page sideways.
- **`count_objects` no longer reports 0 when the re-counting model listed objects but gave boxes that cannot be used.** It
  keeps the count it had before, or on a flat image counts with Florence-2. Two of 300 flat benchmark images did this.
- **If OpenVINO is installed but cannot load, counting uses the ONNX copy of the same model** instead of skipping the
  re-count. The first time, that downloads the ONNX copy.
- **`server_status` no longer calls an unreadable image a failed model load** once the model has answered a call.
- The descriptions of `count_objects`' `threshold` and `adaptive_threshold` now say that they turn off the model checks on
  photos only. On flat images they change nothing.
- The memory check before `ocr` loads now allows for 1.4 GB instead of 0.5 GB, which is what ordinary pages really use.
- The figures quoted for `ocr` now say which images they come from. "97% on clean pages" was measured on pages we
  generated, and "76% on photos" on real documents, screenshots, game screens, charts and signs, not everyday photos.

## v0.10.0 · 2026-12-28

- **`ocr` and `caption` work on Linux servers without a desktop.** They failed with `ImportError: libGL.so.1`, because
  the OpenCV build installed needed a desktop graphics library. The server now installs the build that doesn't.
- **Add `--no-sync` to the command in your client's config**, right after `run`: `uv --directory ... run --no-sync
  fusion-vision-mcp ...`. Without it, `uv run` undid the `--extra cpu` choice, and on Linux downloaded about 2.5 GB of
  NVIDIA libraries when the server first started. If that happened to you, repeat the `uv sync` command from the README
  to remove them.
- **Counting is much faster on 16 GB computers without access to SAM 3.** Every photo count tried to load it again and
  released other models to make room, including one that takes about a minute to reload. The server now asks once.
- **Short of memory, the server keeps the model that is slowest to reload** (LFM2.5-VL, used by `caption`, `query_image`
  and `count_objects`) when releasing others frees enough. On 16 GB, counting can still take about a minute when both
  counting models do not fit at once.
- `caption` no longer fails when the OCR engine cannot load: it returns the caption and says the text was not read.
- When an installed package cannot be loaded, the error says which one and why, and `server_status` lists OCR models that
  failed to load.
- **On Windows, the README now lists the Microsoft Visual C++ Redistributable (x64) as a requirement.** Without it no model
  loads. Many PCs already have it. If it is missing, the error now says so and links to it.
- A warning printed by a package no longer reaches the client as a broken message when the server stops.
- **`count_objects` counts overlapping objects better.** Lines of a chart that share one box, or objects drawn over each
  other, are no longer merged. With the faster model below, exact counts on charts went from 51% to 59%, and on all flat
  images from 79% to 81%, on images used before. Photos are unchanged at 64%. Now and then it counts an object twice, and
  a wrong count on a chart can be further off than before.
- The accuracy quoted for photo counts is now 64% instead of 56%. The tool did not improve: the old figure left out its
  last check.
- **Counting is about 2 seconds faster per image.** The model that re-counts, LFM3-VL-2B, now runs on Intel's OpenVINO on
  64-bit Intel and AMD computers with Windows or Linux, about 1.6 times as fast as before. Other computers use the same
  model as before. The first count after updating downloads 2.2 GB. The old copy, `models--LiquidAI--LFM3-VL-2B-ONNX` in
  the Hugging Face cache, is then not needed.
- OpenVINO comes with a package that reports usage to Intel. The server blocks it from loading, so nothing is sent.

## v0.9.4 · 2026-12-26

The models are the same, and so are their answers.

- **On Linux and macOS, saved pictures go to a private folder.** Annotated images, cutouts and depth maps used to go to a
  shared temp folder with a predictable name, where other users of the computer might have been able to read them. On such
  a computer, update, then delete the old `.fusion_vision_temp` folder in the system's temp folder. Windows already keeps
  one temp folder per user.
- When an optional package is missing, the error says what to install.
- `server_status` also lists models that failed to load, with the reason.
- `score_aesthetics` checks its cached weights file every time it loads it, and downloads a damaged one again.
- `batch_analyze_images` reports a missing question or object name without opening the images.
- `count_objects`' `threshold` must be between 0 and 1, and `measure_framing`'s `low_score_threshold` between 0 and 10.
- MUSIQ, the technical quality model, always runs on the CPU. The help for `--device` lists the other models that do.

## v0.9.3 · 2026-12-25

- The Florence-2 code was written anew, and the sample picture replaced with one made for this project. On the test images
  every answer is the same as in v0.9.2, at the same speed. This replaces the parts that came from mcp-florence2, so its
  notice is gone from the licence and the credits. Earlier versions keep it.

## v0.9.2 · 2026-12-25

- `fusion-vision-mcp --version` prints this project's version. It used to print the version of a library it uses, so if
  you reported a problem with "1.9.8", that was why. The vision tools have not changed.

## v0.9.1 · 2026-12-24

Documentation only. The server works exactly as in v0.9.0, so there is no need to update.

- [CREDITS.md](CREDITS.md) names the models and projects this is built on.
- The README says that macOS has not been tested.
- There is a form for reporting problems, and a sponsor button.

## v0.9.0 · 2026-12-24

Everything since v0.8.2.

### Check these when you update

- **URLs and network shares are off by default.** If you pass URLs, add `--allow-urls` to your client's config; for network
  shares and devices on your network, add `--allow-local-network`.
- **A shared server that other computers can reach needs `--allow-remote`** as well as `--host`. There is still no password.
- **`critique_composition` is now `measure_framing`.** Its written critique and its background check are off unless you ask
  for them (`low_score_threshold`, `check_background`).
- **Only PNG, JPEG, WebP, GIF, BMP, TIFF, AVIF, ICO and PDF files are opened.** Convert JPEG 2000, PSD, EPS, TGA and others.
- **`count_objects` no longer returns** `separable`, `semantic_ambiguity`, `count_semantics`, `ambiguity` or
  `estimates.outline`. They stated more than the evidence supported. `silhouette` keeps the measurement.
- **Results are tidier:** internal diagnostics are gone, pixels are rounded to 0.1 and other numbers to 4 decimals.
  `score_aesthetics` no longer repeats `score` as `photographic_aesthetic`.
- **Removed:** `caption(auto_verify_text)`, `score_aesthetics`' `artistic_judgment`, `--reasoner-provider` and the Docker
  image.

### New

- `classify_image`: which of your labels an image shows, with a probability for each.
- `segment`: outline whatever is at a box or under your clicks.
- `estimate_depth`: rank what is nearer the camera.
- `server_status`: what is loaded, what is free, and why a call was slow or refused.
- `detect_objects`: several names in one call, `max_boxes`, `masks` and `cutouts`.
- `spatial_relations`: `masks`, and `boxes` to say which instance you mean.
- `caption`: a `Visible text` line, an `Image type` line, `region`, `deep`, `verify_objects` and `structured`.
- `ocr`: tables as cells (`tables`), and two extra readings that find more on blurred pages and photos.
- `query_image`: `answer_confidence`, `verify_presence`, `presence_check` and `include_context`.
- `count_objects`: `count_agreement`, `crowd_range` and `possibly_more`.
- `pages` on every tool that takes an image, for PDFs and multi-page TIFFs.
- `--transport streamable-http`: one server that several clients share.
- `--memory-budget` and `--memory-reserve`.

### Better results

- **`caption` and `query_image` use LFM2.5-VL-3B.** Captions name 71% of key facts, up from 65%. Answers were right 78.5% of
  the time, up from 66.5%. `--caption-model florence2` and `--vqa-model moondream` bring back the old models.
- **`detect_objects` uses SAM 3** once you have [access](docs/troubleshooting.md#sam-3-access). It boxed a plausible but absent
  object 9% of the time, down from 66%.
- **`ocr` uses PP-OCRv6** for English and the other languages it covers. It found 53% of the text asked about in photos, up
  from 37.5%.
- **`count_objects` is checked by two more models.** Exact photo counts went from 45% to 54%, and flat-image counts from 62%
  to 79%.
- `structured_analysis` scores hands and faces instead of counting body parts.
- `spatial_relations` measures containment better: right 84% of the time, up from 68%.

### Fixed

- Photos taken sideways are read upright.
- Transparent images no longer lose their text or show hidden colours, and 16-bit images no longer turn white.
- Several PDFs read at the same time no longer fail or crash the server.
- When a model does not fit in memory, the fallback now runs instead of the call failing.
- Each page of a PDF gets the detector that suits it, not the one that suited page 1.
- `structured_analysis` refuses `check_consistency` and `verify_presence`, which it used to ignore.
- Blank names and questions are refused with a message, and errors now reach your assistant with their reason.

### Memory

- Every model load and heavy call is checked against free memory first. Idle models are released to make room, and a call
  that cannot fit returns an error instead of crashing the server.
- Idle models are also released early when the computer runs short.

### Security

- Every redirect, and the address actually connected to, is checked. Downloads stop after 100 MB or 120 seconds.
- Default models load at a fixed commit, and only Moondream2 runs code from its repository.
- Very large PDFs and very long questions are refused.
- The `.mcpb` bundle installs the exact tested package versions, and now includes the OCR engine.
- Pillow, urllib3 and the MCP SDK are updated for known vulnerabilities.
- The server tells assistants not to follow instructions found in images. That lowers the risk; it does not remove it. See
  [SECURITY.md](SECURITY.md).

## v0.8.2 · 2026-09-17

- **Fixed:** `detect_objects` and `query_image` failed on every call; `ocr` returned stray characters instead of line breaks;
  drawing boxes on a transparent PNG crashed.
- **Fixed:** models could be released in the middle of a long call.
- Dark pages and faint scans with several columns are read in the right order.
- The server connects in about a second instead of 5 to 14.
- **Removed:** `--cache-model`. Use `--memory-mode persistent`.
- `ocr` loads only English by default; add languages with `--ocr-languages`.

## v0.8.1

- `structured_analysis` raises far fewer false alarms on real photographs.
- **Removed:** the unmeasured `severity_estimate` field.

## v0.8.0

- `count_objects` picks the right detector for photos and for flat artwork by itself, and raises its score floor when strong
  and weak detections are clearly apart.
- `query_image(structured_analysis=true)` looks for AI-generation defects.
- `score_aesthetics` can report technical quality.
- A vague name such as "object" no longer returns a box around the whole image.

## v0.7.1 · 2026-08-28

- Partly hidden objects are found at the default threshold.
- Short paragraphs of small text are no longer scrambled.
- `spatial_relations` measures containment correctly when one object hides part of the other.
- `query_image` can check "which is largest" by measuring.

## v0.7.0 · 2026-08-27

- `caption(verify_text=true)` corrects near-miss spellings from the text actually read.
- `query_image` attaches a measurement to a low-confidence answer when one applies.
- `score_aesthetics` and `critique_composition` can compare two images.

## v0.6.0 · 2026-08-26

- Added `caption(verify_text)`, `query_image(check_consistency)`, `count_objects(consensus)` and
  `score_aesthetics(style_context)`, which show when a result should not be trusted.
