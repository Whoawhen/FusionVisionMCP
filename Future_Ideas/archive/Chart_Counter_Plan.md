# Chart counter plan: counting flat marks from geometry

Status: **closed 2026-12-07 at Stage 0 (the ceiling check failed); archived.** Tool: `count_objects`, flat path
only. Result in section 6.

## 1. The gap, and why a different kind of method

Flat images count on Florence-2, then C1 re-makes any count of 1+ from LFM3-VL-2B's boxes. On round 35 (Sonnet 5.5
blind on the same items, C-M, 2026-11-28):

| Slice | Shipped | Sonnet 5.5 | Gap |
| --- | --- | --- | --- |
| Flat, all | 78.0% | 95.7% | −17.7 |
| Flat, 6+ objects | 40.0% | 88.9% | −48.9 |
| Vector charts | 51.5% | 94.1% | −42.6 |

What has already failed on this gap, so it is not retried here:

- **More pixels for LFM3** (CNT-1, 2026-12-03): 512 → 1024 image tokens moved 6+ by +2.2 and charts by +0.0.
- **Point boxes / a nested-filter fix** (CNT-0): only 4 misses were the filters' fault, under the bar of 8.
- **LFM3's own flat count, CountGD, exemplar matching, tiling**: each turned `neg_spotted_ball` into many objects.

CNT-0 split the 31 chart and flat 6+ misses into LFM3 undercounts (12), overcounts (13), a full-frame box (4) and
the filters (4). A model that undercounts and overcounts about equally is not miscalibrated; it simply cannot
enumerate 15 bars. **Flat charts are drawn, not photographed**: a bar is a run of pixels in one exact colour, and
counting those runs is arithmetic. That is the bet.

From the cached rows (`plan_c1_flat_r35_lfm3_boxes.jsonl`, raw LFM3 count before the filters), the chart names are:

- **Filled marks**, which this plan targets: bar, box, blue box, orange box, small square, red/blue circle, legend dot,
  dot, pie slice, stacked bar, vertical/horizontal bar, flag. Raw LFM3 is far off on several of them: small square
  32 → 1, bar 21 → 14, box 19 → 16, blue box 19 → 24, bar 15 → 27.
- **Line marks**, out of scope for version 1: line series (9 → 1, 7 → 1), dashed line (9 → 1, 6 → 1), double-headed
  arrow (12 → 2), callout line, dotted line. Counting these needs stroke tracing, and skeleton-based measures already
  inverted once in this repo.
- Flat 6+ outside charts is mostly right already (synthetic shapes, clip art), except **logo rays** (12 → 1, 16 → 1),
  which are filled marks too.

## 2. The method

The method is pure numpy/scipy: no new model, no GPU, and no measurable memory. It goes in a new module, `chart_count.py`.
It runs on flat images only, after C1, and it stays torch-free.

1. **Palette.** Flat images have few colours, which is the router's own test. Take every colour that covers at
   least 0.05% of the pixels, then fold anti-aliased edge pixels into the nearest of those colours within a fixed
   distance (ΔE). The background is the largest colour touching the border.
2. **Components.** Label 8-connected regions per palette colour, and drop specks under a minimum area.
3. **Exemplar: which colour and shape is the asked-for mark.** These are tried in a fixed order:
   1. A colour word in the name ("red circle", "blue box"). A fixed table of about 12 colour names gives the
      nearest palette colour.
   2. Otherwise, the top box from LFM3. C1 already has it, so no extra call is needed. The exemplar is the
      dominant non-background colour inside that box, and the component that colour covers.
   3. Otherwise, no opinion: the shipped count stands.
4. **Match.** Count the components of the exemplar's colour that look like it:
   - The short side is within [0.6, 1.6]× the exemplar's. The short side is used because bars vary in length,
     not in width.
   - The fill ratio (area / box area) is within ±0.25 of the exemplar's.
5. **Name classes.** A small table of name words, fixed before the screen:
   - "slice", "segment" and "wedge" count distinct non-background colour regions inside the union of LFM3's boxes,
     because pie slices are each a different colour.
   - Line words ("line", "series", "arrow", "dashed", "dotted", "curve") get no opinion.
   - Every other name is treated as a same-colour mark.
6. **Decision.** The geometry count replaces the shipped count only when it is 3 or more. C1 is already fine on
   1–2, and 0 is never raised.
   - The result says `count_basis: "geometry"`. It keeps `detector_boxes` and LFM3's count beside it, and
     `bboxes` become the component boxes.

Two arms are screened, and both must be written into the screen script before it runs:

- **A, all flat images.**
- **B, only images that CLIP types as "chart or graph", "diagram" or "infographic".** These are the existing
  `CAPTION_IMAGE_TYPES` labels, so B costs about 0.25 s when the caption has not already typed the image.

Known risks, measured in Stage 0 rather than guessed:

- **Legend swatches** share the bars' colour and can add one per series.
- Same-colour marks that touch or overlap merge into one component (scatter clusters).
- Gridlines and axes in the exemplar's colour.

## 3. Stages

Stop between stages for the user's go-ahead. Rules are fixed in each script before it runs.

### Stage 0: ceiling check, offline, no model calls (Opus 5.5)

Use round 35's images, its truth and the cached LFM3 boxes, plus the flat sets r13, r26b and r28 where truth exists.

- Run the geometry count with an **oracle exemplar**: the true colour, picked by hand once from the image and
  written into a JSON before any count is run.
- Tag each miss with its cause: legend inflation, merged marks, gridline, or wrong palette fold.

**Advance only if the oracle exemplar fixes at least 8 of the 31 target misses** (CNT-0's bucket rule) and breaks
no item that shipped got right. If it doesn't, the plan stops here: geometry cannot do it even with a perfect pick.
That is a finding, and it is recorded in Open_Ideas.

### Stage 1: screen on seen sets, offline (Opus 5.5)

Run arms A and B with the real exemplar steps (the colour word, then the cached LFM3 top box), on round 35 and the
seen flat sets. The rules, fixed in `chart_geometry_screen.py` before the run:

- **Target slices:** vector charts exact gains at least +10 points, and flat 6+ exact gains at least +10 points.
- **All flat:** not lower than shipped by more than 1 item, net.
- **Absent items:** the zero rate holds at 88.0% or above. Geometry never raises 0, so this should hold by
  construction; it is checked anyway.
- **C0 controls (18 fixtures, both name sets):** unchanged from shipped. Shipped holds 3 of 8 fixture-name negatives,
  so the bar is "the same as shipped", not 8 of 8. **`neg_spotted_ball` is run first**: if the LFM3 top box is a spot,
  geometry counts spots, which equals shipped's waived 19. It must not be worse.
- **Added latency:** median of 1.0 s or less on the items where it fires.

Round 35 was used by CNT-1, so a pass here is a screen result, not evidence. If both arms pass, the arm with the
higher target gain goes forward; a tie goes to B, which changes fewer images.

### Stage 2: fresh round 42 (worker builds it, Opus 5.5 writes the brief)

Round 42 is about 120 flat Commons images, none in any earlier VisionBench sourcing list, with a pHash distance of
10 bits or more from all of them:

- at least 70 vector charts: bar, stacked bar, scatter, pie, legend-heavy and line charts, the line items kept as
  negatives for "no opinion";
- 30 logos and clip art with 6+ repeated parts;
- 20 absent names.

Before any tool runs:

- the owner blind-checks the labels (80% or more);
- if the user agrees, Sonnet 5.5 counts the same items blind, to give a fresh frontier figure.

**The gate, in `chart_geometry_gate.py`:**

- **Target slices:** charts plus flat 6+ have a paired 95% CI above 0, and a gain of +10 or more.
- **All flat:** the CI's lower bound is above −2 points.
- **Absent items:** the zero rate is no worse than shipped by more than 2 points.
- **C0 controls:** the same as shipped.

### Stage 3: port and ship (Opus 5.5)

These steps run only if Stage 2 passes and the user decides to ship.

- Add `chart_count.py` and call it from the flat branch of `finish_count`.
- Add a replay test with cached items (`tests/chart_geometry_replay.json`) and check parity against the gate on
  every row.
- Add a `COUNT_RELIABILITY_GEOMETRY` row taken from round 42.
- Update `count_objects`' description opening, `manifest.json`, the README tiers, CLAUDE.md, `docs/history.md` and
  the scoreboard.
- `count_image`, the `query_image` cross-check, does not get it unless it is measured there.

## 4. What this plan does not do

- **Line marks** (line series, dashed lines, arrows). If version 1 ships, a stroke-tracing follow-up can be planned
  on its own, with its own negatives.
- **Photos, and JPEG screenshots the router sends down the photo path.**
- **Reading values from a chart** (chart to table). That is a different tool idea (DePlot) in Open_Ideas.

## 5. Cost

- **Stages 0 and 1:** CPU minutes, on cached data, with no model loads. The one manual step is picking the oracle
  colours, about 50 items.
- **Stage 2:** a worker round plus the owner's blind check.
- **Shipped:** under 1 s per flat count with 3 or more marks, and 0 GB of memory.

## 6. Stage 0 result (2026-12-07): stop

VisionBench `chart_geometry_stage0.py` (rules committed `4af5d8d` before the run; results `df17026`), round 35, cached
LFM3 boxes, no model calls. Two departures from section 3, written into the script before the run:

- The oracle colour comes from LFM3's own cached boxes (the best of them), not a hand-picked colour, because round 35
  has no truth boxes and picking by eye means native vision.
- Round 35 only.

Under the script's definition there are 38 target misses, not CNT-0's 31, because it also counts misses where shipped
returned 0:
- 25 are filled marks;
- 10 are line marks;
- 3 are pie slices.

| Measure | Rule | Result |
| --- | --- | --- |
| Target misses made exact by the oracle | 8 or more | **4** (2 pie slices, a stacked bar, a blue box) |
| Shipped-exact queries broken | 0 | **44** (36 not charts) |
| Vector charts exact | reported | 51.5 → 51.5% |
| Flat 6+ exact | reported | 40.0 → 17.8% |

The realistic exemplar (a colour word, else LFM3's first box) was reported but not gated: it fixed 4 and broke 35.

**Why it fails: the plan's one assumption, "one kind of mark = one colour, in separate regions", does not hold often
enough.**
- **Instances of one class differ in colour.** Synthetic shapes pick a random colour per shape (the oracle got 3-4
  where the truth is 7-12).
- **Marks touch.** Logo rays join the sun's disc, and legs join the body: 16 rays read as 1-2 regions.
- **Commons chart renders are not flat at pixel level.** 14 of the 28 chart and flat-6+ images hit the 32-colour cap,
  because anti-aliasing and gradients fold into the marks' colours ("box": 56 regions without the shape rule, 9 with
  it, truth 19).
- **7 misses have shipped 0.** The plan never raises 0, so geometry can't reach them (triangles on charts).

Even the near misses (bar 21 → 19, red circle 18 → 16) are not exact. A retry would need a different way to define
"one mark", not another threshold: for example, separating touching regions (watershed, which `count_lobes` showed
is fragile) or per-instance colour clustering. Neither is in hand. The gap stays open in Open_Ideas.
