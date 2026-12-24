"""Detection and measurement tools: `detect_objects`, `dense_region_caption`,
`count_objects` and `spatial_relations`."""

import math
from typing import Annotated, Any, Final, Literal, cast

from mcp.server.mcpserver import Context, MCPServer
from pydantic import Field

from fusion_vision_mcp import geometry
from fusion_vision_mcp.ambiguity import check_semantic_ambiguity
from fusion_vision_mcp.analysis import (
    _add_silhouette,
    _attach_annotated_images,
    _region_label_consensus,
    _separability,
    add_box_trust,
    add_cutouts,
    add_image_geometry,
    add_masks,
    count_report,
    dense_regions,
    depth_report,
    locate_related,
    segment_prompted,
    vqa_count_estimate,
)
from fusion_vision_mcp.constants import (
    COUNT_BOX_THRESHOLD,
    COUNT_RANGE_FLOOR,
    DETECT_BOX_THRESHOLD,
    MASK_DECODE_RESOLUTION,
    SEGMENT_MIN_POINTS,
)
from fusion_vision_mcp.detection_policy import execute_detection
from fusion_vision_mcp.images import get_images, page_scope
from fusion_vision_mcp.masks import MASK_FORMAT, rle_encode
from fusion_vision_mcp.params import ImagePath, ObjectName, Pages
from fusion_vision_mcp.protocols import AppContext
from fusion_vision_mcp.routing import choose_count_backend

#: Ceiling on names in one `detect_objects(object_names=...)` call.
_MAX_DETECT_NAMES: Final[int] = 12


def _detect_names(object_name: str, object_names: list[str] | None) -> list[str]:
    """The names a `detect_objects` call asks for: exactly one of `object_name` / `object_names`, duplicates and
    blanks dropped from the list in order."""
    if object_names is None:
        if not object_name.strip():
            raise ValueError("Give object_name, or object_names for several names.")
        return [object_name]
    if object_name.strip():
        raise ValueError("Give object_name or object_names, not both.")
    names = list(dict.fromkeys(n for n in object_names if n.strip()))
    if not names:
        raise ValueError("object_names is empty.")
    if len(names) > _MAX_DETECT_NAMES:
        raise ValueError(f"At most {_MAX_DETECT_NAMES} names per call; got {len(names)}.")
    return names


def _check_caller_boxes(objects: list[str], boxes: list[list[float] | None], width: int, height: int) -> None:
    """Refuse a `spatial_relations(boxes=...)` list that cannot be meant: misaligned, malformed or off the image."""
    if len(boxes) != len(objects):
        raise ValueError(f"boxes must align with objects: got {len(boxes)} boxes for {len(objects)} names")
    for name, box in zip(objects, boxes, strict=True):
        if box is None:
            continue
        if len(box) != 4 or not all(map(math.isfinite, box)) or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"the box for {name!r} must be [x1, y1, x2, y2] with x2 > x1 and y2 > y1")
        if box[2] <= 0 or box[3] <= 0 or box[0] >= width or box[1] >= height:
            raise ValueError(f"the box for {name!r} lies outside the image ({width} x {height})")


#: `detect_objects`' index-aligned per-box fields, cut together by `max_boxes`.
_PER_BOX_FIELDS: Final = ("bboxes", "bboxes_norm", "points", "labels", "scores", "trust", "masks")


def _cap_boxes(result: dict[str, Any], max_boxes: int) -> None:
    """Keep the first `max_boxes` boxes (they come best first) in every per-box field, in place, and say how many there
    were (`total_candidates`, candidates and not an object count) and whether any were cut (`boxes_truncated`).
    Output_And_Ingestion_Plan step 15."""
    total = len(result.get("bboxes") or [])
    for key in _PER_BOX_FIELDS:
        values = result.get(key)
        if isinstance(values, list) and len(values) == total:
            result[key] = values[:max_boxes]
    result["total_candidates"] = total
    result["boxes_truncated"] = total > max_boxes


def _detect_one(
    app: AppContext,
    images: list[Any],
    object_name: str,
    return_annotated: bool,
    max_boxes: int | None = None,
    masks: bool = False,
    cutouts: bool = False,
) -> list[dict[str, Any]]:
    """One `detect_objects` name over `images`: the shipped policy, `trust`, image geometry, masks, `max_boxes`,
    cutouts (after the cap, so only kept boxes are cut out), annotation."""
    results = execute_detection(
        app,
        images,
        object_name,
        backend_preference="auto",
        threshold=DETECT_BOX_THRESHOLD,
        adaptive_threshold=False,
        locate=True,
    )
    for image, result in zip(images, results, strict=True):
        add_box_trust(result)
        add_image_geometry(image, result)
        segments = add_masks(app, image, result) if masks else None
        if max_boxes is not None:
            _cap_boxes(result, max_boxes)
        if cutouts:
            add_cutouts(app, image, result, segments)
    if return_annotated:
        _attach_annotated_images(images, results, top_first=True)
    return results


def _with_diagonal_shares(relation: dict[str, Any], diagonal: float) -> dict[str, Any]:
    """`relation` plus `gap` and `embed_depth` as shares of the image diagonal (`*_diagonal_share`, the scale
    `geometry.rule_of_thirds` uses), so 18 px reads the same on an icon and a photo. A non-finite value stays
    non-finite (it leaves as `null`)."""
    out = dict(relation)
    for key in ("gap", "embed_depth"):
        value = relation.get(key)
        if isinstance(value, (int, float)) and diagonal > 0:
            out[f"{key}_diagonal_share"] = round(float(value) / diagonal, 4) if math.isfinite(value) else float("nan")
    return out


def register(mcp: MCPServer) -> None:
    @mcp.tool()
    def detect_objects(
        ctx: Context[AppContext],
        src: ImagePath,
        object_name: ObjectName = "",
        return_annotated: Annotated[
            bool,
            Field(
                description=("If true, returns a local temp file path to an annotated image with drawn bounding boxes.")
            ),
        ] = False,
        object_names: Annotated[
            list[str] | None,
            Field(
                description=(
                    "Instead of `object_name`: several names to locate in one call (at most 12). Returns a dict "
                    "keyed by name, each value exactly what a call with that `object_name` returns. Each name is "
                    "located on its own, so this is not a count or a tally across names. It saves round trips; "
                    "on one image SAM 3 encodes the image once and reuses it for the later names."
                )
            ),
        ] = None,
        max_boxes: Annotated[
            int | None,
            Field(
                ge=1,
                description=(
                    "Keep only the first N boxes (they come best first) in every per-box field, and add "
                    "`total_candidates` (how many boxes there were: candidates, not an object count) and "
                    "`boxes_truncated`. For crowded scenes, where SAM 3 can return over 100 candidates. Only the "
                    "first box is the one to trust either way. Default: every box."
                ),
            ),
        ] = None,
        masks: Annotated[
            bool,
            Field(
                description=(
                    "If true, each result also carries `masks`: a SAM2 segmentation mask for each box, "
                    "index-aligned with `bboxes`, as COCO RLE ({size: [height, width], counts}; decode with "
                    "pycocotools.mask.decode), and `mask_format`. On 281 COCO photos the first box's mask overlapped "
                    "COCO's outline at 0.81 IoU (the box itself 0.61). About 0.9 s more per image."
                )
            ),
        ] = False,
        cutouts: Annotated[
            bool,
            Field(
                description=(
                    "If true, each result also carries `cutouts`, index-aligned with `bboxes`: for each of the first "
                    "10 boxes a transparent PNG of the object written to a local temp file (kept at least 24 hours), "
                    "{path, box: where the crop sits in the image, [x1, y1, x2, y2], alpha}. The alpha is the box's "
                    'SAM2 mask with its edge refined by ViTMatte (`alpha: "vitmatte"`): on 518 photos with true '
                    "alpha mattes its edge error was 12% lower than the raw mask's (26% lower inside the edge band), "
                    "softer and truer on hair, fur and glass. When ViTMatte cannot run, or the mask is too thin or "
                    'fills its crop, the raw mask is used (`alpha: "raw_mask"`, `fallback_reason`). A cutout is '
                    "only as good as the box and mask: about half the error left was the mask's own shape. "
                    "Combine with `max_boxes=1` for the top box only. About 0.5 s more per cutout."
                )
            ),
        ] = False,
        pages: Pages = None,
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """Locate a named object in an image, as scored bounding boxes and center points.

        Boxes come best first. The first box lands on a real instance 71-73% of the time, and the rest are
        candidates. A box is not proof the object is there: it boxed 21% of checked-absent objects that fit the
        scene, and found 84% of present ones.

        Returns `bboxes` ([x1, y1, x2, y2] each), `points` (the center of each box),
        `labels`, `scores` and `trust` ("top" for the first box, "candidate" for the rest; with SAM 3 also
        `top_box_reliability` quoting 70.9-72.9%), all index-aligned -- so use this whether you want
        regions or coordinates; the centers come free with the boxes. `image_size` is
        [width, height] in pixels and `bboxes_norm` repeats each box on a 0-1000 grid per
        axis, so a box can be placed in the frame without the image. `detector`
        says which model ran and `_routing` why.

        On photographs it uses SAM 3 and keeps boxes scoring 0.125 or more. SAM 3
        can say "not here", including for a plausible neighbour: asked for an
        object that a labeller named as plausible but absent (a fork in a kitchen,
        a smartphone on a screenshot), it boxed something on 9% of 166 held-out
        generalist images, where Grounding DINO boxed something on 66%; for an
        absent COCO category, on none of 80 scenes. On 229 checked-absent objects
        that fit their scene (a fresh set), it boxed something on 21.0%. It
        found 89% of labelled objects in COCO scenes and 66% across generalist
        images, screenshots and documents included. Boxes come highest score first,
        and the first box is the one to trust: it landed on a labelled instance 71-73%
        of the time on held-out photos. The rest are candidates, not finds, whatever
        their score: in crowded scenes it returns dozens (a pile of apples came back as
        163 boxes for 8 labelled), many of them parts, duplicates or a second guess at
        one object, so pooled over all boxes only about a quarter land on a labelled
        instance (`max_boxes=N` keeps the first N and reports `total_candidates`). Use `count_objects` for "how many". If SAM 3 cannot
        be loaded (it is gated on Hugging Face), this falls back to Grounding DINO
        at 0.35, and `detector` says which ran.

        Flat images (clip art, logos, vector charts, plain UI screenshots: few
        distinct colours) use SAM 3 too. On 88 fresh flat images it boxed an
        absent object on 11% where Florence-2's grounding head boxed something
        on 100%, and it found 54% of labelled objects
        against 41%. It can return many boxes on a busy screenshot (over 20 for
        about 1 query in 13), so read `scores`. If SAM 3 cannot load, flat images
        fall back to Florence-2, which has no `scores` and echoes the query as its
        label (asked for "elephant" on a drawing of a dog, it boxes the dog).
        On every path, a box does not confirm the object is present, and no
        tool here settles presence: asking `query_image` "is there a X?" said yes
        to 41.9% of those 229 absent objects, and `count_objects` counted 29.7%.
        When presence matters, look yourself.

        If `return_annotated` is true, each result also carries `annotated_image_path`: a local
        JPEG with the boxes drawn (the first in cyan, candidates in amber, each labelled
        `#i label (score)`), or null when nothing was boxed. Files are kept at least 24 hours.

        If `cutouts` is true, each result also carries `cutouts` (index-aligned with `bboxes`, the
        first 10 boxes; later entries and empty masks are null): a transparent PNG of the object in
        a local temp file, kept at least 24 hours, its edge refined by ViTMatte or, as the fallback,
        the raw SAM2 mask (`alpha` and `fallback_reason` say which).

        To look for several things in one image, pass `object_names` instead of
        `object_name`: the result is keyed by name, each value identical to a
        single-name call, in one round trip.

        Treat results as candidates to inspect, not a tally: one physical object
        can come back as a whole-object box plus part boxes, and two touching
        instances as one box. Use `count_objects` when you need "how many" -- it
        adds the silhouette, consensus and separability checks a count needs.
        Neither can separate heavily overlapping instances.

        Boxes cannot answer whether two objects actually touch or whether one is
        inside another -- they overlap the moment one object is merely in front
        of another. Use `spatial_relations` for that.

        A maximally vague `object_name` ("object", "thing", "item", ...) on a
        scene with nothing distinctive to point to gets a near-full-frame box
        filtered out rather than returned as a match -- detectors fall back to the
        whole image for such a name. This only applies to the exact generic
        vocabulary itself: a specific noun that genuinely fills the frame (a
        close-up of wood, asked for "wood") is returned unfiltered.
        """
        app = ctx.request_context.lifespan_context
        names = _detect_names(object_name, object_names)
        with get_images(src, pages) as images:
            if object_names is None:
                return _detect_one(app, images, names[0], return_annotated, max_boxes, masks, cutouts)
            # One name at a time over the same image list a single-name call gets, so each value is that call's
            # result; SAM 3's encode cache (the last image's pixels) makes names after the first cheap on one image.
            return {name: _detect_one(app, images, name, return_annotated, max_boxes, masks, cutouts) for name in names}

    @mcp.tool()
    def dense_region_caption(ctx: Context[AppContext], src: ImagePath, pages: Pages = None) -> list[dict[str, Any]]:
        """Caption every salient region of an image at once, with bounding boxes.

        Finds about 74% of labelled regions on its own, with loose boxes. Its labels are a hint, not
        identifications: use `detect_objects` for a named object.

        Use this to inventory an image without knowing in advance what is in it --
        it returns `bboxes`, `labels`, `points` (box centres) and `image_size` for each region it finds, discovering the
        objects itself. That is the difference from `detect_objects`, which needs
        you to name the object you are looking for, and from `caption`, which
        describes the whole scene in prose with no coordinates.

        Good at finding what is there, loose about where: against reference region
        annotations it found about three quarters of the regions, but its boxes
        overlapped them by only about 25% IoU on average. Use it to learn what an
        image contains, then `spatial_relations`, which segments each named
        object, when its exact extent matters.
        """
        with get_images(src, pages) as images:
            return dense_regions(ctx.request_context.lifespan_context, images)

    @mcp.tool()
    def count_objects(
        ctx: Context[AppContext],
        src: ImagePath,
        object_name: ObjectName,
        verify_silhouette: Annotated[
            bool,
            Field(
                description=(
                    "When the detector finds only one region, segment it and measure how many "
                    "repeated lobes its outline has. Costs one SAM2 load on the first such call."
                )
            ),
        ] = True,
        consensus: Annotated[
            bool,
            Field(
                description=(
                    "When true, also tally how many `dense_region_caption` labels match the object "
                    "name (Florence-2's dense region head) and report it under `consensus`. Off by "
                    "default: on 644 generalist photo counts the tally equalled the "
                    "truth 13% of the time, and the count was right *less* often when the two agreed "
                    "(43%) than when they disagreed (66%), so agreement is not evidence. Adds a "
                    "Florence-2 dense-region pass (a few seconds)."
                )
            ),
        ] = False,
        vqa_estimate: Annotated[
            bool,
            Field(
                description=(
                    "When true, also ask LFM2.5-VL 'how many <name> are in this image?' and attach its "
                    "answer as estimates.vqa on every result -- a judgment estimate, clearly marked, not a "
                    "tally (Moondream2 answers if LFM cannot load). Off by default."
                )
            ),
        ] = False,
        threshold: Annotated[
            float,
            Field(
                description=(
                    "Box confidence floor passed to Grounding DINO (default 0.425: chosen on real "
                    "photos, where it counted exactly on 61.8% of held-out cases against 43.8% at "
                    "the old 0.15, with every single-object control in the fixture suite still "
                    "counting as 1). "
                    "Raise it for a visually cluttered scene with distractor shapes near the target: "
                    "on one measured case (a target star among 18 muted-color distractors) the "
                    "default threshold counted every distractor, while 0.5 separated the true "
                    "target (score 0.90) from all of them (scores 0.19-0.32) for an exact count. "
                    "This is a manual lever, not automatic -- raising it blindly on a normal scene "
                    "can just as easily drop real instances, so use it once you suspect clutter, "
                    "not by default."
                )
            ),
        ] = COUNT_BOX_THRESHOLD,
        adaptive_threshold: Annotated[
            bool,
            Field(
                description=(
                    "When true, evaluates the raw detection distribution using kernel density "
                    "estimation to automatically raise the threshold just above noise clusters "
                    "if clear modes exist. Suppresses hundreds of false-positive sub-boxes in "
                    "texture-heavy scenes while preserving real detections. Overrides manual "
                    "threshold if the adaptive threshold is higher."
                )
            ),
        ] = True,
        clip_art: Annotated[
            bool,
            Field(
                description=(
                    "When true, count with Florence-2's grounding head instead of Grounding DINO. "
                    "Grounding DINO's training distribution is real photographs; on flat vector "
                    "art and iconography it can over-detect (measured on a mixed clip-art scene: "
                    "6 instead of 2 trees, and a spurious 4th house past the true 3). Florence-2 got "
                    "both exactly right on the same scene. Try it when the image is clip art / flat "
                    "vector style and the default count looks wrong; `scores` are unavailable on "
                    "this path (Florence-2's grounding head carries no per-box confidence); a box "
                    "around the whole group is dropped as on the default path."
                )
            ),
        ] = False,
        lfm_check: Annotated[
            bool,
            Field(
                description=(
                    "On photos at the default threshold, let LFM2.5-VL-3B (the `query_image` model) confirm a weak "
                    "single box or rescue a zero: a count of 1 whose box scores under 0.6 becomes 0 if it answers "
                    "'no' to 'Is there a <name>?', and a count of 0 with a candidate box just under the threshold "
                    "becomes 1 if it counts 1 or more and answers 'yes'. On 227 fresh photo counts this took exact "
                    "counts of 1-5 from 63.9% to 68.1% and absent objects counted from 74.5% to 69.1%. Asked on most "
                    "photo counts, about 4 s per question (one or two), and loads the ~8 GB model if `caption` or "
                    "`query_image` has not. On flat images (Florence-2's count) any count of 1 or more becomes 0 "
                    "when it answers 'no': on 261 fresh flat queries absent objects answered 0 went from 1.9% to "
                    "89.3% with exact counts of present objects unchanged (34.8%). Then, on either path, a count of "
                    "1 or more is re-made from LFM3-VL-2B's boxes (about 5 s, ~5 GB at peak; `box_check` carries its "
                    "reply), and LFM2.5's own count is asked every time for `count_agreement` (about 5 s). Set false "
                    "to skip all of it. If LFM2.5 cannot load, the detector's count stands and `count_check.skipped` "
                    "says why; if LFM3 cannot load, the count before it stands and `box_check.skipped` says why."
                )
            ),
        ] = True,
        return_annotated: Annotated[
            bool, Field(description="If true, saves an annotated image with counting boxes and returns the file path.")
        ] = False,
        pages: Pages = None,
    ) -> list[dict[str, Any]]:
        """Count how many instances of a named object an image contains.

        A count of 1 or more is re-made from LFM3-VL-2B's own boxes (`count_basis: "lfm3_boxes"`): on 231 fresh photo
        counts exact went from 44.6% to 54.1% (+9.5, CI +5.2 to +13.9) and on 300 fresh flat-image counts from 62.0% to
        78.7% (+16.7, CI +11.7 to +21.7), re-measured on onnxruntime 1.32; absent objects on flat images stayed at
        88.0%. A 0 is never sent to it. By the count it *reports*, on objects that were present (`count_reliability`):
        photos 1 was exact 78.9% of the time, 2 60.0%, 3 66.7%, 4 or more 59.4% (round 33); flat images 82.7%, 96.4%,
        81.2%, 60.9% (round 35). Sharper than that, `count_agreement` says whether LFM2.5-VL's own count matched the
        reported one: when they agreed the count was exact 85.6% (photos, n 97) and 87.8% (flat, n 131) of the time,
        when they differed 29.8% (n 47) and 44.9% (n 69), so re-check a disagreeing count another way (one more LFM
        call, about 5 s; it never changes the count). Known failure: a patterned object can be counted part by part (a
        spotted ball asked for as "ball" came back 19). For crowds report `crowd_range` (with the gate that decides when
        SAM 3 runs, it held the truth on about 80% of crowds: 80.4% on Gate K's 92, 80.6% on 72 fresh ones). On a photo
        count of 1 or 2 that `count_agreement` disputes, each box is also cropped and checked (`crop_check`): LFM3-VL is
        asked whether the crop is the named object, and a box it says is something else is dropped when CLIP agrees. On
        92 fresh photos of a look-alike absent object (a llama asked for as "alpaca", tumblers as "wine glass"), counts
        of 0 went from 43.5% to 63.0%; on 114 present objects no count went to 0 and one count of 2 became 1. It ran on
        9% of present-object and 24% of absent-object photo counts there, adding about 4 s (median) when it does. It
        also runs on an *agreeing* photo count of 1 or 2 when Grounding DINO's best counted box scores under 0.55 or SAM
        3 boxes nothing (`trigger` says which): on 192 fresh look-alike photos counts of 0 went from 55.7% to 72.9%
        (+17.2, CI +12.0 to +22.4), and on 118 present objects exact counts went from 93.2% to 92.4% (one count of 1
        sent to 0). Checking that trigger asks SAM 3 on most agreeing counts of 1 or 2: about 12-15 s more (median) on
        those counts. `crop_check` records each reply; `count_agreement` and `count_basis` describe the count before it.
        Every result carries `presence_note`. A count of 0 is the best local sign that something is absent, but not
        proof: before LFM3's boxes and the crop check (which can only lower it) it counted 30% of absent objects that
        fit the scene, 69% of absent objects that resemble something visible, and 95% of present ones.

        Use this, not `detect_objects`, whenever the question is "how many".
        `detect_objects` returns candidate boxes for locating things; this tool uses
        a score floor tuned for exact counts on real photos (0.425) and adds the
        silhouette, consensus and separability checks that tell a real tally from a
        collapsed group.

        Returns `count`, plus `bboxes`/`points`/`labels`/`scores` for the instances
        found, index-aligned and in the same pixel-space convention `detect_objects`
        uses, with `image_size` and `bboxes_norm` (each box on a 0-1000 grid) as
        there. `scores` are per-detection confidences, so a count resting on marginal
        detections is visible rather than implied. When LFM3's boxes made the count,
        `bboxes` are LFM3's (filtered the same way), `scores` is null, `count_model`
        names the model, `detector_boxes` keeps the boxes it replaced and
        `detector_count` stays the detector's number. `group_boxes_dropped` counts
        detections that enclosed the whole arrangement rather than one instance, and
        `nested_boxes_dropped` those that were a part or a near-duplicate of another
        counted box (a box 90%+ inside a larger one, or IoU 0.55+ with a higher one),
        which on a single object otherwise counts it twice.

        On photos (Grounding DINO) the result also carries `possibly_more:
        {upper, extra_candidates, reliability}`: boxes scoring just under the
        threshold that are neither duplicates of nor inside a counted box, so the
        detector's count may be too low by up to `extra_candidates`. It is a hint and
        only points upward. Both it and `crowd_range` are relative to the detector's
        count (`detector_count`), not to a `count` LFM3's boxes made: they were
        calibrated on the detector, so compare them with `detector_count` only.
        Measured on 953 photo counts: when `upper` > the detector's count the true
        count was higher about half the time (38-58%); when they were equal it was
        too low only 7-14% of the time, though it can still be too high. `count` is
        never changed by it.

        On crowds, photos also get `crowd_range: {low, high, sam3_count,
        reliability}`: Grounding DINO's count tends to run low on crowds and SAM 3's
        (the `detect_objects` model, at a stricter floor) high, so the range between
        them brackets the truth. SAM 3 runs only when `possibly_more.upper` is 3 or
        more, and the range appears when either count is 4 or more. On 92
        fresh photos of 4-30 objects the true count lay inside it 85.9% of the time
        when SAM 3 always ran (80.4% replayed with that gate, the rest falling back to
        `possibly_more`), against 65.2% for `possibly_more`'s range, and its typical width was 0.6 of
        the count. Prefer it to `count` for a crowd. Its appearing does not mean the
        scene is a crowd: on a generalist set where 90% of counts were one object, it
        showed on 16% of counts, nearly all of them 1-3 objects that one model
        overcounted (often screenshots and charts), and held the truth only about
        55-60% of the time. Use it when you expect many objects; when you expect one
        or a few, read its appearance as a sign `count` may be too high. Running SAM 3
        adds about 7 s to a photo count; about two-thirds of generalist counts skip it.
        Absent if SAM 3 is unavailable or skipped.

        On photos at the default threshold (`lfm_check`, on by default), before
        LFM3's boxes, LFM2.5-VL may change the count by one step, and only these two: a single box
        scoring under 0.6 is dropped when LFM2.5-VL says the object is not there
        (`count_basis: "presence_veto"`, the box kept under `vetoed_boxes`), and a
        zero becomes 1 when a candidate box sits just under the threshold and LFM
        both counts 1 or more and says it is there (`"presence_rescue"`; that box's
        score is under the threshold). `detector_count` is always the detector's own
        number, which `possibly_more` and `crowd_range` describe; `count_check`
        carries the model's replies. Absent objects are still counted as present
        too often, so a count of 1 is not proof the object is there: on 229
        checked-absent objects that fit their scene it returned 1 or more 29.7% of
        the time (it found 94.8% of 230 present ones), and on absent objects chosen
        to resemble something visible, 69.1%. That is still the lowest false
        "present" of the three tools measured on the same objects (`detect_objects`
        21.0% but finding only 84.3%; `query_image` asked "is there a X?" 41.9%), so
        for presence read `count` 0 vs 1+, and look yourself when it matters.

        On flat images (Florence-2's count; `lfm_check` too) the check is one-sided:
        any count of 1 or more becomes 0 when LFM2.5-VL says the object is not there
        (`count_basis: "presence_veto"`, every box kept under `vetoed_boxes`), and a
        zero is never raised. Florence-2 alone boxed an absent object on 98% of fresh
        flat queries; with the check 10.7% still came back non-zero. On 158 present
        objects it zeroed 3, all of them already miscounted.

        Accuracy depends heavily on the scene. Flat images (synthetic shapes, clip art,
        vector charts, lossless UI captures) are counted by Florence-2: on shapes whose
        counts are exact by construction it is right on 5 of 10 cases and holds all 8
        single-object controls -- separated shapes count right, but touching or
        overlapping ones (a ring of 8 touching discs, a grid of 30) merge into one box.
        On 187 flat-image counts it was exact 68.4% of the time (50.8% before nested boxes
        were dropped), but on 158 fresh present objects in screenshots, game UI, charts
        and documents only 34.8% (77% for single objects, 26% for 2-5, none of 6+), and
        nested shapes (concentric circles) can be undercounted. On real
        photographs it is reliable for a few instances and weak for many: it was exact on
        61.8% of 427 held-out photo counts (383 of them 3 or fewer), and on 65.4% of 644
        generalist photo counts (mostly single objects), and crowded scenes remain far less
        reliable. Treat a count above a handful on a real photo as a rough estimate,
        and read `crowd_range` with it.

        Three measured limits, worth checking before trusting a count:

        Crowded real scenes (see above) are the biggest one.

        Heavy overlap undercounts. With Grounding DINO (the photo path), eight identical
        shapes in a ring count as 8 when separated or touching, but 6 once they overlap
        by roughly two-thirds of their width; on a flat image even touching shapes can
        merge into one. A count below what you expect means "could not separate them", not a
        real tally -- and it will undercount rather than overcount.

        Some evidence is simply not in the picture. On a photo of a paper flower whose
        petals overlap, this returns 1 at every resolution from 128px to 768px, as does
        every other approach tried -- other detectors, outline geometry, tiled crops,
        and interior-colour analysis alike. That flower's outline is 98% convex and its
        interior contrast is near zero, so nothing measurable distinguishes the petals.
        Ask `query_image` for a count in that situation and treat it as an estimate.

        When only one region is found, a `silhouette` block is added measuring how
        many repeated lobes that region's outline contains. `count` and
        `silhouette.lobes` come from different methods and **neither overrides the
        other**: `count: 1` beside `silhouette.lobes: 8` means the detector could not
        separate the instances while the outline shows eight cores. `agreement: true`
        means a second, independent estimator matched it; `shattered` or `clipped`
        mean the number should not be used at all.

        Two fields surface structural ambiguity instead of hiding it:

        - `consensus` (only with `consensus=true`): `{detector_count,
          region_label_count, agree}` -- a tally of Florence-2 dense-region labels
          containing the object name. On generalist photos it was not evidence either
          way (the count was right less often when they agreed), so it is off by default.
        - `separable` (always): `"yes"` if the count is a real tally (the detector separated
          instances, or a single region the silhouette confirms is one lobe), `"no"`
          if the detector collapsed while the outline shows several lobes (the
          overlapping-petal case: nothing local can count it honestly), `"unknown"`
          when there's no silhouette check to confirm either way. Read `count` with
          this in mind: a `count: 1` with `separable: "no"` is a collapse, not a tally.

        When `separable` is `"no"` but the outline still carries the lobe pattern
        (`silhouette.by_radial > 1`), an `estimates` block is added reporting that
        outline count as an actionable number -- it's a *measurement* (angular
        notches in the silhouette), not a judgment, so it stays within "measure,
        don't judge". `count` is never overwritten; `estimates.outline` is the
        number the outline supports, with a `basis` string saying so. Set
        `vqa_estimate=true` to also ask LFM2.5-VL "how many <name> are in this
        image?" and attach its answer as `estimates.vqa` on every result, marked as a judgment estimate
        rather than a tally.

        When the crop check lowered a count, `crop_check` says how many boxes it dropped,
        `count_agreement` notes that it compares the count before, and `count_reliability` is
        absent (no exact rate was measured for such a count).

        Every result also reports `semantic_ambiguity` (bool) and
        `count_semantics` ("measured_tally", "minimum_visible_instances", or
        "unverified_tally"). When `semantic_ambiguity` is true, an `ambiguity`
        payload is attached detailing why the count represents a collapsed or
        ambiguous structure rather than a confirmed discrete tally.

        A maximally vague `object_name` ("object", "thing", "item", ...) is guarded
        the same way `detect_objects` is: Grounding DINO has the same fallback-to-
        the-whole-frame failure mode on a name with nothing distinctive to point to,
        so a near-full-frame box is dropped rather than counted as a real instance.
        `clip_art=true` gets the equivalent guard through Florence-2's own
        `exclude_full_frame`. Only the exact generic vocabulary triggers this; a
        specific noun that genuinely fills the frame is counted unfiltered.
        """
        app = ctx.request_context.lifespan_context
        with get_images(src, pages) as images:
            backend_pref: Literal["florence2", "auto"] = "florence2" if clip_art else "auto"
            results = execute_detection(
                app,
                images,
                object_name,
                backend_preference=backend_pref,
                threshold=threshold,
                adaptive_threshold=adaptive_threshold,
                candidates_floor=COUNT_RANGE_FLOOR,
                drop_group_box=True,
            )

            for image, result in zip(images, results, strict=True):
                # C1 was measured on the router's own choice; `clip_art` forcing Florence-2 onto a photo was not.
                measured_path = not clip_art or choose_count_backend(image).backend == "florence2"
                count_report(
                    app,
                    image,
                    object_name,
                    result,
                    threshold=threshold,
                    adaptive_threshold=adaptive_threshold,
                    lfm_check=lfm_check,
                    measured_path=measured_path,
                )
                if verify_silhouette:
                    _add_silhouette(app, image, result)
                if consensus:
                    region_label_count = _region_label_consensus(app.florence2, image, object_name)
                    result["consensus"] = {
                        "detector_count": result.get("count"),
                        "region_label_count": region_label_count,
                        "agree": result.get("count") == region_label_count,
                    }
                result["separable"] = _separability(result)

                # When the detector collapsed overlapping instances but the outline
                # still carries the lobe pattern (by_radial > 1), surface that pattern
                # as an actionable estimate instead of only flagging the collapse. The
                # outline count is a *measurement* (angular notches), not a judgment, so
                # it stays within "measure, don't judge". `count` is never overwritten.
                estimates: dict[str, Any] = {}
                if result.get("separable") == "no":
                    silhouette = result.get("silhouette") or {}
                    by_radial = silhouette.get("by_radial", 0)
                    if isinstance(by_radial, (int, float)) and by_radial > 1:
                        estimates = {
                            "outline": int(by_radial),
                            "basis": (
                                "outline rosette (angular notches); the detector collapsed "
                                "overlapping instances, but the outline still carries the lobe "
                                "pattern"
                            ),
                        }
                # An explicit vqa_estimate=true is always answered (Output_And_Ingestion_Plan step 7, 2026-12-07):
                # before, it was attached only beside a rosette outline, so most requests silently returned nothing.
                if vqa_estimate:
                    estimates["vqa"] = vqa_count_estimate(app, image, object_name)
                if estimates:
                    result["estimates"] = estimates

                # Semantic ambiguity reporting (Spec 15)
                ambiguity_res, count_semantics = check_semantic_ambiguity(result)
                result["semantic_ambiguity"] = ambiguity_res.ambiguous
                result["count_semantics"] = count_semantics
                if ambiguity_res.ambiguous:
                    result["ambiguity"] = ambiguity_res.as_dict()
                add_image_geometry(image, result)

            if return_annotated:
                _attach_annotated_images(images, results, fallback_label=object_name)

            return results

    @mcp.tool()
    def segment(
        ctx: Context[AppContext],
        src: ImagePath,
        box: Annotated[
            list[float] | None,
            Field(
                description=(
                    "[x1, y1, x2, y2] in pixels around the object to outline (clipped to the image). Mean mask IoU "
                    "0.80 against COCO's outlines when the box fits the object."
                ),
            ),
        ] = None,
        points: Annotated[
            list[list[float]] | None,
            Field(
                description=(
                    "Clicks on the object, [[x, y], ...] in pixels, all on the object. Without a box, give at least 3, "
                    "spread over it: one click scored only 0.60 IoU (it often picks a part), three 0.72. With a box, "
                    "any number adds to it. Background clicks are not offered (not measured)."
                ),
            ),
        ] = None,
        cutout: Annotated[
            bool,
            Field(
                description=(
                    "If true, also write the object as a transparent PNG (`cutout`: {path, box, alpha}), its edge "
                    "refined by ViTMatte as in `detect_objects(cutouts=true)`, the raw mask as the fallback."
                ),
            ),
        ] = False,
        pages: Pages = None,
    ) -> list[dict[str, Any]]:
        """Outline the object at a box or under your clicks, with no name: one SAM2 mask per image.

        Use it when you know where the object is but `detect_objects` cannot name it, or to outline
        a region you chose. It masks whatever is there; it does not say what it is or that it is
        one object. On 281 COCO photos with prompts placed on the true object, the mask overlapped
        COCO's outline at mean IoU 0.80 from a box (the box itself 0.62), 0.72 from three clicks,
        and 0.60 from one click, which is why at least three clicks are needed without a box; small
        objects were weaker (box 0.71). `predicted_iou` is SAM2's own estimate for this mask, which
        tracked the true overlap (rank correlation 0.77 from a box, 0.69 from three clicks) but is
        not a measured probability; `reliability` quotes the measured mean for the prompt kind.

        Returns per image (a PDF gives one per page): `mask` (COCO RLE, `mask_format`), `prompt`,
        `predicted_iou`, `reliability`, `mask_box` ([x1, y1, x2, y2], end-exclusive, null when
        empty), `area_share` and `image_size`; with `cutout=true`, `cutout`. The same prompt is
        used on every page. About 0.6 s per image.
        """
        if box is None and not points:
            raise ValueError("give a box, points (at least 3 without a box), or both")
        if box is not None and (len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]):
            raise ValueError("box must be [x1, y1, x2, y2] with x2 > x1 and y2 > y1")
        if points is not None and any(len(p) != 2 for p in points):
            raise ValueError("each point must be [x, y]")
        if box is None and points is not None and len(points) < SEGMENT_MIN_POINTS:
            raise ValueError(
                f"without a box give at least {SEGMENT_MIN_POINTS} clicks on the object: one click scored 0.60 IoU, "
                "three 0.72"
            )
        app = ctx.request_context.lifespan_context
        with get_images(src, pages) as images:
            out = []
            for image in images:
                w, h = image.width, image.height
                if points and any(not (0 <= x < w and 0 <= y < h) for x, y in points):
                    raise ValueError(f"every point must lie inside the image ({w} x {h})")
                if box is not None and (box[2] <= 0 or box[3] <= 0 or box[0] >= w or box[1] >= h):
                    raise ValueError(f"the box lies outside the image ({w} x {h})")
                result = segment_prompted(app, image, box, points, cutout)
                result.update(page_scope(image))
                out.append(result)
            return out

    @mcp.tool()
    def estimate_depth(
        ctx: Context[AppContext],
        src: ImagePath,
        boxes: Annotated[
            list[list[float]] | None,
            Field(
                description=(
                    "Boxes to compare, [[x1, y1, x2, y2], ...] in pixels (e.g. from `detect_objects`): each gets the "
                    "median closeness over the box and a `rank` (1 = nearest). Use tight boxes: background inside a "
                    "box counts too."
                ),
            ),
        ] = None,
        points: Annotated[
            list[list[float]] | None,
            Field(description="Pixels to compare, [[x, y], ...]: each gets its closeness and a `rank` (1 = nearest)."),
        ] = None,
        depth_map: Annotated[
            bool,
            Field(
                description=(
                    "Write the image's relative depth map as a greyscale PNG (white = nearest) to a local temp file "
                    "(kept at least 24 hours) and return `depth_map_path`."
                ),
            ),
        ] = True,
        pages: Pages = None,
    ) -> list[dict[str, Any]]:
        """Which parts of an image are nearer the camera: relative depth from one photo, not distances.

        Of two boxed objects a person called clearly at different distances, the nearer was
        ranked nearer 97.3% of the time (183 pairs in fresh photos; indoor 97.9%, outdoor 96.6%);
        of two pixels whose true depths differed by 25% or more, 89.7% (771 laser-scanned DIODE
        photos). Things at about the same distance are not reliably ordered, there are no metres,
        and a value cannot be compared between images. A box is read by its median, background
        included, so a thin or open object (a pole, an arch, a tree) can rank wrong: give tight
        boxes, or points on the objects.

        Returns per image (a PDF gives one per page): `closeness` from 0 (farthest in this image)
        to 1 (nearest) for each of `boxes` and `points`, with `rank` (1 = nearest), `depth_map_path`
        (a greyscale PNG, white = nearest) unless `depth_map=false`, `reliability`, `note` and
        `image_size`. DPT-Hybrid (Intel) on CPU, about 0.35 s per image.
        """
        if boxes is not None and any(len(b) != 4 or b[2] <= b[0] or b[3] <= b[1] for b in boxes):
            raise ValueError("each box must be [x1, y1, x2, y2] with x2 > x1 and y2 > y1")
        if points is not None and any(len(p) != 2 for p in points):
            raise ValueError("each point must be [x, y]")
        if not boxes and not points and not depth_map:
            raise ValueError("nothing to return: give boxes or points, or leave depth_map on")
        app = ctx.request_context.lifespan_context
        with get_images(src, pages) as images:
            out = []
            for image in images:
                w, h = image.width, image.height
                if points and any(not (0 <= x < w and 0 <= y < h) for x, y in points):
                    raise ValueError(f"every point must lie inside the image ({w} x {h})")
                if boxes and any(b[2] <= 0 or b[3] <= 0 or b[0] >= w or b[1] >= h for b in boxes):
                    raise ValueError(f"a box lies outside the image ({w} x {h})")
                result = depth_report(app, image, boxes, points, depth_map)
                result.update(page_scope(image))
                out.append(result)
            return out

    @mcp.tool()
    def spatial_relations(
        ctx: Context[AppContext],
        src: ImagePath,
        objects: Annotated[
            list[str],
            Field(description="Names of the objects to locate and compare, e.g. ['hand', 'sword', 'shield']."),
        ],
        masks: Annotated[
            bool,
            Field(
                description=(
                    "If true, each object also carries `mask`: the SAM2 mask its measurements were made from, as "
                    "COCO RLE ({size: [height, width], counts}; decode with pycocotools.mask.decode), and the "
                    "result names `mask_format`. 0.80 IoU against COCO's outlines on 281 photos. No extra model call."
                )
            ),
        ] = False,
        boxes: Annotated[
            list[list[float] | None] | None,
            Field(
                description=(
                    "Which instance you mean, when the image shows several of a named object: one [x1, y1, x2, y2] in "
                    "pixels per entry of `objects`, in order (null = locate that name). E.g. a box from "
                    "`detect_objects`. Leave it out when there is one of each: boxes 10% off then lost contacts the "
                    "automatic boxes got right."
                )
            ),
        ] = None,
        pages: Pages = None,
    ) -> dict[str, Any]:
        """Measure how named objects in an image sit relative to one another.

        Contact, gap and containment between named objects, from their masks: contact was right 92% of the time
        and containment 84%. It takes the best match per name, so give two objects of one kind distinct names.

        Locates each object, segments it, and reports measurements that are hard
        to judge by eye: whether two things actually touch, how many pixels apart
        they are, how much of one lies inside the other and how deeply, plus each
        object's own elongation, straightness and end-to-end width profile.

        This reports geometry, not verdicts — it does not decide what is wrong.
        Interpret the numbers against what the scene ought to look like: a hand
        and the grip it holds that come back `separate` with a large `gap` are not
        in contact; a hand `overlapping` a shield with `a_inside_b` near 1.0 and a
        large `embed_depth` is buried in the shield face rather than gripping its
        rim. `a_inside_b` counts only material overlap, so tea in a cup seen from
        above -- the cup segmented as its rim -- reads 0 there, while
        `a_enclosed_by_b` (the share of a within b's outline, holes filled) reads
        1.0: use the enclosed figures for "is X in Y"; an open shape encloses
        nothing. In a flat image, something held *in front of* an object also
        sits within its outline (a microphone before a face): on 85 labelled
        pairs, enclosed > 0.5 held for 84% of containment pairs, 19% of contact
        pairs and 9% of separate ones, so read it with the scene in mind. An
        elongated object whose `end_symmetry` is near 1.0 is equally wide
        at both ends, unlike a blade that tapers to a point at one end only.

        Useful for checking whether a generated or edited image holds together
        physically, for verifying that an object is where it should be relative to
        another, and for any question of contact, containment or clearance that a
        bounding box cannot answer — boxes overlap whenever one object is simply
        in front of another.

        Takes the single best-scoring match per name, so this assumes one instance of
        each named object. Asked for 'red circle'/'blue circle'/'green circle' on a
        scene with one of each, the detector returned the same three boxes for every
        query — color alone doesn't reliably discriminate same-shaped objects — but the
        correctly-matching box scored highest every time, which is what this relies on.
        For several instances of one kind of thing, give them distinguishing names or say
        which you mean with `boxes`, or use `count_objects` for a tally instead. On 159 photo
        pairs, supplying the correct boxes took contacts found from 88 to 99 of 106 and separate
        pairs wrongly called touching from 23 to 5 of 53. That is a best case: the wrong box
        measures the wrong thing. An object located this way has `box_source: "caller"` and a
        null `score`; the server does not check that the box shows the named object.

        A maximally vague name in `objects` ("object", "thing", "item", ...) is guarded
        the same way `detect_objects`/`count_objects` are: a near-full-frame box from a
        name with nothing distinctive to point to is dropped rather than treated as a
        located match, so it doesn't get reported here as the "best-scoring" box for
        that name.

        Each object carries its detector `score` and `box_norm` (0-1000 grid); each pair's
        `gap` and `embed_depth` also come as `*_diagonal_share` (over the image diagonal), and
        an unmeasurable value is `null`. Names not reported are listed in `not_found` (no box)
        and `truncated_objects` (past 12 objects, never asked). On a multi-page PDF only one page
        is measured, named by `assessed_page` / `assessed_page_count`.
        """
        app = ctx.request_context.lifespan_context
        with get_images(src, pages) as images:
            image = images[0]
            if boxes is not None:
                _check_caller_boxes(objects, boxes, image.width, image.height)
            found = locate_related(app, image, objects, boxes)
            located: list[dict[str, Any]] = found["located"]
            # Names it did not report (Output_And_Ingestion_Plan step 10): silently missing before 2026-12-07.
            missing: dict[str, Any] = {}
            if found["not_found"]:
                missing["not_found"] = found["not_found"]
            if found["truncated"]:
                missing["truncated_objects"] = found["truncated"]

            if not located:
                return {
                    "image_size": [image.width, image.height],
                    "objects": [],
                    "relations": [],
                    "note": "None of the requested objects were found.",
                    **missing,
                    **page_scope(image, "assessed_"),
                }

            segments = app.segmenter.segment(image, [cast(list[int], obj["box"]) for obj in located])
            for obj, mask in zip(located, segments, strict=True):
                obj.update(geometry.describe(mask))
                if masks:
                    obj["mask"] = rle_encode(mask)

            diagonal = math.hypot(image.width, image.height)
            relations = [
                {"a": located[i]["id"], "b": located[j]["id"], **_with_diagonal_shares(rel, diagonal)}
                for i in range(len(segments))
                for j in range(i + 1, len(segments))
                for rel in (geometry.relation(segments[i], segments[j]),)
            ]

            return {
                "image_size": [image.width, image.height],
                "mask_resolution": MASK_DECODE_RESOLUTION,
                **({"mask_format": MASK_FORMAT} if masks else {}),
                "objects": located,
                "relations": relations,
                **missing,
                **page_scope(image, "assessed_"),
            }
