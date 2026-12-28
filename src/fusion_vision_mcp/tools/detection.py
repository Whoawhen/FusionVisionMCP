"""Detection and measurement tools: `detect_objects`, `dense_region_caption`, `count_objects`, `segment`,
`estimate_depth` and `spatial_relations`."""

import math
from typing import Annotated, Any, Final, Literal, cast

from mcp.server.mcpserver import Context, MCPServer
from pydantic import Field

from fusion_vision_mcp import geometry
from fusion_vision_mcp.analysis import (
    _add_silhouette,
    _attach_annotated_images,
    _region_label_consensus,
    add_box_trust,
    add_cutouts,
    add_image_geometry,
    add_masks,
    count_report,
    dense_regions,
    depth_report,
    locate_related,
    same_box,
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
from fusion_vision_mcp.images import first_page, get_images, page_scope
from fusion_vision_mcp.masks import MASK_FORMAT, rle_encode
from fusion_vision_mcp.params import READ_ONLY, WRITES_TEMP_FILES, ImagePath, Pages, require_text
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
    @mcp.tool(annotations=WRITES_TEMP_FILES)
    def detect_objects(
        ctx: Context[AppContext],
        src: ImagePath,
        object_name: Annotated[
            str,
            Field(
                description=(
                    "The object to locate, as a short noun phrase: 'person', 'the red mug'. Specific names work "
                    "better than broad ones. Give this or `object_names`."
                )
            ),
        ] = "",
        return_annotated: Annotated[
            bool,
            Field(
                description=(
                    "If true, also save a copy of the image with the boxes drawn and return its local path as "
                    "`annotated_image_path` (null when nothing was boxed). Kept at least 24 hours."
                )
            ),
        ] = False,
        object_names: Annotated[
            list[str] | None,
            Field(
                description=(
                    "Instead of `object_name`: up to 12 names to locate in one call. Returns a dict keyed by "
                    "name; each value is what a call with that name alone returns."
                )
            ),
        ] = None,
        max_boxes: Annotated[
            int | None,
            Field(
                ge=1,
                description=(
                    "Keep only the first N boxes (best first) in every per-box field, and add `total_candidates` "
                    "(candidates, not a count) and `boxes_truncated`. Useful for crowded scenes, which can return "
                    "over 100 boxes. Default: every box."
                ),
            ),
        ] = None,
        masks: Annotated[
            bool,
            Field(
                description=(
                    "If true, add `masks`: the outline of the object in each box as COCO RLE ({size: [height, "
                    "width], counts}; decode with pycocotools.mask.decode), index-aligned with `bboxes`. The "
                    "first box's mask overlapped the true outline at 0.81 IoU, against 0.61 for the box itself. "
                    "About 0.9 s per image."
                )
            ),
        ] = False,
        cutouts: Annotated[
            bool,
            Field(
                description=(
                    "If true, add `cutouts`: a transparent PNG of the object in each of the first 10 boxes, as "
                    "{path, box, alpha} (null when there is none), kept at least 24 hours. Edges are refined for "
                    'hair, fur and glass; `alpha: "raw_mask"` means the plain mask was used, and '
                    "`fallback_reason` says why. A cutout is only as good as its box. Use `max_boxes=1` for the "
                    "top box only."
                )
            ),
        ] = False,
        pages: Pages = None,
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """Locate a named object: scored bounding boxes and center points, best first. Use it for "where is X?".

        Use another tool for "how many" (`count_objects`) and for whether two things touch or one is inside another
        (`spatial_relations`): boxes overlap as soon as one object is in front of another.

        How far to trust it: the first box lands on a real instance 71-73% of the time. The rest are candidates, whatever
        their score: parts, duplicates and second guesses, so the number of boxes is not a count. A box is not proof that the
        object is there: it boxed 21% of absent objects that would fit the scene, and found 84% of present ones.

        Returns per image: `bboxes` ([x1, y1, x2, y2] in pixels), `points` (box centers), `labels`, `scores` and `trust`
        ("top" for the first box, "candidate" for the rest), all index-aligned; `bboxes_norm` (0-1000 per axis) and
        `image_size`; and `detector`, the model that ran. "sam3" is the measured one. When it cannot load, "grounding_dino"
        or "florence2" answers instead and boxes absent objects far more often; "florence2" gives no scores and repeats your
        query as the label.

        Pass `object_names` to look for several things in one call; the result is then keyed by name. A vague name ("object",
        "thing") whose box covers the whole frame returns nothing. About 7 s per name on CPU, less for further names on the
        same image.
        """
        app = ctx.request_context.lifespan_context
        names = _detect_names(object_name, object_names)
        with get_images(src, pages) as images:
            if object_names is None:
                return _detect_one(app, images, names[0], return_annotated, max_boxes, masks, cutouts)
            # One name at a time over the same image list a single-name call gets, so each value is that call's
            # result; SAM 3's encode cache (the last image's pixels) makes names after the first cheap on one image.
            return {name: _detect_one(app, images, name, return_annotated, max_boxes, masks, cutouts) for name in names}

    @mcp.tool(annotations=READ_ONLY)
    def dense_region_caption(ctx: Context[AppContext], src: ImagePath, pages: Pages = None) -> list[dict[str, Any]]:
        """List what is in an image without naming anything first: a short caption and a box for each region it finds.

        How far to trust it: it finds about 74% of labelled regions, but the boxes are loose (about 25% overlap with the true
        ones on average) and the captions are hints, not identifications.

        Use `caption` for one description of the whole scene, and `detect_objects` once you know the name of what you want to
        locate. Returns per image: `labels`, `bboxes` and `points` (box centers, pixels), index-aligned, and `image_size`.
        """
        with get_images(src, pages) as images:
            return dense_regions(ctx.request_context.lifespan_context, images)

    @mcp.tool(annotations=WRITES_TEMP_FILES)
    def count_objects(
        ctx: Context[AppContext],
        src: ImagePath,
        object_name: Annotated[
            str,
            Field(
                description=(
                    "The object to count, as a short noun phrase: 'person', 'the red mug'. Specific names work "
                    "better than broad ones."
                )
            ),
        ],
        verify_silhouette: Annotated[
            bool,
            Field(
                description=(
                    "Default true: when only one region is found, outline it and report its notches as "
                    "`silhouette` (`lobes` and `by_radial` are two independent estimates; ignore them when "
                    "`shattered` or `clipped` is true). It never changes `count`."
                )
            ),
        ] = True,
        consensus: Annotated[
            bool,
            Field(
                description=(
                    "When true, also report how many `dense_region_caption` labels contain the name, as "
                    "`consensus`. Agreement is not evidence: photo counts were right less often when the two "
                    "agreed (43%) than when they differed (66%). Adds a few seconds."
                )
            ),
        ] = False,
        vqa_estimate: Annotated[
            bool,
            Field(
                description=(
                    "When true, also ask a vision model how many there are and attach its answer as "
                    "`estimates.vqa`. An estimate, not a tally."
                )
            ),
        ] = False,
        threshold: Annotated[
            float,
            Field(
                ge=0.0,
                le=1.0,
                description=(
                    "Photo detector's score floor. The default, 0.425, was tuned for exact counts on real photos. "
                    "Raise it (e.g. 0.5) when look-alike distractors are being counted; raising it can also drop "
                    "real objects. Any other value turns off the model checks described under `lfm_check`."
                ),
            ),
        ] = COUNT_BOX_THRESHOLD,
        adaptive_threshold: Annotated[
            bool,
            Field(
                description=(
                    "Default true: raise the score floor when there is a clear gap between strong and weak "
                    "detections, which removes clutter in textured scenes. It can drop a real but weaker second "
                    "object; set false if one seems to be missing. False also turns off the model checks "
                    "described under `lfm_check`."
                )
            ),
        ] = True,
        clip_art: Annotated[
            bool,
            Field(
                description=(
                    "When true, count with the detector used for flat images even if this image was taken for a "
                    "photo. Try it when flat vector art was over-counted. `scores` is null on this path."
                )
            ),
        ] = False,
        lfm_check: Annotated[
            bool,
            Field(
                description=(
                    "Default true: two vision models check the detector's count. One can turn a weak single "
                    "detection, or any flat-image count, into 0, or a near-miss 0 into 1; the other recounts a "
                    "count of 1 or more; doubtful counts of 1-2 on photos are checked again by cropping. This is "
                    "what the accuracy figures describe. Set false for the detector's own count, faster and less "
                    "accurate."
                )
            ),
        ] = True,
        return_annotated: Annotated[
            bool,
            Field(
                description=(
                    "If true, also save a copy of the image with the counted boxes drawn and return its local "
                    "path as `annotated_image_path`."
                )
            ),
        ] = False,
        pages: Pages = None,
    ) -> list[dict[str, Any]]:
        """Count how many of a named object an image shows. Use this, not `detect_objects`, for "how many".

        How far to trust it: exact on 64% of photo counts and 81% of flat-image counts (clip art, charts, screenshots).
        `count_agreement` is the best guide for one result. When a second model's count agreed, a photo count of 1 or more was
        exact 85% of the time if the object was there, but 67% once absent look-alikes are included; flat images 94% and 89%.
        When it differed: photos 37% and 31%, flat 58% and 54%. Re-check a count that disagrees.

        - Crowds: report `crowd_range` rather than `count` when it is present; it held the true count for about 80% of crowds.
          If you expect only one or a few objects, its presence suggests `count` is too high.
        - Presence: 0 is the best local sign that something is absent, not proof. A count of 1 or more is not proof that it is
          there: look-alikes are often counted.
        - Known failures: overlapping objects merge into one; a patterned object can be counted part by part (a spotted ball
          asked for as "ball" came back 19).

        Returns per image: `count`; `bboxes`, `points` and `labels` (index-aligned pixels) with `bboxes_norm` (0-1000) and
        `image_size`; `scores`, null when the counting model gives none; `count_basis`, the step that set the count;
        `detector_count`, the first detector's number, which `possibly_more` and `crowd_range` refer to (usually absent on
        flat images, where `detector` is null because no detector ran); `count_agreement`; and `count_reliability`, how often
        a count of this size was exact, with and without absent objects. A count of 1 may add `silhouette`, the notches in
        that region's outline, which can be parts of one object (petals) or merged objects. A `skipped` note means a checking
        model could not load.

        About 20 s on CPU once its models are loaded; `lfm_check=false` is faster and less accurate.
        """
        require_text(object_name, "object_name")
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
                flat_detector=not lfm_check or getattr(app, "box_counter", None) is None,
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
                # An explicit vqa_estimate=true is always answered (Output_And_Ingestion_Plan step 7, 2026-12-07).
                if vqa_estimate:
                    result["estimates"] = {"vqa": vqa_count_estimate(app, image, object_name)}
                add_image_geometry(image, result)

            if return_annotated:
                _attach_annotated_images(images, results, fallback_label=object_name)

            return results

    @mcp.tool(annotations=WRITES_TEMP_FILES)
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
                    "If true, also save the object as a transparent PNG with a refined edge, as `cutout` {path, "
                    "box, alpha}. Kept at least 24 hours."
                ),
            ),
        ] = False,
        pages: Pages = None,
    ) -> list[dict[str, Any]]:
        """Outline the object at a box or under your clicks, without naming it: one mask per image.

        Use it when you know where the object is but `detect_objects` cannot name it, or to outline a region you chose. It
        masks whatever is there; it does not say what it is, or that it is one object.

        How far to trust it: overlap with the true outline averaged 0.80 IoU from a box, 0.72 from three clicks and 0.60 from
        one click, so at least three clicks are needed without a box. Small objects are weaker. `predicted_iou` is the model's
        own estimate for this mask: higher is better, but it is not a probability.

        Returns per image: `mask` (COCO RLE), `prompt`, `predicted_iou`, `reliability`, `mask_box` (pixels, null when empty),
        `area_share`, `image_size` and, with `cutout=true`, `cutout`. On a PDF the same prompt is used on every page. About
        0.6 s per image.
        """
        if box is None and not points:
            raise ValueError("give a box, points (at least 3 without a box), or both")
        if box is not None and (
            len(box) != 4 or not all(map(math.isfinite, box)) or box[2] <= box[0] or box[3] <= box[1]
        ):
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

    @mcp.tool(annotations=WRITES_TEMP_FILES)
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
        """Rank which parts of an image are nearer the camera, from one photo. Relative depth, not distances.

        How far to trust it: of two objects clearly at different distances, the nearer was ranked nearer 97% of the time; of
        two pixels whose depths differed by 25% or more, 90%. Things at about the same distance are not reliably ordered.
        There are no metres, and values cannot be compared between images. A box is read by its median, background included,
        so a thin or open object (a pole, an arch, a tree) can rank wrong: give tight boxes, or points on the object.

        Returns per image: for each of `boxes` and `points`, `closeness` from 0 (farthest in this image) to 1 (nearest) and
        `rank` (1 = nearest); `depth_map_path`, a greyscale PNG (white = nearest), unless `depth_map=false`; `reliability`,
        `note` and `image_size`. About 0.35 s per image.
        """
        if boxes is not None and any(
            len(b) != 4 or not all(map(math.isfinite, b)) or b[2] <= b[0] or b[3] <= b[1] for b in boxes
        ):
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

    @mcp.tool(annotations=READ_ONLY)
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
                    "If true, each object also carries `mask`, the outline its measurements were made from, as "
                    "COCO RLE ({size: [height, width], counts}; decode with pycocotools.mask.decode). 0.80 IoU "
                    "against true outlines. No extra time."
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
        """Measure how named objects sit relative to one another: whether they touch, the gap between them, and whether one is
        inside another. Use it for contact, containment and clearance, which bounding boxes cannot answer.

        How far to trust it: contact was right 92% of the time and containment 84%. It locates each name and measures whatever
        it found, so a name that is not in the image can land on something else. `same_box: true` on a pair means both names
        landed on the same region: treat that pair as unmeasured. Check that each object's `box` and `score` make sense.

        It uses the best match per name, so ask for one instance of each. For several of one kind, use distinguishing names
        or say which you mean with `boxes`.

        Returns `objects` (each with `id`, `box`, `score`, `area` and shape measurements), `relations`, `not_found`,
        `truncated_objects` (names past the 12th) and `image_size`. Per pair in `relations`:
        - `state` (separate, touching or overlapping); `gap` and `embed_depth` in pixels, and as `*_diagonal_share`.
        - `a_inside_b`: the share of a's area that overlaps b's own material.
        - `a_enclosed_by_b`: the share of a within b's outline. Use this one for "is X in Y" (tea in a cup seen from above).
          Something held in front of an object also counts as enclosed.
        An unmeasurable value is null.

        These are measurements, not a verdict on whether the scene is right. Only one page of a PDF is
        measured: the first in `pages`. About 5-10 s on CPU.
        """
        if not objects:
            raise ValueError("objects is empty: give the names of the objects to compare.")
        for name in objects:
            require_text(name, "a name in objects")
        app = ctx.request_context.lifespan_context
        with get_images(src, first_page(pages)) as images:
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
                {
                    "a": located[i]["id"],
                    "b": located[j]["id"],
                    # Two names on one region: the relation below is that region against itself.
                    **({"same_box": True} if same_box(located[i]["box"], located[j]["box"]) else {}),
                    **_with_diagonal_shares(rel, diagonal),
                }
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
                **({"note": "Only one name was given, so there was nothing to compare."} if len(objects) == 1 else {}),
                **missing,
                **page_scope(image, "assessed_"),
            }
