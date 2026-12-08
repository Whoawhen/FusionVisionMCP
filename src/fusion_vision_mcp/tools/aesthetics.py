"""Aesthetic tools: `score_aesthetics` and `measure_framing`."""

import os
from collections.abc import Sequence
from typing import Annotated, Any

from mcp.server.mcpserver import Context, MCPServer
from pydantic import Field

from fusion_vision_mcp.analysis import (
    _COMPARE_TIE,
    _aesthetic_comparison,
    _enrich_aesthetics,
    _framing_one,
    framing_diff,
)
from fusion_vision_mcp.images import get_images, page_scope
from fusion_vision_mcp.params import ImagePath, Pages
from fusion_vision_mcp.protocols import AppContext


def register(mcp: MCPServer) -> None:
    @mcp.tool()
    def score_aesthetics(
        ctx: Context[AppContext],
        src: ImagePath,
        style_context: Annotated[
            bool,
            Field(
                description=(
                    "When true, also classify the image's medium/genre (photograph, oil "
                    "painting, digital illustration, ...) using the already-loaded CLIP "
                    "backbone, and return it alongside the score. The aesthetic head was "
                    "trained on photographs, so a non-photographic medium is the context the "
                    "score must be read in -- an oil painting scoring ~5.8 is not 'wrong'. "
                    "Default false keeps the original {score, rating} shape; true adds {style, "
                    "style_distribution} to each result."
                )
            ),
        ] = False,
        compare_with: Annotated[
            os.PathLike[str] | str | None,
            Field(
                description=(
                    "Path or URL of a reference image to compare against. The predictor's "
                    "documented valid use is like-with-like comparison (edits of one image, or "
                    "several shots of one subject), so this routes you there instead of a single "
                    "bias-affected absolute number: both images are scored and the result carries "
                    "the per-image scores, the `delta`, and `preferred` ('image'/'reference'/'tie', "
                    "tie when |delta| < 0.05). With style_context=true, both media are classified "
                    "and a `cross_medium_warning` is added when they differ (cross-medium "
                    "comparison is out of calibrated scope). Each image page is compared to the "
                    "first page of the reference (named in `reference_page`/`reference_page_count` when the "
                    "reference has more than one page). Omit (default) for the original single-image "
                    "scoring shape."
                )
            ),
        ] = None,
        pages: Pages = None,
    ) -> list[dict[str, Any]]:
        """Rate how aesthetically pleasing an image looks, independent of its content.

        A photography-trained 1-10 score for ranking edits or shots of one subject (it agrees with people's
        ratings at rho about 0.5). It is not a verdict; on non-photographic media read it with `style_context`.

        Uses a CLIP-based predictor trained on human aesthetic ratings (the LAION
        "improved aesthetic predictor"). Reflects visual qualities like lighting,
        composition and clarity — not whether the subject matter is correct or
        matches a prompt. A technically accurate but flatly-lit, cluttered photo can
        score low; a blurry but beautifully lit one can score comparatively higher.

        Returns one dict per page/image. `score` is roughly on a 1-10 scale;
        `rating` buckets it coarsely for quick triage -- read `score` for anything
        comparative. `photographic_aesthetic` repeats `score`, and
        `photographic_aesthetic_applicable` is false when `style_context=true`
        classified the image as something other than a photograph. `technical_quality`
        (0-100, sharpness/noise/exposure via MUSIQ) appears only when the server has
        that backend.

        Against reference ratings from frontier vision models its ranking correlates moderately
        (Spearman rho about 0.5): it orders images plausibly, but two scores a few
        tenths apart are not a reliable preference.

        Its training set was photographic, so it rates photographs, not fine art:
        celebrated paintings and illustrations score middling (Hokusai's "The Great
        Wave" comes back around 5.8) without that meaning anything is wrong with
        them. Use it to compare like with like — several shots of the same subject,
        or successive edits of one image — and do not read a single absolute score
        as a verdict on quality.

        Set `style_context=true` to also get the medium the score is being read in.
        The CLIP backbone (already loaded for scoring) classifies the image as a
        photograph, oil painting, digital illustration, etc., and that `style` plus
        its `style_distribution` are added to each result. This is the local-model
        answer to the photography bias: it doesn't make the head understand fine art,
        but it tells you *that* the score is for a non-photographic medium, so you
        read it with the documented caveat instead of as an absolute verdict.

        Set `compare_with` to a reference image to switch to relative mode: both
        images are scored and the result becomes one entry per image page carrying
        `{image, reference, delta, preferred}`, with `preferred` being `"image"` /
        `"reference"` / `"tie"` (tie when |delta| < 0.05). This is the predictor's
        calibrated use -- like-with-like comparison -- so it sidesteps the absolute
        photography bias that makes a single score misleading across media. With
        `style_context=true`, both media are classified and a `cross_medium_warning`
        is added when they differ (cross-medium comparison is out of calibrated
        scope). The absolute score is not recalibrated; the relative delta is the
        actionable output.
        """
        app = ctx.request_context.lifespan_context
        with get_images(src, pages) as images:
            if compare_with is None:
                styles: Sequence[dict[str, Any] | None]
                if style_context:
                    results, styles = app.aesthetic.score_and_classify(images)
                else:
                    results = app.aesthetic.score(images)
                    styles = [None] * len(images)
                for image, result, style in zip(images, results, styles, strict=True):
                    if style is not None:
                        result["style"] = style["style"]
                        result["style_distribution"] = style["distribution"]
                    _enrich_aesthetics(app, image, result, style)
                return results

            # Relative mode: the predictor's documented valid use is like-with-like
            # comparison, so route callers there instead of a single bias-affected
            # absolute number. Score both, report the delta and which is preferred;
            # with style_context, warn when the two media differ.
            with get_images(compare_with) as ref_images:
                out = _aesthetic_comparison(app, images, ref_images, style_context)
                # Every page is compared with the reference's first page: say so when the reference has more than one.
                ref_scope = page_scope(ref_images[0], "reference_")
                return [{**entry, **ref_scope} for entry in out]

    @mcp.tool()
    def measure_framing(
        ctx: Context[AppContext],
        src: ImagePath,
        target_subject: Annotated[
            str,
            Field(
                description=(
                    "Name of the main subject, e.g. 'the dog'. Omit to have Moondream2 name it "
                    "(about 10 s); the name used is returned as `subject`."
                )
            ),
        ] = "",
        low_score_threshold: Annotated[
            float, Field(description="Below this aesthetic score, ask Moondream2 to explain why.")
        ] = 5.0,
        style_context: Annotated[
            bool,
            Field(
                description=(
                    "When true, also classify the image's medium/genre (photograph, oil "
                    "painting, ...) using the already-loaded CLIP backbone and add it to the "
                    "result as `style` and `style_distribution`. The aesthetic head was trained "
                    "on photographs, so a non-photographic medium is the context the score is "
                    "read in. Default false omits the classification."
                )
            ),
        ] = False,
        check_background: Annotated[
            bool,
            Field(
                description=(
                    "When true, ask Moondream2 whether the background competes with the "
                    "subject and add `background: {busy, reliability}`. A hint, not a measurement: "
                    "it agreed with a person's blind calls on 69% of 52 held-out photos. About 10 s "
                    "per image, so it is off by default."
                )
            ),
        ] = False,
        compare_with: Annotated[
            os.PathLike[str] | str | None,
            Field(
                description=(
                    "Path or URL of a reference image to compare against. When set, both the "
                    "image and the reference are critiqued and the result becomes "
                    "{image, reference, delta, preferred} (plus cross_medium_warning when "
                    "style_context=true and the media differ). Same like-with-like framing as "
                    "score_aesthetics' compare_with. Omit (default) for the single-image critique."
                )
            ),
        ] = None,
        pages: Pages = None,
    ) -> dict[str, Any]:
        """Measure how an image frames its main subject: where it sits, how much of the frame it fills.

        The subject box matched a labeller's 84% of the time, the same fifth of the frame 80-90% of the time and
        the same size class 76-82%. It measures, it does not judge: the short note on low scorers is a weak opinion.

        Finds the main subject's box, then reports its place and size in the frame in
        words and numbers, a rule-of-thirds/centeredness check, and the `score_aesthetics`
        score. These are measurements, not a judgement of whether the shot works. Only
        when the score is below `low_score_threshold` does it add a short Moondream2
        explanation of what looks off; treat that prose as a weak opinion (it trails
        frontier models' critiques by about 7 points of word overlap).

        Returns `image_size`, `subject_box` (with `subject_box_norm` on a 0-1000 grid and
        `subject_source`: "caller", "moondream_named" or "dense_region_fallback", how the box
        was chosen), `aesthetics`, and `framing` (with
        `thirds_offset` near 0 meaning the subject sits on a rule-of-thirds power
        point, and `center_offset` near 0 meaning it is dead-center instead).
        `framing` also says where the subject sits in words: `horizontal` (left,
        left_third, center, right_third, right) and `vertical` (top, upper_third,
        middle, lower_third, bottom), the fifth of the frame its box centre falls in,
        and `size` (small < 0.10 of the frame, medium < 0.40, large < 0.75, else
        fills) with the exact `area_share`. Against a labeller's boxes, the tool's
        box gave the same horizontal fifth on 88-90% of photos, the same vertical
        fifth on 80-87% and the same size on 76-82% (VisionBench, two held-out sets).

        The prose critique only runs below `low_score_threshold`; pass
        `low_score_threshold=10` to get it on every image.

        Pass `target_subject` whenever you know what the subject is — from your own
        context or a prior `caption` call. Without it, Moondream2 names the main subject
        (returned as `subject`) and Florence-2 boxes that name; if Moondream2 says there is
        no single subject, the largest, most central region is used instead. Measured
        2026-10-11 against a labeller's boxes on 96 fresh photos, the named box overlapped
        theirs (IoU >= 0.5) on 84.4% against 75.0% for the old region pick, at about 10 s
        more per call. If nothing can be located, returns a
        soft-failure shape (image size, aesthetic score, and a "note") rather than
        raising. Only the first page of a PDF is assessed (page 1, or the first of `pages`); on a PDF
        of more than one page the result names it (`assessed_page`, `assessed_page_count`).

        With `check_background=true` the result also carries `background: {busy, reliability}`, Moondream2's
        yes/no on whether the background competes with the subject. Read it as a hint:
        against a person's blind calls it agreed on 88% of 25 tune photos and 69% of 52
        held-out ones (VisionBench `composition_critique.py`, 2026-10-11). Whether the
        background is *blurred* is not reported: neither a sharpness measurement nor
        Moondream2 held up on held-out photos.

        Set `style_context=true` to also get the image's medium (`style` plus
        `style_distribution`), so the aesthetic score is read in the context of its
        medium — the documented photography bias means a non-photographic medium
        should not be judged by the raw score.

        Set `compare_with` to a reference image to switch to relative mode: both
        images are critiqued and the result becomes
        `{image, reference, delta, preferred}` (tie when |delta| < 0.05), plus a
        `cross_medium_warning` when `style_context=true` and the two media differ.
        `target_subject` is looked for in both images; a reference without it auto-picks its
        subject and says `target_subject_not_found`. When both sides located a subject,
        `framing_diff` gives image minus reference for `area_share`, `thirds_offset` and
        `center_offset`, and which of `horizontal`, `vertical`, `size` changed.
        Same like-with-like framing as `score_aesthetics`' `compare_with`; the
        absolute score is not recalibrated, the relative delta is.
        """
        app = ctx.request_context.lifespan_context
        with get_images(src, pages) as images:
            image = images[0]
            # Only the first page given is assessed: say which, on a PDF of more than one page.
            scope = page_scope(image, "assessed_")
            if compare_with is None:
                return {
                    **_framing_one(app, image, target_subject, low_score_threshold, style_context, check_background),
                    **scope,
                }

            # Relative mode: critique both the image and the reference, then report
            # the per-image critiques, the aesthetic delta, and which is preferred --
            # the same like-with-like framing as score_aesthetics' compare_with. The
            # reference's images must stay open while they are critiqued, so the
            # comparison runs inside the reference's context manager.
            with get_images(compare_with) as ref_images:
                ref = ref_images[0]
                img_result = _framing_one(
                    app, image, target_subject, low_score_threshold, style_context, check_background
                )
                # The caller's subject is looked for on both sides (Output_And_Ingestion_Plan step 13; before
                # 2026-12-07 the reference always auto-picked its own). Not found there: the reference auto-picks.
                ref_result = _framing_one(
                    app, ref, target_subject, low_score_threshold, style_context, check_background
                )
                if target_subject and "subject_box" not in ref_result:
                    ref_result = _framing_one(app, ref, "", low_score_threshold, style_context, check_background)
                    ref_result["target_subject_not_found"] = target_subject
                img_score = img_result.get("aesthetics", {}).get("score")
                ref_score = ref_result.get("aesthetics", {}).get("score")
                delta: float | None = None
                preferred = "tie"
                if img_score is not None and ref_score is not None:
                    delta = round(img_score - ref_score, 4)
                    if delta > _COMPARE_TIE:
                        preferred = "image"
                    elif delta < -_COMPARE_TIE:
                        preferred = "reference"
                comparison: dict[str, Any] = {
                    "image": {**img_result, **scope},
                    "reference": {**ref_result, **page_scope(ref, "assessed_")},
                    "delta": delta,
                    "preferred": preferred,
                }
                diff = framing_diff(img_result, ref_result)
                if diff is not None:
                    comparison["framing_diff"] = diff
                if (
                    style_context
                    and img_result.get("style") is not None
                    and ref_result.get("style") is not None
                    and img_result.get("style") != ref_result.get("style")
                ):
                    comparison["cross_medium_warning"] = (
                        "the image and reference are different media; the score is calibrated "
                        "for like-with-like comparison, so this delta is out of scope"
                    )
                return comparison
