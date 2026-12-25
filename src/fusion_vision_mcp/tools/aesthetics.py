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
from fusion_vision_mcp.images import first_page, get_images, page_scope
from fusion_vision_mcp.params import READ_ONLY, ImagePath, Pages
from fusion_vision_mcp.protocols import AppContext


def register(mcp: MCPServer) -> None:
    @mcp.tool(annotations=READ_ONLY)
    def score_aesthetics(
        ctx: Context[AppContext],
        src: ImagePath,
        style_context: Annotated[
            bool,
            Field(
                description=(
                    "When true, also classify the medium (photograph, oil painting, digital illustration, ...) as "
                    "`style` and `style_distribution`, and add `photographic_aesthetic_applicable`: false means "
                    "the score is outside what it was trained on. The style is a best guess."
                )
            ),
        ] = False,
        compare_with: Annotated[
            os.PathLike[str] | str | None,
            Field(
                description=(
                    "Path or URL of a reference image. Both are scored, and the result gives each score, `delta` "
                    "and `preferred` ('image', 'reference' or 'tie' when they differ by under 0.05). Compare like "
                    "with like; with style_context=true, `cross_medium_warning` appears when the two media "
                    "differ. Every page is compared with the reference's first page."
                )
            ),
        ] = None,
        pages: Pages = None,
    ) -> list[dict[str, Any]]:
        """Score how good a photo looks, on a scale of about 1 to 10. Use it to compare edits or shots of one subject.

        How far to trust it: its ranking agrees moderately with reference ratings (rank correlation about 0.5). Scores a few
        tenths apart are not a reliable preference, and one score on its own is not a verdict. It reflects light, clarity and
        composition, not whether the content is correct. It was trained on photographs: paintings and illustrations score
        middling without anything being wrong with them.

        Returns per image: `score`; `rating`, a coarse bucket of it; and `technical_quality` (0-100, sharpness, noise and
        exposure) when the server has that model. With `compare_with`: `image`, `reference`, `delta` (image minus reference)
        and `preferred`. About 1 s per image.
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
            with get_images(compare_with, pages=[1]) as ref_images:
                out = _aesthetic_comparison(app, images, ref_images, style_context)
                # Every page is compared with the reference's first page: say so when the reference has more than one.
                ref_scope = page_scope(ref_images[0], "reference_")
                return [{**entry, **ref_scope} for entry in out]

    @mcp.tool(annotations=READ_ONLY)
    def measure_framing(
        ctx: Context[AppContext],
        src: ImagePath,
        target_subject: Annotated[
            str,
            Field(
                description=(
                    "The main subject's name, e.g. 'the dog'. Omit it to have a small model name one; the name "
                    "used is returned as `subject`."
                )
            ),
        ] = "",
        low_score_threshold: Annotated[
            float,
            Field(
                ge=0.0,
                le=10.0,
                description=(
                    "Default 0 (off). When the aesthetic score is below this, a small model writes a two-sentence "
                    "`critique`. It is a weak opinion; pass 10 to get it on every image."
                ),
            ),
        ] = 0.0,
        style_context: Annotated[
            bool,
            Field(
                description=(
                    "When true, also classify the medium (photograph, oil painting, ...) as `style` and "
                    "`style_distribution`, a best guess. The aesthetic score was trained on photographs, so read "
                    "it with care on anything else."
                )
            ),
        ] = False,
        check_background: Annotated[
            bool,
            Field(
                description=(
                    "When true, add `background` {busy, reliability}: a small model's yes/no on whether the "
                    "background competes with the subject. A hint: it agreed with a person on 69% of photos. Adds "
                    "about 10 s."
                )
            ),
        ] = False,
        compare_with: Annotated[
            os.PathLike[str] | str | None,
            Field(
                description=(
                    "Path or URL of a reference image. Both are measured, and the result gives each measurement, "
                    "the aesthetic `delta`, `preferred` and `framing_diff` (image minus reference)."
                )
            ),
        ] = None,
        pages: Pages = None,
    ) -> dict[str, Any]:
        """Measure how an image frames its main subject: where the subject sits and how much of the frame it fills.

        How far to trust it: its subject box matched a person's 84% of the time, the position 80-90% and the size class
        76-82%. It measures; it does not say whether the shot works.

        Pass `target_subject` when you know what the subject is. Without it a small model names the subject, which takes about
        10 s more and can pick the wrong thing: check `subject` and `subject_box`.

        Returns `subject`, `subject_box` (pixels, with `subject_box_norm` on 0-1000), `subject_source`, `image_size`,
        `aesthetics` (as `score_aesthetics` gives) and `framing`:
        - `horizontal` (left, left_third, center, right_third, right) and `vertical` (top, upper_third, middle, lower_third,
          bottom): the fifth of the frame the subject's center is in.
        - `size` (small, medium, large, fills) and `area_share`, the share of the frame its box covers.
        - `thirds_offset`, near 0 when the subject is on a rule-of-thirds point; `center_offset`, near 0 when it is centered.
        If no subject is found, a `note` says so. With `compare_with`: `image`, `reference`, `delta`, `preferred` and
        `framing_diff`. Only one page of a PDF is measured: the first in `pages`.
        """
        app = ctx.request_context.lifespan_context
        target_subject = target_subject if target_subject.strip() else ""
        with get_images(src, first_page(pages)) as images:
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
            with get_images(compare_with, pages=[1]) as ref_images:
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
