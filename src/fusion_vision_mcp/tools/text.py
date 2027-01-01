"""Text tools: `ocr`, `caption` and the raw `process` escape hatch.

Split out of `server()`, which held every tool definition inline. Each module
here exposes `register(mcp)`; `tools.register_all` calls them in the order the tools
should appear to a client.
"""

import logging
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Context, MCPServer
from pydantic import Field

from fusion_vision_mcp.analysis import _norm_boxes, caption_parts_with_regions, caption_with_text, ocr_pages
from fusion_vision_mcp.analysis import verify_objects as verify_objects_check
from fusion_vision_mcp.images import crop_region, get_images, region_box
from fusion_vision_mcp.ocr_fusion import fuse_caption_ocr
from fusion_vision_mcp.params import READ_ONLY, CustomPrompt, ImagePath, Pages
from fusion_vision_mcp.protocols import AppContext
from fusion_vision_mcp.tables import read_tables

logger = logging.getLogger(__name__)


def _boxes_to_page(checked: dict[str, Any], crop_box: list[int], page_size: list[int]) -> None:
    """`verify_objects`' boxes on a `region` crop, moved into the page's pixels (and re-normalised to the page), so they
    share `crop_box`'s and `image_size`'s coordinates and can go straight back into `region`."""
    boxes = checked.get("verified_object_boxes")
    if not boxes:
        return
    dx, dy = crop_box[0], crop_box[1]
    width, height = page_size
    for entry in boxes.values():
        x1, y1, x2, y2 = entry["top_box"]
        entry["top_box"] = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
        entry["top_box_norm"] = _norm_boxes([entry["top_box"]], width, height)[0]
    checked["image_size"] = list(page_size)


def register(mcp: MCPServer) -> None:
    @mcp.tool(annotations=READ_ONLY)
    def ocr(
        ctx: Context[AppContext],
        src: ImagePath,
        detail: Annotated[
            bool,
            Field(
                description=(
                    "When true, return a dict per page instead of a string: `text`, `text_regions` ({text, "
                    "confidence, box, source}[]), `image_size`, and `rotated_degrees` when a sideways page was "
                    "turned. `source` is 'ocr', 'ocr_sharpened', 'ocr_second' or 'lfm'; an 'lfm' line has no box. "
                    "`respells` is the earlier text a sharpened or second line reads differently. Use it to "
                    "learn where a phrase is."
                )
            ),
        ] = False,
        lfm_read: Annotated[
            bool,
            Field(
                description=(
                    "Default true: on a page where text was read, a vision model (LFM2.5-VL-3B) also transcribes "
                    "it, and lines the OCR missed are added at the end. Finds more on blurred pages (key phrases "
                    "54% -> 70%) and photos (61% -> 78%) for about 5 s a page. Set false for speed, or when every "
                    "line must have a box."
                )
            ),
        ] = True,
        tables: Annotated[
            bool | Literal["aggressive"],
            Field(
                description=(
                    "Default false. true: each page becomes a dict with `text`, `image_size`, `tables` ({bbox, "
                    "rows, cols, cells, cell_boxes, markdown}[]) and `tables_note`. It returns a table only where "
                    "two readers agree on its shape: right 59 of 59 times on rendered pages and 5 of 6 on photos "
                    "and scans, but it finds only about 1 real table in 8, so an empty list does not mean no "
                    'table. "aggressive": use when the text reads like a table and true found none. It finds '
                    "about 63% of real tables, but only 52% of those it returns are right (98% on rendered "
                    "pages), so check the cells against the text."
                )
            ),
        ] = False,
        pages: Pages = None,
    ) -> list[Any]:
        """Read the text in an image or PDF verbatim, in reading order. Use this for any text: documents, screenshots, forms,
        signs, logos, stylized lettering. `query_image` paraphrases instead of transcribing.

        How far to trust it: 87% of lines come back exactly on app and web screenshots, 78% on game screens and 70% on real
        documents; on photos it finds the text a question asks about 78% of the time. Text the reader is unsure of is dropped,
        not garbled, so a missing line does not mean no text is there: on blurred photos it finds 70% of key phrases, and
        small or angled text in busy photos can be missed. Handwriting is not read.

        For an image with no text, an empty result is the correct answer (about 1 in 17 returns a stray word or number). Do
        not ask another tool to supply text for it: that is how invented text gets in.

        Returns one string per page. Side-by-side columns are read one column at a time. Lines added by a sharpened reading, a
        second reader and a vision model (`lfm_read`) come at the end, after the page's own text. They can repeat an earlier
        line in another spelling, and either one may be right; only about half of the new words they add are. The vision
        model's lines are its reading rather than a measured span; check one that matters with `caption(region=...)`.

        `detail=true` adds a box and confidence per line. `tables=true` adds tables as cells. About 5-20 s per page. A page where a first
        look finds no text is read again by larger models, so an image without text takes about 7 s.
        """
        app = ctx.request_context.lifespan_context
        with get_images(src, pages) as images:
            read = ocr_pages(app, images, lfm_read=lfm_read, ascii_map=True, second_reader=True)
            if not tables:
                return read if detail else [page["text"] for page in read]
            out = []
            for image, page in zip(images, read, strict=True):
                base = page if detail else {"text": page["text"], "image_size": page["image_size"]}
                mode = "aggressive" if tables == "aggressive" else "agree"
                out.append({**base, **read_tables(app, image, mode, ascii_map=True)})
            return out

    @mcp.tool(annotations=READ_ONLY)
    def caption(
        ctx: Context[AppContext],
        src: ImagePath,
        verify_text: Annotated[
            bool,
            Field(
                description=(
                    "When true, check text quoted in the prose against the `ocr` engine's reading. Returns a dict "
                    "per page: `caption`, `caption_corrected` (near-miss words replaced by the text actually "
                    "read), `corrections` (each change, with its box and similarity), `text_regions` ({text, "
                    "box}[]), `text_matches`, `text_consensus` and `caption_text_warning`."
                )
            ),
        ] = False,
        deep: Annotated[
            bool,
            Field(
                description=(
                    "When true, write a longer, fuller description (about 142 words instead of 94) in about 35 s. "
                    "It names more key facts (75% vs 71%) by saying more, and names more objects that are not "
                    "there (16.5% of those it names, against about 12%). For one detail, `region` or "
                    "`query_image` is cheaper."
                )
            ),
        ] = False,
        verify_objects: Annotated[
            bool,
            Field(
                description=(
                    "When true, look for each common object the prose names (person, car, dog, cup, ...) with a "
                    "detector and return `verified_objects` (with boxes) and `unverified_objects`. On fresh "
                    "photos an unverified object was invented 93% of the time, a verified one 7%. It catches "
                    "about half of invented objects, so an empty unverified list is not proof. Photos only; about "
                    "7 s per image."
                )
            ),
        ] = False,
        read_text: Annotated[
            bool,
            Field(
                description=(
                    'Default true: end the caption with `Visible text: "..."`, the `ocr` engine\'s reading, up to '
                    "400 words, lines separated by ' / '. A longer text says how many words were left out; `ocr` "
                    "returns them all. An image with no text gets no line. Adds 1-2 s."
                )
            ),
        ] = True,
        image_type: Annotated[
            bool,
            Field(
                description=(
                    "Default true: start the caption with `Image type: <x>.`, the best match among 24 kinds "
                    "(photograph, website screenshot, video game screenshot, chart, scanned document, oil "
                    "painting, 3D render, ...). A best guess, right about 7 times in 10; it has no 'AI-generated' "
                    "type. Not added with `region`."
                )
            ),
        ] = True,
        region: Annotated[
            list[float] | None,
            Field(
                description=(
                    "[x1, y1, x2, y2] in pixels: describe only that part, at full resolution. The box is widened "
                    "by 15% on each side and clipped to the image. Without it the captioner sees the image at "
                    "about 512 px, so small text and detail in a large screenshot are lost. On a PDF it applies "
                    "to every page."
                )
            ),
        ] = None,
        structured: Annotated[
            bool,
            Field(
                description=(
                    "When true, return a dict per page instead of a string: `caption`, `caption_model`, "
                    "`image_type_detail` {label, probability}, `visible_text_info` {words_shown, words_omitted} "
                    "when there is text, and with `region` the `crop_box` used and `image_size`. Adds no time."
                )
            ),
        ] = False,
        pages: Pages = None,
    ) -> list[Any]:
        """Describe what an image shows, in one prose paragraph. The default choice for "what is this a picture of?".

        How far to trust it: it names 73% of the key facts in an image. About 1 in 8 objects it names is not there. The
        opening `Image type: <x>.` is a best guess, right about 7 times in 10. The closing `Visible text: "..."` is the `ocr`
        engine's verbatim reading and is reliable; text quoted inside the prose is not, because the captioner misspells names.

        Use another tool when the question is narrower: `query_image` for something specific, `ocr` for the text itself,
        `detect_objects` for where something is, `dense_region_caption` for a caption and box per region.

        Pass `region=[x1, y1, x2, y2]` to describe one part at full resolution: small text, a HUD element, or the object a
        question is about. It named the answer to a question about a region 80% of the time, against 68% for the whole image.

        Returns one string per page. `structured`, `verify_text` and `verify_objects` return a dict per page instead, with
        the same `caption`. About 14 s per image on CPU.
        """
        app = ctx.request_context.lifespan_context
        with get_images(src, pages) as loaded:
            images = [crop_region(page, region) for page in loaded] if region is not None else loaded
            meta: list[dict[str, Any]] = []
            captions, lines, types, regioned = caption_parts_with_regions(
                app,
                images,
                deep=deep,
                image_type=image_type and region is None,
                read_text=read_text,
                regions=verify_text,
                meta=meta,
            )
            # `structured`'s fields (Output_And_Ingestion_Plan step 11), also on the verify modes' dicts.
            if region is not None:
                for record, page in zip(meta, loaded, strict=True):
                    record["crop_box"] = list(region_box(page, region))
                    record["image_size"] = [page.width, page.height]
            extra = meta if (structured or verify_text or verify_objects) else [{} for _ in images]
            checked = (
                [verify_objects_check(app, img, c) for img, c in zip(images, captions, strict=True)]
                if verify_objects
                else [{} for _ in images]
            )
            if region is not None and verify_objects:
                for v, record in zip(checked, meta, strict=True):
                    _boxes_to_page(v, record["crop_box"], record["image_size"])
            if not verify_text:
                if not verify_objects and not structured:
                    return [caption_with_text(c, line, k) for c, line, k in zip(captions, lines, types, strict=True)]
                return [
                    {"caption": caption_with_text(c, line, k), **e, **v}
                    for c, line, k, e, v in zip(captions, lines, types, extra, checked, strict=True)
                ]

            # The `ocr` engine's first reading, the one the text line is built from (Florence-2's
            # <OCR_WITH_REGION> before Wave 1 CAP-1, 2026-12-04).
            results = []
            for caption_text, text_regions, line, kind, e, v in zip(
                captions, regioned, lines, types, extra, checked, strict=True
            ):
                fused = fuse_caption_ocr(caption_text, text_regions)
                for key in ("caption", "caption_corrected"):
                    if isinstance(fused.get(key), str):
                        fused[key] = caption_with_text(fused[key], line, kind)
                results.append(fused | e | v)
            return results

    @mcp.tool(annotations=READ_ONLY)
    def process(ctx: Context[AppContext], src: ImagePath, prompt: CustomPrompt, pages: Pages = None) -> list[str]:
        """Run a raw Florence-2 task token against an image. Only for tasks the other tools do not cover.

        `prompt` must be a Florence-2 task token such as '<OD>' or '<REGION_PROPOSAL>', not an instruction. Plain English does
        not fail: it returns confident nonsense. Prefer `caption`, `ocr`, `detect_objects` and `dense_region_caption`, which
        return usable fields and say how reliable they are. Returns the model's raw text, one string per page.
        """
        with get_images(src, pages) as images:
            return ctx.request_context.lifespan_context.florence2.generate(prompt, images)
