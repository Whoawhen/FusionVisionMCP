"""Text tools: `ocr`, `caption` and the raw `process` escape hatch.

Split out of `server()`, which held all eleven tool definitions inline. Each module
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
from fusion_vision_mcp.params import CustomPrompt, ImagePath, Pages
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
    @mcp.tool()
    def ocr(
        ctx: Context[AppContext],
        src: ImagePath,
        detail: Annotated[
            bool,
            Field(
                description=(
                    "When true, return verbatim text *and* the bounding box and confidence score "
                    "for each text span. Each page becomes a dict with `text_regions` "
                    "({text, confidence, box, source}[], box=[x1,y1,x2,y2] in page coordinates; source is "
                    "'ocr', 'ocr_sharpened' or 'lfm', the reading that found it, and an 'lfm' line has no box), the "
                    "joined `text`, `image_size`, and `rotated_degrees` (90 or 270) when a sideways page was read "
                    "turned. Use this when you need to know *where* a phrase is. Spans below "
                    "0.75 confidence are already dropped, so this is not a gibberish detector -- use "
                    "query_image(structured_analysis=true) for that."
                )
            ),
        ] = False,
        lfm_read: Annotated[
            bool,
            Field(
                description=(
                    "Default true: on a page where text was read, LFM2.5-VL-3B also transcribes the page and lines it "
                    'reads that the OCR missed are appended at the end (no box or confidence; `source` "lfm" '
                    "with detail=true). It recovers blurred and hard text (real-blur key phrases 51.9% -> 62.2%, "
                    "TextVQA photos 57.4% -> 68.5%) for about 5 s more per page with text. A page read empty is not "
                    "sent, so a text-free image stays empty. Set false for the faster PP-OCRv6-only reading, or when "
                    "every line must carry a box."
                )
            ),
        ] = True,
        tables: Annotated[
            bool | Literal["aggressive"],
            Field(
                description=(
                    "Opt-in. true: also return the page's tables, but only where two independent readers (img2table, "
                    "Table Transformer) agree on the same rows x columns. Each page becomes a dict with `text`, "
                    "`image_size`, `tables` ({bbox, rows, cols, cells: [[text]], cell_boxes, markdown}[], pixels) "
                    "and `tables_note` (plus detail=true's fields). A returned table was right (shape and 90% of "
                    "cells exact) 59 of 59 times on a fresh round of rendered screens and PDFs, 5 of 6 times on "
                    "real images, and none came back on 110 pages without a table. But it found only 12% of real "
                    "tables, mostly fully ruled ones, never a partly ruled one: an empty `tables` does not mean no "
                    "table. About 0.3 s a page, plus one more OCR read on a page where a table is returned. "
                    '"aggressive": for when the text reads like a table and true found none. IBM\'s Heron layout '
                    "model finds the tables and Table Transformer reads their rows and columns: it found 63% of real "
                    "tables on a fresh round, but only 52% of the ones it returned were right (98% on rendered "
                    "pages), and it returned a table on 1 of 108 pages without one. Check its cells against the "
                    "text before relying on them. About 0.3 s a page plus the OCR read."
                )
            ),
        ] = False,
        pages: Pages = None,
    ) -> list[Any]:
        """Read the text in an image or PDF verbatim.

        On clean screens and documents 97% of lines come back exactly, and on real photos about 76%. An image
        with no text returns nothing, which is correct. A missing line does not mean no text is there: small or
        blurred text is dropped (62% of key phrases on blurred photos), and handwriting is not read.

        Uses PaddleOCR's PP-OCRv6 English models. Reads documents, tables and
        forms closely (prices, quantities and punctuation included) and handles
        scene text in photos -- on 200 TextVQA photos, the answer's text appeared
        in its output for 58.5% of images. Small, angled or distant text in a busy
        photo is still the weak spot. A page sent sideways is read turned upright. Servers started with other
        `--ocr-languages` PP-OCRv6 covers (most Latin-script languages, Chinese, Japanese) read with it, without
        the second readings below (83.7% of lines vs EasyOCR's 61.2% on 44 non-English pages); any other language
        (Korean, Cyrillic, Greek, ...) switches to EasyOCR.

        Every page is also read a second time sharpened, and lines only that reading finds are appended after the
        rest (top to bottom), which recovers some text from blurred photos: on 89 really blurred images key phrases
        found went 47.9% -> 51.9% (motion blur +9, defocus +4; heavily blurred text is still not read), with sharp
        pages a little better and text-free photos still empty. It costs about 1.4 s per page.

        Then, on a page where any text was read, LFM2.5-VL-3B transcribes the page too, and lines it reads that the
        OCR missed are appended after the rest (`lfm_read`, default on). That reading uses language context, so it
        recovers words too blurred for PP-OCRv6: real-blur key phrases 51.9% -> 62.2% (heavy blur +8), TextVQA
        photos 57.4% -> 68.5%, sharp pages slightly better, text-free images still empty; about 5 s more per page
        with text. A line counts as already read only when its words appear in a row in the OCR's
        reading, and short lines (two characters, or a lone number such as a jersey or room number) are kept: on 154
        fresh TextVQA questions the answer appeared 73.4% -> 78.6% of the time (8 gained, none lost), at the cost of
        about 0.4 more lines a page and occasional exact repeats of an added line. Those lines have no box and are a
        model's reading, so for one that matters, check it with `caption(region=...)` or `query_image`.

        This is the right tool for *any* text in an image: dense printed text
        and stylized, logo or low-contrast text alike. `query_image` paraphrases
        rather than transcribing, so it is not a substitute.

        A page laid out in side-by-side columns (a form, meeting notes, a
        resume) is detected automatically: each column is OCR'd separately and
        joined in reading order, so fields from different columns don't get
        interleaved.

        An image with no text returns an empty result, and that is the correct
        answer rather than a failure -- do not re-ask a captioning or VQA model
        to produce text for it, which is how invented text gets into a payload.
        On a busy photo, though, an empty or partial result can also mean small
        text was missed, so treat it as weaker evidence there than on a document.

        Text read with less than 0.75 confidence is dropped rather than returned,
        so a line the model cannot read comes back missing, not garbled: on a
        small-text test paragraph the last line is omitted while the two above it
        are verbatim. Set `detail=true` for per-span boxes and confidence scores.

        Characters the reader returns where the page shows plain ones are written as the plain ones: "℃" as "°C",
        full-width letters, digits and punctuation as ASCII, ligatures ("ﬁ") as letters. Superscripts, subscripts,
        fractions, ordinals and "™" are kept as read. On a fresh round of rendered tables this made 9 more of 93 right
        and lost none; key phrases on 249 pages were unchanged.
        """
        app = ctx.request_context.lifespan_context
        with get_images(src, pages) as images:
            read = ocr_pages(app, images, lfm_read=lfm_read, ascii_map=True)
            if not tables:
                return read if detail else [page["text"] for page in read]
            out = []
            for image, page in zip(images, read, strict=True):
                base = page if detail else {"text": page["text"], "image_size": page["image_size"]}
                mode = "aggressive" if tables == "aggressive" else "agree"
                out.append({**base, **read_tables(app, image, mode, ascii_map=True)})
            return out

    @mcp.tool()
    def caption(
        ctx: Context[AppContext],
        src: ImagePath,
        verify_text: Annotated[
            bool,
            Field(
                description=(
                    "When true, also return, alongside the caption, the verbatim text spans the `ocr` "
                    "engine read, the reading the `Visible text:` line is built from (`text_regions`: "
                    "{text, box}[]), "
                    "a `corrections` list of the close misses it fixed, and a `caption_corrected` "
                    "copy with each verbatim OCR span substituted in. The caption head paraphrases "
                    "text and misspells names/brands (it rendered this project's own 'FusionVisionMCP' "
                    "logo as 'FusionVisionMP'); the OCR engine transcribes verbatim, so any text the "
                    "caption quotes can be confirmed against `text_regions` and the corrected caption "
                    "used directly. Default false keeps the original list[str] return shape; true "
                    "returns one dict per page ({caption, text_regions, corrections, caption_corrected, "
                    "caption_text_warning, text_consensus, text_matches}): `text_consensus` is the "
                    "quote that differs from the OCR when one does (else the first match), and "
                    "`text_matches` lists every quote matched to a span, each {caption, ocr, "
                    "agreeing_sources}."
                )
            ),
        ] = False,
        deep: Annotated[
            bool,
            Field(
                description=(
                    "When true, ask the same model (LFM2.5-VL-3B) for a longer, fuller description, in "
                    "bf16 with up to 4 tiles: about 3x slower (~35s vs ~11s per image for the caption itself "
                    "on CPU) and about 50% longer (142 vs 94 words). It adds detail rather than accuracy per "
                    "word: key facts 74.8% vs 71.0% for the default on 280 held-out images, but no better "
                    "when both are cut to the same length (-1.3), and it names absent objects more often "
                    "(COCO: 16.5% of the objects it names, against about 11-12% for the default). Use it when the default caption is too thin for what you need; "
                    "for one detail, `region` or `query_image` is cheaper. The return shape is unchanged, "
                    "and `verify_text` still applies."
                )
            ),
        ] = False,
        verify_objects: Annotated[
            bool,
            Field(
                description=(
                    "When true, check each COCO object type the prose names (person, car, dog, cup, ...) with "
                    "SAM 3 and return `verified_objects` (boxed) and `unverified_objects` (nothing boxed) beside "
                    "the unchanged caption. On fresh photos an unverified object was invented 92.7% of the time "
                    "against 6.7% for a verified one; it flags about half of invented objects and 0.5% of real "
                    "ones, so an empty unverified list is not proof. Other nouns are not checked "
                    "(`objects_checked` lists what was). Photos only: on a flat image (clip art, chart, "
                    "screenshot) nothing is checked and `verify_objects_note` says so. About 7 s per image. "
                    "Each verified object's top SAM 3 box comes in `verified_object_boxes` (with `image_size`), "
                    "in the page's pixels. "
                    "Returns one dict per page, with `verify_text`'s fields too when both are set."
                )
            ),
        ] = False,
        read_text: Annotated[
            bool,
            Field(
                description=(
                    "When true (the default), also read the image with the `ocr` engine and end the "
                    'caption with `Visible text: "..."`: the verbatim text in reading order, lines '
                    "separated by ' / ', repeats and single characters dropped, at most 400 words; a "
                    "longer text says how many words were left out (`ocr` returns them all). The "
                    "captioners cannot read app and game "
                    "titles, document headings or labels; this gives them to the caption. An image "
                    "with no text gets no line, so its caption is unchanged. Adds about 1-2s per image. "
                    "Set false for the bare caption."
                )
            ),
        ] = True,
        image_type: Annotated[
            bool,
            Field(
                description=(
                    "When true (the default), start the caption with `Image type: <x>.`, CLIP's pick of "
                    "what kind of image it is among 24 types (photograph, screenshot of a website / mobile app / "
                    "desktop application, video game screenshot, chart or graph, scanned document, oil painting, "
                    "3D render, ...). Took key facts named from 64.6% to 67.0% on 194 fresh images (game UI +10, "
                    "app and web screenshots +6), adding ~0.35 s. It is a best guess, not a fact: it agreed with "
                    "the image's labelled kind about 7 times in 10, and it has no 'AI-generated' type. With `deep` "
                    "it took key facts from 69.6% to 71.3% on the same 194 images. Not added with `region` (not "
                    "measured there). Set false to leave it out."
                )
            ),
        ] = True,
        region: Annotated[
            list[float] | None,
            Field(
                description=(
                    "Optional [x1, y1, x2, y2] in the image's pixels: caption only that part, so it gets the "
                    "captioner's whole input resolution (the default caption sees about 512 px, so small text "
                    "and HUD detail on a large screenshot are a few pixels). The box is widened by 15% on each "
                    "side, to at least 32 px, and clipped to the image. Pointed at the part a question is about, "
                    "the caption named the answer 80% of the time against 68% for the whole image (528 "
                    "questions, measured with Florence-2 as the captioner). The caption then describes the "
                    "region, not the image; applies to every page of a PDF."
                )
            ),
        ] = None,
        structured: Annotated[
            bool,
            Field(
                description=(
                    "When true, return one dict per page instead of a string: `caption` (the same text), "
                    "`caption_model` (which captioner wrote the prose, e.g. a fallback), `image_type_detail` "
                    "{label, probability} (CLIP's pick and its probability over the 24 types; a best guess), "
                    "`visible_text_info` {words_shown, words_omitted} when there is a text line, and with "
                    "`region` the `crop_box` actually captioned (after widening and clipping) and `image_size`. "
                    "`verify_text` / `verify_objects` results carry these fields too. Adds no model call."
                )
            ),
        ] = False,
        pages: Pages = None,
    ) -> list[Any]:
        """Describe what an image shows, as one detailed prose caption.

        Names 73% of key facts on held-out images, and quotes `ocr`'s reading as `Visible text: "..."`, which
        you can rely on. The prose itself does not transcribe text, about 1 in 8 of the objects it names isn't
        there (COCO), and the `Image type` line is a best guess (right about 7 times in 10).

        The default choice for "what is this a picture of". Returns a single
        paragraph covering the scene as a whole, with no coordinates.

        The caption comes from LFM2.5-VL-3B (Liquid AI) on ONNX Runtime, asked
        to describe only what is clearly visible. On 280 held-out mixed images
        (photos, art, screenshots, documents, charts, game UI, signs,
        illustrations, AI images), with the text line, it named 71.0% of the
        labelled key facts against 64.8% for Florence-2-large (+9.1 at equal
        length), ahead or level on every kind, and it names absent objects less
        often (COCO: 12.4% of the objects it names vs 13.3%). It takes about
        11 s for the caption on CPU, ~14 s with the text line. A server
        started with `--caption-model florence2` uses Florence-2 instead, as
        does any server that cannot load the ONNX model.

        Set `deep=true` when the default caption is too thin for what you need:
        the same model, longer and fuller (142 vs 94 words), at ~35 s. It names
        more key facts (74.8% vs 71.0%) because it says more, not because it is
        sharper per word (-1.3 at equal length), and it names absent objects
        more often (COCO: 16.5% of the objects it names, against about
        11-12% for the default).

        By default the caption also starts with `Image type: <x>.` (`image_type`),
        CLIP's pick among 24 kinds of image (photograph, website / mobile app /
        desktop screenshot, video game screenshot, chart, scanned document, oil
        painting, 3D render, ...). On 194 fresh images it took key facts named
        from 64.6% to 67.0% (game UI +10, app and web screenshots +6; 71.3% to
        73.2% on the 280 held-out images) for ~0.35 s. Treat it as a best guess:
        it matched the image's labelled kind about 7 times in 10. `deep` gets it
        too (69.6% to 71.3% on the 194, game UI +14); a `region` does not.

        By default the caption ends with `Visible text: "..."`, the `ocr`
        engine's verbatim reading of any text in the image (`read_text`). On
        the same 280 images that took the default caption from 53.3% to 60.9%
        of key facts and the deep caption from 61.5% to 66.3%, mostly app and
        game titles, document headings and labels the captioners cannot read;
        no image scored worse, and a text-free image gets no line at all. The
        quoted line is the reliable text; the prose before it is not. It holds
        up to 400 words, skips repeated and single-character lines, and when it
        is cut says how many words it left out (call `ocr` for all of them): on
        150 text-heavy screenshots, documents, charts, game UI and signs that
        took key facts named from 48.1% to 60.0% at 160 words against the earlier
        80-word line (deep 54.3% to 63.0%), with no image worse, and 400 words
        took the default caption from 62.5% to 67.8% against 160 (2026-10-24).
        Most lines are far shorter: about 117 words on a text-heavy page.

        Reach for a different tool when the question is narrower: `query_image`
        to ask something specific about the image, `dense_region_caption` to get
        a separate caption and box for each thing in it, and `ocr` to transcribe
        text rather than describe it. Returns one caption per page for a PDF.

        Do not trust any text the prose quotes back. A caption that mentions a name,
        brand or label is describing it, not transcribing it, and captioners
        misspell text that `ocr` reads correctly -- Florence-2 rendered a logo
        reading "FusionVisionMCP" as "FusionVisionMP" mid-caption while `ocr`
        read the same image exactly. When a specific piece of text matters,
        confirm it with `ocr`, which handles stylized and cursive text as well as
        printed text, rather than quoting this.

        Set `verify_text=true` to have this confirmation done for you: the tool
        also returns each verbatim text span the `ocr` engine read (PP-OCRv6,
        the reading the text line comes from, so it adds no model) alongside
        its box, so a name the caption quoted can be checked against
        what was actually read without a second call. It then goes further and
        corrects the close misses: any caption token that is similar to (but
        not identical to) a verbatim OCR span is substituted with the verbatim
        text in a `caption_corrected` copy, and every such change is listed in
        `corrections` (with the quoted-in-caption token, the verbatim OCR text,
        the box and the similarity) so the substitution is auditable. The
        return shape becomes one dict per page
        (`{caption, text_regions, corrections, caption_corrected, ...}`) when this
        is set. The correction is best-effort and only fires for high-similarity
        same-word matches; the raw `corrections` list is always present so a
        caller can audit or reject any change.

        Pass `region=[x1, y1, x2, y2]` to caption one part of the image at full
        resolution, for small text, a HUD element, or the object a question is
        about. Measured on 528 questions about a region (VisionBench gate R):
        the caption of the region named the answer 80.3% of the time against
        67.8% for the whole image, and colours 86% against 69%. `region` is not
        offered on `ocr` or `query_image`: cropping made `ocr` worse (tight
        crops cut words at the edge) and left `query_image` unchanged.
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

    @mcp.tool()
    def process(ctx: Context[AppContext], src: ImagePath, prompt: CustomPrompt, pages: Pages = None) -> list[str]:
        """Run a raw Florence-2 task token against an image (escape hatch).

        `prompt` must be a Florence-2 task token, not an instruction: '<OD>',
        '<REGION_PROPOSAL>', '<OCR_WITH_REGION>' and the like. Passing plain
        English ("describe this image") does not fail — it returns confident
        nonsense, because the model has no such task and decodes the words as
        one anyway.

        Only for task tokens the named tools do not already cover. Prefer
        `caption`, `ocr`, `detect_objects` and `dense_region_caption`: they wrap
        the common tokens, parse the structured output into usable fields, and
        document where each one misleads. This returns raw text either way.
        """
        with get_images(src, pages) as images:
            return ctx.request_context.lifespan_context.florence2.generate(prompt, images)
