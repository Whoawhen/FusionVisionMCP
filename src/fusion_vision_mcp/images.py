"""Loading images from a path or URL, including multi-page PDFs.

Every tool takes its input through `get_images`, so this is the one place that knows a
PDF becomes one image per page and that a URL needs a descriptive User-Agent.
"""

import importlib.metadata
import os
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, closing, contextmanager
from io import BytesIO
from pathlib import Path
from typing import Final

import requests
from PIL.Image import Image
from PIL.Image import open as open_image
from pypdfium2 import PdfDocument

from fusion_vision_mcp.constants import REGION_MIN_SIDE, REGION_PAD

SERVER_NAME: Final[str] = "FusionVisionMCP"

#: (connect, read) seconds for outbound image/PDF fetches. Without a timeout a hung
#: host blocks the serving thread indefinitely and the MCP client sees a dead server.
_HTTP_TIMEOUT: Final[tuple[float, float]] = (5.0, 30.0)

#: `requests`' default User-Agent identifies the library, not a specific client, and
#: some hosts reject it outright as an anti-scraping measure -- confirmed live against
#: Wikimedia, which 403s the default UA but accepts a descriptive one.
_USER_AGENT: Final[str] = (
    f"{SERVER_NAME}/{importlib.metadata.version('fusion-vision-mcp')} (+https://github.com/Whoawhen/FusionVisionMCP)"
)


def crop_region(image: Image, region: Sequence[float]) -> Image:
    """The part of `image` inside `region` ([x1, y1, x2, y2] pixels), widened as VisionBench gate R measured it.

    Each side moves out by `REGION_PAD` of the box's size, a side shorter than `REGION_MIN_SIDE` grows to it, and the
    result is clipped to the image (`region_box` gives that box).
    """
    return image.convert("RGB").crop(region_box(image, region))


def region_box(image: Image, region: Sequence[float]) -> tuple[int, int, int, int]:
    """The box `crop_region` crops: `region` widened by `REGION_PAD`, at least `REGION_MIN_SIDE`, clipped."""
    if len(region) != 4:
        raise ValueError(f"region must be [x1, y1, x2, y2] in pixels, got {list(region)}")
    x1, y1, x2, y2 = (float(v) for v in region)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"region needs x2 > x1 and y2 > y1, got {list(region)}")
    pw, ph = (x2 - x1) * REGION_PAD, (y2 - y1) * REGION_PAD
    x1, x2, y1, y2 = x1 - pw, x2 + pw, y1 - ph, y2 + ph
    if x2 - x1 < REGION_MIN_SIDE:
        cx = (x1 + x2) / 2
        x1, x2 = cx - REGION_MIN_SIDE / 2, cx + REGION_MIN_SIDE / 2
    if y2 - y1 < REGION_MIN_SIDE:
        cy = (y1 + y2) / 2
        y1, y2 = cy - REGION_MIN_SIDE / 2, cy + REGION_MIN_SIDE / 2
    box = (max(0, round(x1)), max(0, round(y1)), min(image.width, round(x2)), min(image.height, round(y2)))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"region {list(region)} lies outside the {image.width}x{image.height} image")
    return box


#: Largest body a URL may return. The body is read into memory before any page is rendered, so an unbounded
#: download could exhaust RAM before the memory manager is ever consulted.
MAX_DOWNLOAD_BYTES: Final[int] = 100 * 1024 * 1024

_PDF_MAGIC: Final[bytes] = b"%PDF-"

#: `Image.info` keys a rendered PDF page carries: its 1-based page number and the PDF's page count.
PAGE_NUMBER_KEY: Final[str] = "fusion_vision_page_number"
PAGE_COUNT_KEY: Final[str] = "fusion_vision_page_count"


def page_scope(image: Image, prefix: str = "") -> dict[str, int]:
    """`{<prefix>page: n, <prefix>page_count: N}` for a page of a PDF with more than one page, else `{}`: a tool that
    uses one page of its input says which (Output_And_Ingestion_Plan step 3); single images stay unchanged."""
    count = image.info.get(PAGE_COUNT_KEY)
    if not isinstance(count, int) or count <= 1:
        return {}
    return {f"{prefix}page": int(image.info[PAGE_NUMBER_KEY]), f"{prefix}page_count": count}


def _download(src: str) -> tuple[bytes, str]:
    """GET `src` with the server's User-Agent and timeouts; return (body, media type), stopping at the size cap."""
    with requests.get(src, headers={"User-Agent": _USER_AGENT}, timeout=_HTTP_TIMEOUT, stream=True) as res:
        res.raise_for_status()
        media_type = (res.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        body = bytearray()
        for chunk in res.iter_content(chunk_size=1 << 16):
            body += chunk
            if len(body) > MAX_DOWNLOAD_BYTES:
                raise ValueError(f"{src} is larger than {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB; download stopped.")
    return bytes(body), media_type


def _is_pdf_file(path: Path) -> bool:
    if path.suffix.lower() == ".pdf":
        return True
    try:
        with path.open("rb") as f:
            return f.read(len(_PDF_MAGIC)) == _PDF_MAGIC
    except OSError:
        return False


def _page_indices(pages: Sequence[int] | None, page_count: int, src: object) -> list[int]:
    """0-based indices for 1-based `pages` (every page when None), in the order asked, validated."""
    if pages is None:
        return list(range(page_count))
    if not pages:
        raise ValueError("`pages` is empty; omit it to process every page.")
    bad = [p for p in pages if isinstance(p, bool) or not isinstance(p, int) or not 1 <= p <= page_count]
    if bad:
        noun = "page" if page_count == 1 else "pages"
        raise ValueError(f"`pages` {bad} out of range: {src} has {page_count} {noun} (numbered from 1).")
    return [p - 1 for p in pages]


@contextmanager
def _pdf_pages(source: bytes | Path, pages: Sequence[int] | None, src: object) -> Iterator[list[Image]]:
    with ExitStack() as stack:
        images = []
        with closing(PdfDocument(source)) as doc:
            count = len(doc)
            for i in _page_indices(pages, count, src):
                image = stack.enter_context(doc[i].render().to_pil())
                image.info[PAGE_NUMBER_KEY], image.info[PAGE_COUNT_KEY] = i + 1, count
                images.append(image)
        yield images


@contextmanager
def get_images(src: os.PathLike[str] | str, pages: Sequence[int] | None = None) -> Iterator[list[Image]]:
    """Opens and returns a list of images from a file path or URL.

    A PDF (by extension, Content-Type or its `%PDF-` signature) becomes one image per page; `pages` (1-based) renders
    only those pages, in the order given. Any other image is one page, so `pages` may only be `[1]` there.
    """
    if isinstance(src, str) and src.startswith(("http://", "https://")):
        body, media_type = _download(src)
        if media_type == "application/pdf" or body.startswith(_PDF_MAGIC):
            with _pdf_pages(body, pages, src) as images:
                yield images
        else:
            _page_indices(pages, 1, src)
            with open_image(BytesIO(body)) as image:
                yield [image]

    else:
        path = Path(src)
        if _is_pdf_file(path):
            with _pdf_pages(path, pages, src) as images:
                yield images
        else:
            _page_indices(pages, 1, src)
            with open_image(path) as image:
                yield [image]
