"""Loading images from a path or URL, including multi-page PDFs.

Every tool takes its input through `get_images`, so this is the one place that knows a
PDF becomes one image per page and that a URL needs a descriptive User-Agent. Which sources
may be opened at all (URLs and network shares are off by default) is `access`.
"""

import importlib.metadata
import logging
import math
import os
import threading
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, closing, contextmanager
from io import BytesIO
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray
from PIL import Image as image_module
from PIL import ImageOps, UnidentifiedImageError
from PIL.Image import Image
from PIL.Image import open as open_image
from pypdfium2 import PdfDocument, PdfiumError

from fusion_vision_mcp import access
from fusion_vision_mcp.constants import REGION_MIN_SIDE, REGION_PAD

logger = logging.getLogger(__name__)

SERVER_NAME: Final[str] = "FusionVisionMCP"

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
    if not all(map(math.isfinite, (x1, y1, x2, y2))):
        raise ValueError(f"region must be four finite numbers, got {list(region)}")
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

#: The only decoders a file may reach. Pillow can open over 40 formats, chosen by content and not by extension, and its
#: rarer ones are where most of its memory bugs have been. JPEG's decoder also reads MPO, the multi-picture JPEG many
#: phones write; do not add "MPO", which has no decoder of its own and makes Pillow raise KeyError.
IMAGE_FORMATS: Final[tuple[str, ...]] = ("PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF", "AVIF", "ICO")

#: Most pixels one PDF may render to in a call, over the pages asked for (the owner's choice, 2026-12-24: about 1,000
#: Letter pages, ~1.5 GB). Page *count* is not limited. A 300-byte PDF can declare a page of any size, so this is
#: checked before anything is rendered.
MAX_PDF_PIXELS: Final[int] = 500_000_000

#: PDFium is not thread-safe, not even across two documents, and the MCP SDK runs each tool call in a worker thread.
#: Every PDFium call, closing included, happens under this lock.
_PDFIUM_LOCK = threading.Lock()

#: TIFF `NewSubfileType` bits for a frame that is not a page: a reduced-size copy (1) or a transparency mask (4).
_TIFF_SUBFILE_TYPE: Final[int] = 254
_TIFF_NOT_A_PAGE: Final[int] = 1 | 4

_EXIF_ORIENTATION: Final[int] = 0x0112
_EXIF_SOFTWARE: Final[int] = 0x0131

#: Transparent images go on white, as a browser shows them, unless what borders the transparency is itself nearly
#: white (median luminance above this): white lettering would vanish, so it goes on black. Not when a real share of
#: that border is near black too (a table of light cells with black text beside them): the text would vanish instead.
_LIGHT_EDGE_LUMINANCE: Final[int] = 200
_DARK_EDGE_LUMINANCE: Final[int] = 40
_DARK_EDGE_SHARE: Final[float] = 0.2

#: `Image.info` keys a page of a PDF or TIFF carries: its 1-based page number and the file's page count.
PAGE_NUMBER_KEY: Final[str] = "fusion_vision_page_number"
PAGE_COUNT_KEY: Final[str] = "fusion_vision_page_count"


def page_scope(image: Image, prefix: str = "") -> dict[str, int]:
    """`{<prefix>page: n, <prefix>page_count: N}` for a page of a file with more than one page, else `{}`: a tool that
    uses one page of its input says which (Output_And_Ingestion_Plan step 3); single images stay unchanged."""
    count = image.info.get(PAGE_COUNT_KEY)
    if not isinstance(count, int) or count <= 1:
        return {}
    return {f"{prefix}page": int(image.info[PAGE_NUMBER_KEY]), f"{prefix}page_count": count}


def first_page(pages: Sequence[int] | None) -> Sequence[int]:
    """`pages` for a tool that uses one page: the first one asked for (page 1 by default), so the rest of a long PDF is
    never rendered. An empty list stays empty, for `get_images` to refuse."""
    return [1] if pages is None else pages[:1]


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


def _check_pdf_pixels(doc: PdfDocument, indices: Sequence[int], src: object) -> None:
    """Refuse a PDF whose pages would render to more than `MAX_PDF_PIXELS`, from their declared sizes."""
    total = 0
    for i in indices:
        width, height = doc.get_page_size(i)
        if not (math.isfinite(width) and math.isfinite(height)):
            raise ValueError(f"Page {i + 1} of {src} has no usable size.")
        total += math.ceil(width) * math.ceil(height)
        if total > MAX_PDF_PIXELS:
            raise ValueError(
                f"{src} is too large to open at once: the pages asked for come to more than "
                f"{MAX_PDF_PIXELS // 1_000_000} million pixels (reached at page {i + 1}). Use `pages` to ask for fewer."
            )


def _open_image(source: BytesIO | Path, src: object) -> Image:
    """Open an image in one of `IMAGE_FORMATS`; Pillow itself refuses one of over twice its `MAX_IMAGE_PIXELS`."""
    try:
        return open_image(source, formats=IMAGE_FORMATS)
    except UnidentifiedImageError as exc:
        raise ValueError(
            f"{src} is not a file this server can read. It opens PNG, JPEG, WebP, GIF, BMP, TIFF, AVIF and ICO images, "
            "and PDFs. Convert other formats first; a file of one of these types may be damaged."
        ) from exc
    except image_module.DecompressionBombError as exc:
        raise _too_large(src) from exc


def _too_large(src: object) -> ValueError:
    limit = 2 * (image_module.MAX_IMAGE_PIXELS or 0) // 1_000_000
    return ValueError(f"{src} is too large: one image may have at most {limit} million pixels.")


def _orientation(image: Image) -> int:
    try:
        return int(image.getexif().get(_EXIF_ORIENTATION, 1))
    except Exception as exc:  # noqa: BLE001 - a malformed tag must never fail the tool
        logger.debug(f"Could not read the orientation tag: {exc}")
        return 1


def _backdrop(rgba: NDArray[np.uint8]) -> int:
    """255 or 0: the grey to put a transparent image on (see `_LIGHT_EDGE_LUMINANCE`)."""
    solid = rgba[..., 3] >= 128
    clear = np.pad(~solid, 1)  # the frame's own edge is not transparency
    edge = solid & (clear[:-2, 1:-1] | clear[2:, 1:-1] | clear[1:-1, :-2] | clear[1:-1, 2:])
    pixels = rgba[edge if edge.any() else rgba[..., 3] > 0][:, :3]
    if not len(pixels):
        return 255
    luminance = pixels @ np.array([0.299, 0.587, 0.114])
    light = float(np.median(luminance)) > _LIGHT_EDGE_LUMINANCE
    return 0 if light and float(np.mean(luminance < _DARK_EDGE_LUMINANCE)) < _DARK_EDGE_SHARE else 255


def _as_seen(image: Image) -> Image:
    """`image` as a person sees it, so that every tool's `convert("RGB")` is faithful: turned upright by its EXIF
    orientation, transparency flattened, and more than 8 bits per channel scaled to 8 (not clipped to white).

    An upright, opaque, 8-bit image is returned untouched. `Image.info` is kept: `forensics` reads it.
    """
    if image.format == "TIFF" and isinstance(software := image.getexif().get(_EXIF_SOFTWARE), str):
        image.info["Software"] = software  # a TIFF's tags do not survive the conversions below
    image.load()
    if _orientation(image) in range(2, 9):
        image = ImageOps.exif_transpose(image)

    if image.mode in ("RGBA", "RGBa", "LA", "La", "PA") or "transparency" in image.info:
        info = {k: v for k, v in image.info.items() if k != "transparency"}
        rgba = image.convert("RGBA")
        if np.asarray(rgba)[..., 3].min() < 255:
            grey = _backdrop(np.asarray(rgba))
            flat = image_module.new("RGBA", rgba.size, (grey, grey, grey, 255))
            flat.alpha_composite(rgba)
            image = flat.convert("RGB")
            image.info = info
    elif image.mode.startswith("I;16"):
        info = image.info
        image = image_module.fromarray((np.asarray(image) >> 8).astype(np.uint8))
        image.info = info
    elif image.mode in ("I", "F"):
        # No fixed range, so the image's own: its darkest value becomes black and its brightest white.
        info, values = image.info, np.nan_to_num(np.asarray(image, dtype=np.float64), posinf=0.0, neginf=0.0)
        low, span = float(values.min()), float(np.ptp(values))
        scaled = (values - low) * (255.0 / span) if span > 0 else np.clip(values, 0, 255)
        image = image_module.fromarray(scaled.astype(np.uint8))
        image.info = info
    return image


def _tiff_pages(image: Image, pages: Sequence[int] | None, src: object) -> list[Image]:
    """The pages of a TIFF with several, chosen and limited as a PDF's are."""
    frames: list[tuple[int, int]] = []
    for i in range(getattr(image, "n_frames", 1)):
        image.seek(i)
        width, height = image.size
        kind = image.tag_v2.get(_TIFF_SUBFILE_TYPE, 0)  # type: ignore[attr-defined]
        if i == 0 or not (isinstance(kind, int) and kind & _TIFF_NOT_A_PAGE):
            frames.append((i, width * height))
    indices = _page_indices(pages, len(frames), src)
    if any(frames[i][1] > 2 * (image_module.MAX_IMAGE_PIXELS or MAX_PDF_PIXELS) for i in indices):
        raise _too_large(src)
    if sum(frames[i][1] for i in indices) > MAX_PDF_PIXELS:
        raise ValueError(
            f"{src} is too large to open at once: the pages asked for come to more than "
            f"{MAX_PDF_PIXELS // 1_000_000} million pixels. Use `pages` to ask for fewer."
        )
    out = []
    for i in indices:
        image.seek(frames[i][0])
        page = _as_seen(image).copy()
        if len(frames) > 1:
            page.info[PAGE_NUMBER_KEY], page.info[PAGE_COUNT_KEY] = i + 1, len(frames)
        out.append(page)
    return out


@contextmanager
def _image_pages(source: BytesIO | Path, pages: Sequence[int] | None, src: object) -> Iterator[list[Image]]:
    with _open_image(source, src) as image:
        if image.format == "TIFF" and getattr(image, "n_frames", 1) > 1:
            yield _tiff_pages(image, pages, src)
        else:
            _page_indices(pages, 1, src)
            yield [_as_seen(image)]


def _render_pdf(source: bytes | Path, pages: Sequence[int] | None, src: object) -> list[Image]:
    images = []
    with _PDFIUM_LOCK:
        try:
            document = PdfDocument(source)
        except PdfiumError as exc:
            raise ValueError(f"{src} could not be opened as a PDF; it may be damaged or need a password.") from exc
        with closing(document) as doc:
            try:
                count = len(doc)
                indices = _page_indices(pages, count, src)
                _check_pdf_pixels(doc, indices, src)
                for i in indices:
                    # Closed here, not by the garbage collector, which would call PDFium outside the lock. The copy is
                    # because the image can share the bitmap's memory.
                    with closing(doc[i]) as page, closing(page.render()) as bitmap:
                        image = bitmap.to_pil().copy()
                    image.info[PAGE_NUMBER_KEY], image.info[PAGE_COUNT_KEY] = i + 1, count
                    images.append(image)
            except PdfiumError as exc:
                raise ValueError(f"{src} has a page that could not be read; the PDF may be damaged.") from exc
    return images


@contextmanager
def _pdf_pages(source: bytes | Path, pages: Sequence[int] | None, src: object) -> Iterator[list[Image]]:
    with ExitStack() as stack:
        yield [stack.enter_context(image) for image in _render_pdf(source, pages, src)]


@contextmanager
def get_images(src: os.PathLike[str] | str, pages: Sequence[int] | None = None) -> Iterator[list[Image]]:
    """Opens and returns a list of images from a file path or URL.

    A PDF (by extension, Content-Type or its `%PDF-` signature) becomes one image per page; `pages` (1-based) renders
    only those pages, in the order given. So does a TIFF with several pages. Any other image is one page, so `pages` may
    only be `[1]` there. Images come as a person sees them (`_as_seen`), so boxes are in the upright image's pixels.

    Raises `access.AccessDenied` for a URL or network share the server was not started to allow, and `ValueError` for a
    format outside `IMAGE_FORMATS` or an input over the pixel limits.
    """
    if isinstance(src, str) and access.is_url(src):
        body, media_type = access.download(src, _USER_AGENT, MAX_DOWNLOAD_BYTES)
        if media_type == "application/pdf" or body.startswith(_PDF_MAGIC):
            with _pdf_pages(body, pages, src) as images:
                yield images
        else:
            with _image_pages(BytesIO(body), pages, src) as images:
                yield images

    else:
        access.check_path(src)
        path = Path(src)
        if _is_pdf_file(path):
            with _pdf_pages(path, pages, src) as images:
                yield images
        else:
            with _image_pages(path, pages, src) as images:
                yield images
