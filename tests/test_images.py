"""`images.get_images`: PDF detection and `pages` (Output_And_Ingestion_Plan step 1).

No model is loaded and no network is used: downloads are faked, PDFs are built with Pillow.
"""

from __future__ import annotations

import struct
import zlib
from contextlib import closing
from io import BytesIO
from math import ceil
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pypdfium2 import PdfDocument, PdfPage

from fusion_vision_mcp import images as images_mod
from fusion_vision_mcp.images import get_images, page_scope

COLOURS = [(200, 30, 30), (30, 160, 50), (30, 90, 210)]


def _pdf_bytes(n: int = 3) -> bytes:
    pages = [Image.new("RGB", (120, 90), c) for c in COLOURS[:n]]
    buf = BytesIO()
    pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:])
    return buf.getvalue()


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (40, 30), (10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def _centre(im: Image.Image) -> tuple[int, ...]:
    return im.convert("RGB").getpixel((im.width // 2, im.height // 2))  # type: ignore[return-value]


def _near(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    return all(abs(x - y) <= 3 for x, y in zip(a, b, strict=True))


@pytest.fixture
def fake_http(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """`access.download` faked: what may be downloaded, and how, is `test_access.py`'s."""
    served: dict[str, Any] = {}

    def fake_download(url: str, user_agent: str, max_bytes: int) -> tuple[bytes, str]:
        served["args"] = (url, user_agent, max_bytes)
        return served["body"], served["media_type"]

    monkeypatch.setattr(images_mod.access, "download", fake_download)
    return served


@pytest.mark.parametrize(
    "media_type",
    ["application/pdf", "application/octet-stream", ""],
)
def test_url_pdf_is_detected_whatever_the_content_type(fake_http: dict[str, Any], media_type: str) -> None:
    fake_http.update(body=_pdf_bytes(), media_type=media_type)
    with get_images("https://example.org/doc") as pages:
        assert len(pages) == 3
        assert [_near(_centre(p), c) for p, c in zip(pages, COLOURS, strict=True)] == [True] * 3
    assert fake_http["args"][1].startswith("FusionVisionMCP/")
    assert fake_http["args"][2] == images_mod.MAX_DOWNLOAD_BYTES


def test_url_image_without_content_type(fake_http: dict[str, Any]) -> None:
    fake_http.update(body=_png_bytes(), media_type="")
    with get_images("https://example.org/pic") as pages:
        assert len(pages) == 1
        assert pages[0].size == (40, 30)


def test_url_pages_selects_and_orders(fake_http: dict[str, Any]) -> None:
    fake_http.update(body=_pdf_bytes(), media_type="application/pdf")
    with get_images("https://example.org/doc.pdf", pages=[3, 1]) as pages:
        assert [_near(_centre(p), c) for p, c in zip(pages, [COLOURS[2], COLOURS[0]], strict=True)] == [True, True]


def test_local_pdf_pages(tmp_path: Path) -> None:
    pdf = tmp_path / "three.pdf"
    pdf.write_bytes(_pdf_bytes())
    with get_images(pdf, pages=[2]) as pages:
        assert len(pages) == 1
        assert _near(_centre(pages[0]), COLOURS[1])
    with get_images(str(pdf)) as pages:
        assert len(pages) == 3


def test_local_pdf_without_pdf_extension_is_detected(tmp_path: Path) -> None:
    pdf = tmp_path / "scan.bin"
    pdf.write_bytes(_pdf_bytes(2))
    with get_images(pdf) as pages:
        assert len(pages) == 2


@pytest.mark.parametrize("pages", [[0], [4], [1, 9], []])
def test_local_pdf_bad_pages(tmp_path: Path, pages: list[int]) -> None:
    pdf = tmp_path / "three.pdf"
    pdf.write_bytes(_pdf_bytes())
    with pytest.raises(ValueError, match="out of range|empty"), get_images(pdf, pages=pages):
        pass


def test_out_of_range_names_the_page_count(tmp_path: Path) -> None:
    pdf = tmp_path / "three.pdf"
    pdf.write_bytes(_pdf_bytes())
    with pytest.raises(ValueError, match="has 3 pages"), get_images(pdf, pages=[5]):
        pass


def test_plain_image_accepts_only_page_one(tmp_path: Path) -> None:
    png = tmp_path / "one.png"
    png.write_bytes(_png_bytes())
    with get_images(png, pages=[1]) as pages:
        assert len(pages) == 1
    with pytest.raises(ValueError, match="has 1 page "), get_images(png, pages=[2]):
        pass


def test_pixels_unchanged_on_existing_fixtures() -> None:
    """The default path renders exactly what pdfium and Pillow give directly (the code before step 1)."""
    here = Path(__file__).parent
    pdf = here / "sample.pdf"
    with closing_doc(pdf) as direct, get_images(pdf) as pages:
        assert len(pages) == len(direct)
        for a, b in zip(pages, direct, strict=True):
            assert a.tobytes() == b.tobytes()
    sample = here / "sample.jpg"
    with Image.open(sample) as direct_img, get_images(sample) as pages:
        assert pages[0].tobytes() == direct_img.tobytes()


class closing_doc:
    def __init__(self, path: Path) -> None:
        self._doc = PdfDocument(path)

    def __enter__(self) -> list[Image.Image]:
        return [page.render().to_pil() for page in self._doc]

    def __exit__(self, *exc: object) -> None:
        self._doc.close()


def test_pdf_pages_carry_their_number_and_the_page_count(tmp_path: Path) -> None:
    pdf = tmp_path / "three.pdf"
    pdf.write_bytes(_pdf_bytes())
    with get_images(pdf, pages=[3, 1]) as pages:
        assert [page_scope(p) for p in pages] == [{"page": 3, "page_count": 3}, {"page": 1, "page_count": 3}]
        assert page_scope(pages[0], "assessed_") == {"assessed_page": 3, "assessed_page_count": 3}


def test_page_scope_is_empty_for_a_single_image_or_one_page_pdf(tmp_path: Path) -> None:
    one = tmp_path / "one.pdf"
    one.write_bytes(_pdf_bytes(1))
    png = tmp_path / "one.png"
    png.write_bytes(_png_bytes())
    with get_images(one) as pdf_pages, get_images(png) as png_pages:
        assert page_scope(pdf_pages[0]) == {}
        assert page_scope(png_pages[0]) == {}


def _saved(fmt: str, size: tuple[int, int] = (40, 32), **options: Any) -> bytes:
    buf = BytesIO()
    Image.radial_gradient("L").resize(size).convert("RGB").save(buf, format=fmt, **options)
    return buf.getvalue()


def _sized_pdf(*sizes: tuple[int, int]) -> bytes:
    """A PDF of blank pages of the given sizes: a few hundred bytes, whatever the sizes say."""
    kids = " ".join(f"{i + 3} 0 R" for i in range(len(sizes)))
    objects = ["<</Type/Catalog/Pages 2 0 R>>", f"<</Type/Pages/Count {len(sizes)}/Kids[{kids}]>>"]
    objects += [f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 {w} {h}]>>" for w, h in sizes]
    body, offsets = b"%PDF-1.4\n", []
    for n, obj in enumerate(objects, 1):
        offsets.append(len(body))
        body += f"{n} 0 obj{obj}endobj\n".encode()
    xref = f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010} 00000 n \n" for o in offsets)
    return body + f"{xref}trailer<</Size {len(objects) + 1}/Root 1 0 R>>\nstartxref\n{len(body)}\n%%EOF".encode()


@pytest.fixture
def no_rendering(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: Any, **__: Any) -> None:
        raise AssertionError("a page was rendered before the size was checked")

    monkeypatch.setattr(PdfPage, "render", fail)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "MPO", "WEBP", "GIF", "BMP", "TIFF", "AVIF", "ICO"])
def test_accepted_formats_open_as_pillow_opens_them(tmp_path: Path, fmt: str) -> None:
    options: dict[str, Any] = {"ICO": {"sizes": [(32, 32)]}}.get(fmt, {})
    if fmt == "MPO":
        options = {"save_all": True, "append_images": [Image.new("RGB", (40, 32), (9, 9, 9))]}
    path = tmp_path / "picture.bin"  # the content decides, not the extension
    path.write_bytes(_saved(fmt, **options))
    with Image.open(path) as direct, get_images(path) as pages:
        assert pages[0].format == direct.format == fmt
        assert pages[0].convert("RGB").tobytes() == direct.convert("RGB").tobytes()


@pytest.mark.parametrize("fmt", ["JPEG2000", "EPS", "TGA", "PPM", "PCX", "SGI", "DDS", "ICNS", "MSP", "XBM", "IM"])
@pytest.mark.parametrize("name", ["picture.png", "picture.img"])
def test_other_formats_are_refused_whatever_the_name(tmp_path: Path, fmt: str, name: str) -> None:
    buf = BytesIO()
    mode = "1" if fmt in {"MSP", "XBM"} else "RGB"
    Image.new(mode, (64, 64)).save(buf, format=fmt)
    path = tmp_path / name
    path.write_bytes(buf.getvalue())
    with Image.open(path) as direct:
        assert direct.format == fmt, "Pillow itself reads it, so the refusal is ours"
    with pytest.raises(ValueError, match="opens PNG, JPEG, WebP"), get_images(path):
        pass


def test_a_downloaded_rare_format_is_refused(fake_http: dict[str, Any]) -> None:
    fake_http.update(body=_saved("JPEG2000"), media_type="image/png")
    with pytest.raises(ValueError, match="opens PNG, JPEG, WebP"), get_images("https://example.com/a.png"):
        pass


@pytest.mark.parametrize("sizes", [[(14_000, 14_000)] * 3, [(612, 792)] * 1_100])
def test_an_oversized_pdf_is_refused_before_rendering(
    tmp_path: Path, no_rendering: None, sizes: list[tuple[int, int]]
) -> None:
    pdf = tmp_path / "huge.pdf"
    pdf.write_bytes(_sized_pdf(*sizes))
    with pytest.raises(ValueError, match="more than 500 million pixels"), get_images(pdf):
        pass


def test_a_downloaded_oversized_pdf_is_refused(fake_http: dict[str, Any], no_rendering: None) -> None:
    fake_http.update(body=_sized_pdf(*[(14_000, 14_000)] * 3), media_type="application/pdf")
    with pytest.raises(ValueError, match="more than 500 million pixels"), get_images("https://example.com/a.pdf"):
        pass


def test_the_pdf_limit_counts_only_the_pages_asked_for_and_repeats(tmp_path: Path) -> None:
    pdf = tmp_path / "mixed.pdf"
    pdf.write_bytes(_sized_pdf((14_000, 14_000), (14_000, 14_000), (14_000, 14_000), (612, 792)))
    with get_images(pdf, pages=[4]) as pages:
        assert pages[0].size == (612, 792)
    with pytest.raises(ValueError, match="more than 500 million pixels"), get_images(pdf, pages=[1, 1, 1]):
        pass


@pytest.mark.parametrize("size", [(100.2, 50.0), (612, 792)])
def test_the_checked_size_is_the_rendered_size(tmp_path: Path, size: tuple[Any, Any]) -> None:
    pdf = tmp_path / "one.pdf"
    pdf.write_bytes(_sized_pdf(size))
    with closing(PdfDocument(pdf)) as doc, get_images(pdf) as pages:
        w, h = doc.get_page_size(0)
        assert pages[0].size == (ceil(w), ceil(h))


@pytest.mark.parametrize("container", ["PNG", "ICO"])
def test_an_image_bomb_is_refused(tmp_path: Path, container: str) -> None:
    """A PNG whose header declares 20,000 x 20,000 pixels, plain and inside an icon."""
    png = bytearray(_saved("PNG"))
    png[16:24] = struct.pack(">II", 20_000, 20_000)
    png[29:33] = struct.pack(">I", zlib.crc32(bytes(png[12:29])))
    data = bytes(png)
    if container == "ICO":
        data = struct.pack("<HHHBBBBHHII", 0, 1, 1, 0, 0, 0, 0, 1, 32, len(data), 22) + data
    path = tmp_path / "bomb.png"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="at most 178 million pixels"), get_images(path) as pages:
        pages[0].load()


def test_a_large_phone_photo_is_not_refused(tmp_path: Path) -> None:
    """108 megapixels is over Pillow's warning level, not over the limit. Header only: nothing is decoded."""
    path = tmp_path / "phone.png"
    png = bytearray(_saved("PNG"))
    png[16:24] = struct.pack(">II", 12_000, 9_000)
    png[29:33] = struct.pack(">I", zlib.crc32(bytes(png[12:29])))
    path.write_bytes(bytes(png))
    with pytest.warns(Image.DecompressionBombWarning), get_images(path) as pages:
        assert pages[0].size == (12_000, 9_000)
