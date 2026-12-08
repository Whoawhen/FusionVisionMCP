"""`images.get_images`: PDF detection, `pages`, and the download cap (Output_And_Ingestion_Plan step 1).

No model is loaded and no network is used: HTTP is faked, PDFs are built with Pillow.
"""

from __future__ import annotations

from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any, Self

import pytest
from PIL import Image
from pypdfium2 import PdfDocument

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


class _FakeResponse:
    def __init__(self, body: bytes, headers: dict[str, str]) -> None:
        self._body = body
        self.headers = headers

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int = 1) -> Iterator[bytes]:
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]


@pytest.fixture
def fake_http(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    served: dict[str, Any] = {}

    def fake_get(url: str, **kwargs: Any) -> _FakeResponse:
        served["kwargs"] = kwargs
        return _FakeResponse(served["body"], served["headers"])

    monkeypatch.setattr(images_mod.requests, "get", fake_get)
    return served


@pytest.mark.parametrize(
    "headers",
    [
        {"Content-Type": "application/pdf"},
        {"Content-Type": "application/pdf; charset=binary"},
        {"Content-Type": "application/octet-stream"},
        {},
    ],
    ids=["pdf", "pdf-with-parameter", "octet-stream", "no-content-type"],
)
def test_url_pdf_is_detected_whatever_the_content_type(fake_http: dict[str, Any], headers: dict[str, str]) -> None:
    fake_http.update(body=_pdf_bytes(), headers=headers)
    with get_images("https://example.org/doc") as pages:
        assert len(pages) == 3
        assert [_near(_centre(p), c) for p, c in zip(pages, COLOURS, strict=True)] == [True] * 3
    assert fake_http["kwargs"]["stream"] is True
    assert "User-Agent" in fake_http["kwargs"]["headers"]


def test_url_image_without_content_type(fake_http: dict[str, Any]) -> None:
    fake_http.update(body=_png_bytes(), headers={})
    with get_images("https://example.org/pic") as pages:
        assert len(pages) == 1
        assert pages[0].size == (40, 30)


def test_url_pages_selects_and_orders(fake_http: dict[str, Any]) -> None:
    fake_http.update(body=_pdf_bytes(), headers={"Content-Type": "application/pdf"})
    with get_images("https://example.org/doc.pdf", pages=[3, 1]) as pages:
        assert [_near(_centre(p), c) for p, c in zip(pages, [COLOURS[2], COLOURS[0]], strict=True)] == [True, True]


def test_download_over_the_cap_stops(fake_http: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(images_mod, "MAX_DOWNLOAD_BYTES", 1000)
    fake_http.update(body=b"x" * 5000, headers={"Content-Type": "image/png"})
    with pytest.raises(ValueError, match="larger than"), get_images("https://example.org/big.png"):
        pass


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
