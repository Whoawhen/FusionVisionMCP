"""OCR with PaddleOCR's PP-OCRv6 models, run through RapidOCR on ONNX Runtime.

Backs the `ocr` tool and caption text verification. On 200 TextVQA scene photos it found
the answer's text on 58.6% of text questions against EasyOCR's 40.3%, and read a synthetic
invoice exactly where EasyOCR produced "812.50" for $12.50. EasyOCR stays loaded for
`query_image(structured_analysis=true)`, whose gibberish threshold is calibrated to
EasyOCR's confidence scores.

The English recognizer is chosen explicitly: RapidOCR's default PP-OCRv4 model is
Chinese/English and drops the spaces between English words ("Thisisasingleparagraph").

No torch: RapidOCR runs on ONNX Runtime and is imported only on first use.
"""

import copy
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL.Image import Image

from fusion_vision_mcp.constants import (
    OCR_DET_BOX_THRESHOLD,
    OCR_MIN_CONFIDENCE,
    OCR_ZONE_MIN_READABLE,
    OCR_ZONE_MIN_SIDE,
)


class PPOCREngine:
    """`english_pipeline=False` is the engine for a server started with other `--ocr-languages` that PP-OCRv6 covers
    (`constants.PPOCR_V6_LANGUAGES`). The reading is the same model's (its recognizer is multilingual), but the
    passes measured on English only stay off, as they were on EasyOCR: no sharpened or LFM second reading, no
    `query_image` CJK-noise filter, no tables. NEXT_GEN M-N6 measured this engine's own reading."""

    def __init__(self, min_confidence: float = OCR_MIN_CONFIDENCE, english_pipeline: bool = True) -> None:
        self.min_confidence = min_confidence
        #: `analysis.ocr_pages` adds the sharpened (OCR_SHARPEN_RADIUS) and LFM second readings for an engine with this
        #: set, `query_image` cleans CJK noise from its reading, and `tables` reads with it.
        self.sharpened_pass = english_pipeline
        self._engine: Any = None

    def release(self) -> None:
        self._engine = None

    def _load(self) -> Any:
        if self._engine is None:
            from rapidocr import LangRec, OCRVersion, RapidOCR
            from rapidocr.utils.download_file import DownloadFileException

            try:
                self._engine = RapidOCR(params=engine_params(LangRec.EN, OCRVersion.PPOCRV6))
            except DownloadFileException as exc:
                # A plain Exception in rapidocr; an OSError is what callers take as "this model is unavailable".
                raise OSError(f"The OCR model could not be downloaded: {exc}") from exc
        return self._engine

    def ocr(self, image: Image, max_new_tokens: int = 256) -> str:
        """Verbatim text as one string, for the `SpecialistOCR` protocol."""
        return "\n".join(region["text"] for region in self.readtext(image))

    def readtext(self, image: Image, page_size: tuple[int, int] | None = None) -> list[dict[str, Any]]:
        """Spans as `{text, confidence, box}`, box = [x1, y1, x2, y2] in image pixels.

        `page_size` is the (width, height) of the page `image` is a strip of; the strip is then read at the scale the
        whole page would be (`OCR_ZONE_MIN_SIDE`), or not at all if it is too thin to hold text
        (`OCR_ZONE_MIN_READABLE`). Leave it out for an image read on its own.

        RapidOCR rounds the detector's input to multiples of 32 and raises when a side
        rounds to 0, which a sliver zone from `layout.reading_blocks` does (a 2048x11 top
        strip of a round 18 screenshot crashed `caption`). Nothing that thin is legible,
        so it reads as no text.
        """
        from rapidocr.utils.process_img import ResizeImgError

        if page_size is not None and min(image.size) < OCR_ZONE_MIN_READABLE:
            return []
        engine = self._load()
        if page_size is not None:
            engine = _at_page_scale(engine, page_size)
        try:
            result = engine(np.array(image.convert("RGB")))
        except ResizeImgError:
            return []
        return spans(result.boxes, result.txts, result.scores, self.min_confidence)


def _at_page_scale(engine: Any, page_size: tuple[int, int]) -> Any:
    """A copy of `engine`, sharing its loaded models, whose detector reads a strip at its page's scale."""
    short = min(page_size) * min(1.0, engine.max_side_len / max(page_size))
    engine = copy.copy(engine)
    engine.text_det = _PageScaleDetector(engine.text_det, max(1.0, engine.text_det.limit_side_len / short))
    return engine


class _PageScaleDetector:
    """RapidOCR's detector with its enlarging limit set per strip. Works on a copy: other reads keep the shipped limit."""

    def __init__(self, detector: Any, page_scale: float) -> None:
        self._detector, self._page_scale = detector, page_scale

    def __call__(self, img: Any) -> Any:
        detector = copy.copy(self._detector)
        wanted = max(OCR_ZONE_MIN_SIDE, min(img.shape[:2]) * self._page_scale)
        detector.limit_side_len = int(min(detector.limit_side_len, wanted))
        return detector(img)


def engine_params(lang: Any, version: Any) -> dict[str, Any]:
    """RapidOCR settings: the English PP-OCRv6 recognizer, a detector tuned for photos, no line classifier.

    The 180-degree line classifier (`Global.use_cls`, on by RapidOCR's default) turned upright lines over and read
    them backwards, mostly numbers ("1996" -> "9661"). Off since 2026-12-18 (VisionBench `ocr_cls_confirm.py`, fresh
    sets): table cells +40 / -1, key phrases +8 / -7, text-free images unchanged, ~1 s faster per page.

    Split out so a test can pin them without loading the ONNX models.
    """
    return {
        "Rec.lang_type": lang,
        "Rec.ocr_version": version,
        "Det.box_thresh": OCR_DET_BOX_THRESHOLD,
        "Global.use_cls": False,
    }


def spans(
    boxes: Sequence[Any] | None,
    texts: Sequence[str] | None,
    scores: Sequence[float] | None,
    min_confidence: float,
) -> list[dict[str, Any]]:
    """Converts RapidOCR's parallel arrays to spans, dropping those below `min_confidence`.

    RapidOCR returns None for all three when it finds no text at all.
    """
    if boxes is None or texts is None or scores is None:
        return []
    out = []
    for box, text, score in zip(boxes, texts, scores, strict=True):
        if float(score) < min_confidence:
            continue
        xs = [float(point[0]) for point in box]
        ys = [float(point[1]) for point in box]
        out.append(
            {
                "text": str(text),
                "confidence": float(score),
                "box": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
            }
        )
    return out
