"""OCR with PaddleOCR's PP-OCRv6 models, run through RapidOCR on ONNX Runtime.

Backs the `ocr` tool and caption text verification. On 200 TextVQA scene photos it found
the answer's text on 58.6% of text questions against EasyOCR's 40.3%, and read a synthetic
invoice exactly where EasyOCR produced "812.50" for $12.50. EasyOCR stays loaded for
`query_image(structured_analysis=true)`, whose gibberish threshold is calibrated to
EasyOCR's confidence scores.

The English recognizer is chosen explicitly: RapidOCR's default PP-OCRv4 model is
Chinese/English and drops the spaces between English words ("Thisisasingleparagraph").

Two sizes, two engines: the small models read everything, and the medium ones (`large=True`) read again, for the
`ocr` tool only, a page the small ones found no text on.

No torch: RapidOCR runs on ONNX Runtime and is imported only on first use.
"""

import copy
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL.Image import Image, fromarray

from fusion_vision_mcp.constants import (
    OCR_DET_BOX_THRESHOLD,
    OCR_LARGE_MAX_PIXELS,
    OCR_MIN_CONFIDENCE,
    OCR_ZONE_MIN_READABLE,
    OCR_ZONE_MIN_SIDE,
)


class PPOCREngine:
    """`english_pipeline=False` is the engine for a server started with other `--ocr-languages` that PP-OCRv6 covers
    (`constants.PPOCR_V6_LANGUAGES`). The reading is the same model's (its recognizer is multilingual), but the
    passes measured on English only stay off, as they were on EasyOCR: no sharpened or LFM second reading, no
    `query_image` CJK-noise filter, no tables. NEXT_GEN M-N6 measured this engine's own reading.

    `large=True` reads with the medium detector and recognizer instead of the small ones: `AppContext.ocr_large_engine`,
    the `ocr` tool's. They also put stray characters on images without text, so `analysis.ocr_pages` drops those."""

    def __init__(
        self, min_confidence: float = OCR_MIN_CONFIDENCE, english_pipeline: bool = True, large: bool = False
    ) -> None:
        self.min_confidence = min_confidence
        self.large = large
        #: `analysis.ocr_pages` adds the sharpened (OCR_SHARPEN_RADIUS) and LFM second readings for an engine with this
        #: set, `query_image` cleans CJK noise from its reading, and `tables` reads with it.
        self.sharpened_pass = english_pipeline
        self._engine: Any = None

    def release(self) -> None:
        self._engine = None

    def _load(self) -> Any:
        if self._engine is None:
            from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
            from rapidocr.utils.download_file import DownloadFileException

            try:
                size = ModelType.MEDIUM if self.large else ModelType.SMALL
                self._engine = RapidOCR(params=engine_params(LangRec.EN, OCRVersion.PPOCRV6, size))
            except DownloadFileException as exc:
                # A plain Exception in rapidocr; an OSError is what callers take as "this model is unavailable".
                raise OSError(f"The OCR model could not be downloaded: {exc}") from exc
        return self._engine

    def ocr(self, image: Image, max_new_tokens: int = 256) -> str:
        """Verbatim text as one string, for the `SpecialistOCR` protocol."""
        return "\n".join(region["text"] for region in self.readtext(image))

    def readtext(
        self, image: Image, page_size: tuple[int, int] | None = None, plain: Image | None = None
    ) -> list[dict[str, Any]]:
        """Spans as `{text, confidence, box}`, box = [x1, y1, x2, y2] in image pixels.

        With `plain`, each span also has `crop`: its line cut out of `plain` and turned upright, as an RGB array, for a
        second recognizer. `plain` is `image` itself, or the untouched image that `image` is a sharpened copy of.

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
        if self.large:
            engine = _with_detector(engine, _CappedDetector(engine.text_det))
        if page_size is not None:
            engine = _at_page_scale(engine, page_size)
        cutter = None
        if plain is not None:
            engine = cutter = _line_cutter(engine, np.array(plain.convert("RGB")))
        try:
            result = engine(np.array(image.convert("RGB")))
        except ResizeImgError:
            return []
        crops = None if cutter is None else cutter.crops
        return spans(result.boxes, result.txts, result.scores, self.min_confidence, crops)


def _with_detector(engine: Any, detector: Any) -> Any:
    """A copy of `engine`, sharing its loaded models, that finds text with `detector`."""
    engine = copy.copy(engine)
    engine.text_det = detector
    return engine


def _line_cutter(engine: Any, plain: np.ndarray) -> Any:
    """A copy of `engine`, sharing its loaded models, that leaves the lines it returns in `crops`, cut out of `plain`."""
    from rapidocr.utils.process_img import apply_vertical_padding

    engine = copy.copy(engine)
    cut, recognize = engine.crop_text_regions, engine.recognize_txt
    engine.crops = []

    def crop_text_regions(img: np.ndarray, boxes: np.ndarray) -> Any:
        # The boxes are in the pixels of the resized and padded image, so `plain` gets the same treatment.
        page, done = engine.preprocess_img(plain)
        page, _ = apply_vertical_padding(page, done, engine.width_height_ratio, engine.min_height)
        engine.crops = cut(page, boxes)
        return cut(img, boxes)

    def recognize_txt(img: Any) -> Any:
        read = recognize(img)
        # RapidOCR leaves these lines out of its result.
        shown = [bool(t.strip()) and s >= engine.text_score for t, s in zip(read.txts, read.scores, strict=True)]
        engine.crops = [crop for crop, keep in zip(engine.crops, shown, strict=True) if keep]
        return read

    engine.crop_text_regions, engine.recognize_txt = crop_text_regions, recognize_txt
    return engine


def _at_page_scale(engine: Any, page_size: tuple[int, int]) -> Any:
    """`engine` with a detector that reads a strip at its page's scale."""
    short = min(page_size) * min(1.0, engine.max_side_len / max(page_size))
    page_scale = max(1.0, engine.text_det.limit_side_len / short)
    return _with_detector(engine, _PageScaleDetector(engine.text_det, page_scale))


class _PageScaleDetector:
    """RapidOCR's detector with its enlarging limit set per strip. Works on a copy: other reads keep the shipped limit."""

    def __init__(self, detector: Any, page_scale: float) -> None:
        self._detector, self._page_scale = detector, page_scale

    def __call__(self, img: Any) -> Any:
        detector = copy.copy(self._detector)
        wanted = max(OCR_ZONE_MIN_SIDE, min(img.shape[:2]) * self._page_scale)
        detector.limit_side_len = int(min(detector.limit_side_len, wanted))
        return detector(img)


class _CappedDetector:
    """The medium detector, looking at no more than `OCR_LARGE_MAX_PIXELS`: a larger image is shrunk for it and the boxes
    scaled back, so the recognizer still reads the full-size pixels. Also works on a copy."""

    def __init__(self, detector: Any) -> None:
        self._detector = detector
        self.limit_side_len = detector.limit_side_len

    def __call__(self, img: Any) -> Any:
        height, width = img.shape[:2]
        room = math.sqrt(OCR_LARGE_MAX_PIXELS / (height * width))
        detector = copy.copy(self._detector)
        detector.limit_side_len = int(min(self.limit_side_len, min(height, width) * room))
        if room >= 1:
            return detector(img)
        size = int(width * room), int(height * room)
        found = detector(np.array(fromarray(img).resize(size)))
        if found.boxes is not None:
            found.img = img
            found.boxes = (found.boxes * [width / size[0], height / size[1]]).astype(np.float32)
        return found


def engine_params(lang: Any, version: Any, size: Any) -> dict[str, Any]:
    """RapidOCR settings: the English PP-OCRv6 recognizer, a detector tuned for photos, no line classifier, and both
    models in `size` (RapidOCR's `ModelType`).

    The 180-degree line classifier (`Global.use_cls`, on by RapidOCR's default) turned upright lines over and read
    them backwards, mostly numbers ("1996" -> "9661"). Off since 2026-12-18 (VisionBench `ocr_cls_confirm.py`, fresh
    sets): table cells +40 / -1, key phrases +8 / -7, text-free images unchanged, ~1 s faster per page.

    Split out so a test can pin them without loading the ONNX models.
    """
    return {
        "Rec.lang_type": lang,
        "Rec.ocr_version": version,
        "Det.model_type": size,
        "Rec.model_type": size,
        "Det.box_thresh": OCR_DET_BOX_THRESHOLD,
        "Global.use_cls": False,
    }


def spans(
    boxes: Sequence[Any] | None,
    texts: Sequence[str] | None,
    scores: Sequence[float] | None,
    min_confidence: float,
    crops: Sequence[np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Converts RapidOCR's parallel arrays to spans, dropping those below `min_confidence`. `crops` has each line's pixels.

    RapidOCR returns None for all three when it finds no text at all.
    """
    if boxes is None or texts is None or scores is None:
        return []
    out = []
    for i, (box, text, score) in enumerate(zip(boxes, texts, scores, strict=True)):
        if float(score) < min_confidence:
            continue
        xs = [float(point[0]) for point in box]
        ys = [float(point[1]) for point in box]
        out.append(
            {
                "text": str(text),
                "confidence": float(score),
                "box": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                **({} if crops is None else {"crop": crops[i]}),
            }
        )
    return out
