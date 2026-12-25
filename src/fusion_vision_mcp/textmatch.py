"""Cross-check and correct text a Florence-2 caption misread against OCR spans.

Florence-2's caption head paraphrases embedded text and misspells names/brands
(it rendered this project's own ``FusionVisionMCP`` logo as ``FusionVisionMP``).
The OCR-with-region head transcribes the same text verbatim. This module combines
the two -- already produced by the ``caption`` tool when ``verify_text=true`` --
into an actionable correction: for every token the caption quoted that is close
to, but not identical to, a verbatim OCR span, it records the discrepancy and
substitutes the verbatim text into a corrected copy of the caption.

This is a pure-Python, model-free layer over outputs the two Florence-2 heads
already produce, so it adds no model load and is unit-testable in isolation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import cast

#: A candidate and an OCR span must be at least this similar to be considered the
#: same piece of text reproduced imperfectly. Below it, they are unrelated.
_MIN_SIMILARITY: float = 0.6

#: An exact match (ratio == 1.0) is *not* a correction -- the caption read it
#: right -- so only the half-open band ``[_CORRECTION_MIN_SIMILARITY, 1.0)`` corrects.
_EXACT: float = 1.0

#: A token is only rewritten when it is at least this similar to the OCR span.
#: `_MIN_SIMILARITY` pairs a token with a span; rewriting needs more. VisionBench
#: phase 12 (2026-10-01) found the correction *lowering* the share of an image's
#: key phrases in the caption, 25.5% -> 20.8%: on a screenshot it rewrote a correct
#: "Sagittal" as "Axial", a different button's label, at 0.62.
_CORRECTION_MIN_SIMILARITY: float = 0.75

# --- Candidate-token extraction ------------------------------------------------
# A "candidate" is a word in the caption plausibly reproducing embedded text, and
# so at risk of the caption head's paraphrase/misspell failure. Signals, strongest
# first: quoted strings; CamelCase/internal caps (a name); all-caps >= 3 (an
# acronym); capitalized words >= 5 (a proper noun/label). Sentence-initial words
# are not excluded: a near-match against an OCR span is what gates a correction.
_QUOTED: re.Pattern[str] = re.compile(r'"([^"]+)"|' + r"'([^']+)'")
_CAMEL: re.Pattern[str] = re.compile(r"\b[A-Za-z]*[a-z][A-Z][A-Za-z]*\b")
_ALLCAPS: re.Pattern[str] = re.compile(r"\b[A-Z]{3,}\b")
_CAP_LONG: re.Pattern[str] = re.compile(r"\b[A-Z][a-z]{4,}\b")


@dataclass(frozen=True)
class Correction:
    """One discrepancy between a caption token and its verbatim OCR source.

    Attributes:
        quoted_in_caption: The token as the caption head wrote it (imperfect).
        verbatim_from_ocr: The same text as the OCR head transcribed it (verbatim).
        box: The OCR span's bounding box, ``[x1, y1, x2, y2]`` in image pixels.
        similarity: difflib ratio in ``[_MIN_SIMILARITY, 1.0)``; higher = more confident.
    """

    quoted_in_caption: str
    verbatim_from_ocr: str
    box: list[int]
    similarity: float

    def as_dict(self) -> dict[str, object]:
        return {
            "quoted_in_caption": self.quoted_in_caption,
            "verbatim_from_ocr": self.verbatim_from_ocr,
            "box": self.box,
            "similarity": round(self.similarity, 4),
        }


def extract_candidates(caption: str) -> list[str]:
    """Return caption tokens plausibly reproducing embedded text, de-duplicated.

    Order is preserved by first appearance; a token is returned once even if it
    matches several extractor patterns.
    """
    seen: dict[str, None] = {}
    for pattern in (_QUOTED, _CAMEL, _ALLCAPS, _CAP_LONG):
        for match in pattern.finditer(caption):
            # Only the quoted pattern has capture groups; the others match whole.
            if pattern is _QUOTED:
                token = match.group(1) or match.group(2) or ""
            else:
                token = match.group(0)
            token = token.strip().strip("\"'")
            if token and token not in seen:
                seen[token] = None
    return list(seen)


def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _folded(text: str) -> str:
    """Lowercase, accents stripped, whitespace collapsed: what two readings share if same."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return " ".join("".join(c for c in decomposed if not unicodedata.combining(c)).split())


def should_correct(candidate: str, ocr: str, ratio: float, ocr_texts: list[str]) -> bool:
    """Whether a caption token paired with an OCR span is a misreading worth rewriting.

    Differences of case, spacing or accents alone are not a misreading. Nor are
    three others, all seen on one phase-12 screenshot: the token is too far from
    the span (a different word); the token already
    appears verbatim in some OCR span, so the caption read it right and only got
    paired with a neighbour; or one is the other with words added or dropped
    ("Sagittal Image" against "Sagittal"), which is a caption choosing its own
    words, not a misspelling.
    """
    if not _CORRECTION_MIN_SIMILARITY <= ratio < _EXACT:
        return False
    # Case, spacing and accents only: the same reading, so a rewrite gains nothing and
    # can lose -- on a Czech invoice it replaced a correct "Nejsem Plátce DPH" with the
    # OCR's "NEJSEM PLÀTCE DPH", split over two lines (phase 12 rerun, 2026-10-02).
    if _folded(candidate) == _folded(ocr):
        return False
    token = re.compile(r"(?<!\w)" + re.escape(candidate.lower()) + r"(?!\w)")
    if any(token.search(text.lower()) for text in ocr_texts):
        return False
    a, b = _words(candidate), _words(ocr)
    return not (a <= b or b <= a)


def correct_text(caption: str, text_regions: list[dict[str, object]]) -> tuple[list[Correction], str]:
    """Cross-check a caption against verbatim OCR spans and correct the close misses.

    Args:
        caption: The caption head's prose.
        text_regions: ``[{text, box}, ...]`` from the OCR-with-region head, where
            ``box`` is ``[x1, y1, x2, y2]`` in image pixels.

    Returns:
        A ``(corrections, caption_corrected)`` pair. ``corrections`` is one
        :class:`Correction` per caption token that was close to (but not identical
        to) an OCR span; ``caption_corrected`` is ``caption`` with each such token
        replaced by its verbatim OCR text. With no OCR spans, or when every quoted
        token already matches exactly, ``corrections`` is empty and
        ``caption_corrected`` equals ``caption`` (the negative controls).
    """
    if not text_regions:
        return [], caption

    ocr_texts = [str(region.get("text", "")) for region in text_regions]
    ocr_boxes = [list(cast(list[int], region.get("box", []))) for region in text_regions]

    corrections: list[Correction] = []
    corrected = caption
    # Each OCR span can back at most one correction (closest match wins); a span
    # already consumed is skipped so two caption tokens don't both snap to it.
    used_ocr: set[int] = set()
    for candidate in extract_candidates(caption):
        best_idx: int | None = None
        best_ratio = _MIN_SIMILARITY
        for i, ocr in enumerate(ocr_texts):
            if i in used_ocr:
                continue
            ratio = _ratio(candidate, ocr)
            if _MIN_SIMILARITY <= ratio < _EXACT and ratio > best_ratio:
                best_idx = i
                best_ratio = ratio
        if best_idx is None or not should_correct(candidate, ocr_texts[best_idx], best_ratio, ocr_texts):
            continue
        verbatim = ocr_texts[best_idx]
        box = [int(v) for v in ocr_boxes[best_idx]]
        corrections.append(Correction(candidate, verbatim, box, best_ratio))
        used_ocr.add(best_idx)
        # Whole-word, escaped replace so a short token can't edit a substring of a
        # longer word; only the first occurrence is replaced to stay conservative.
        # Backslashes in the verbatim OCR text are doubled so re.sub treats them
        # literally rather than as backreference escapes.
        replacement = verbatim.replace("\\", "\\\\")
        corrected = re.sub(
            r"\b" + re.escape(candidate) + r"\b",
            replacement,
            corrected,
            count=1,
        )

    return corrections, corrected


__all__ = ["Correction", "correct_text", "extract_candidates", "should_correct"]


#: The Unicode replacement character. A captioner emits it when its tokenizer splits a multi-byte character
#: (Moondream2 wrote "créditos" as "cr�ditos" on a game menu).
REPLACEMENT_CHAR = "�"
_TOKEN = re.compile(r"\S+")
_EDGE = re.compile(r"^(\W*)(.*?)(\W*)$", re.DOTALL)
_OCR_WORD = re.compile(r"\w+")


def repair_replacement_chars(caption: str, ocr_text: str = "") -> str:
    """Mend or drop U+FFFD in caption prose, using the page's OCR text when it can.

    Only tokens that contain U+FFFD are touched. Each U+FFFD stands for one character: if exactly one distinct
    OCR word (compared case-insensitively) fits the token with those characters filled in, the token takes that
    word, keeping its own surrounding punctuation; otherwise the U+FFFD characters are dropped. The plan measured
    U+FFFD in 3 of about 6,800 cached captions, so this is hygiene, not a recall lever.
    """
    if REPLACEMENT_CHAR not in caption:
        return caption
    words = {w.lower(): w for w in _OCR_WORD.findall(ocr_text)}

    def mend(match: re.Match[str]) -> str:
        """The token with its U+FFFD characters filled in from the one OCR word that fits, else dropped."""
        token = match.group(0)
        if REPLACEMENT_CHAR not in token:
            return token
        lead, core, trail = cast("re.Match[str]", _EDGE.match(token)).groups()
        pattern = re.compile(
            "".join(r"\w" if ch == REPLACEMENT_CHAR else re.escape(ch) for ch in core.lower()), re.IGNORECASE
        )
        fits = {low for low in words if pattern.fullmatch(low)}
        if len(fits) == 1:
            return f"{lead}{words[fits.pop()]}{trail}"
        return token.replace(REPLACEMENT_CHAR, "")

    return _TOKEN.sub(mend, caption)
