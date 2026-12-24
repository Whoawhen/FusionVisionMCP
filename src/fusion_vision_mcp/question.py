"""Classify a VQA question and pick the measurable tool that answers it.

Moondream2 (``query_image``) is unreliable for open-ended judgment; when
``check_consistency`` flags a low-confidence answer, the project's "measure,
don't judge" rule says to route to the measurement that actually answers the
question instead. This module decides, from the question's wording, which
measurement applies and best-effort extracts the object names that measurement
needs. It is pure-Python and model-free so it is unit-testable in isolation.
"""

from __future__ import annotations

import re

from .constants import VQA_TEXT_QUESTION

#: Question categories with a measurable fallback tool.
SPATIAL = "spatial"  # -> spatial_relations (contact/gap/containment)
COUNT = "count"  # -> count_objects
OCR = "ocr"  # -> ocr (verbatim transcription)
SIZE = "size"  # -> detect_objects (largest/smallest)

_COUNT_KEYWORDS = ("how many", "count the", "number of", "a total of", "total number")
_SPATIAL_KEYWORDS = (
    "touch",
    "touching",
    "inside",
    "contain",
    "containing",
    "overlap",
    "overlapping",
    "in front of",
    "behind",
    "below",
    "above",
    "under",
    "beside",
    "next to",
    "gap",
    "distance",
    "between",
)
_OCR_KEYWORDS = (
    "text",
    "watermark",
    "logo",
    "sign",
    "signage",
    "label",
    "what does it say",
    "what does the",
    "read",
    "spell",
    "transcribe",
)
_SIZE_KEYWORDS = (
    "largest",
    "biggest",
    "smallest",
)

# Words that are not object names even when capitalized at the start of a question.
_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "does",
        "is",
        "are",
        "do",
        "what",
        "how",
        "many",
        "in",
        "on",
        "at",
        "this",
        "that",
        "image",
        "picture",
        "photo",
        "photograph",
        "there",
        "of",
        "and",
        "or",
        "to",
        "with",
        "show",
        "showing",
        "can",
        "you",
        "please",
        "describe",
        "tell",
        "me",
        "it",
        "they",
        "them",
        # pronouns that parse as names but aren't objects:
        "something",
        "someone",
        "anything",
        "nothing",
        "everything",
    }
)

_QUOTED: re.Pattern[str] = re.compile(r'"([^"]+)"|' + r"'([^']+)'")
# A capitalized run of one or more Capitalized words ("Hand", "Red Mug").
_CAP_RUN: re.Pattern[str] = re.compile(r"\b(?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+)*\b")
# "does/is the <X> <relation> the <Y>" / "are the <X> and <Y> <relation>"
_RELATION = "|".join(_SPATIAL_KEYWORDS)
_SPATIAL_PATTERN: re.Pattern[str] = re.compile(
    r"(?:does|is|are|do)\s+(?:the\s+|a\s+|an\s+)?(.+?)\s+(?:"
    + _RELATION
    + r")\s+(?:the\s+|a\s+|an\s+)?(.+?)[\?\.]?\s*$",
    re.IGNORECASE,
)
# "how many <X>" / "number of <X>" -- take the trailing noun phrase, trimmed.
_COUNT_PATTERN: re.Pattern[str] = re.compile(
    r"(?:how many|number of|count the|total number of)\s+(.+?)[\?\.]?\s*$",
    re.IGNORECASE,
)
_SIZE_PATTERN_1: re.Pattern[str] = re.compile(
    r"(?:which|what)\s+(?:is the\s+|are the\s+)?(?:largest|biggest|smallest)\s+(.+?)[\?\.]?\s*$",
    re.IGNORECASE,
)
_SIZE_PATTERN_2: re.Pattern[str] = re.compile(
    r"(?:which|what)\s+(.+?)\s+(?:is the\s+|are the\s+)?(?:largest|biggest|smallest)[\?\.]?\s*$",
    re.IGNORECASE,
)


_WHITESPACE_RUN: re.Pattern[str] = re.compile(r"\s{2,}")


def _short_gaps(question: str) -> str:
    """Each run of whitespace as one character, keeping a line break as one (`.` does not cross it).

    `_SPATIAL_PATTERN` takes time cubic in the length of a run of spaces: 90 s at 2,000 characters. The patterns are
    what the gates measured, so the text they are given is shortened instead. The model still gets the question as asked.
    """
    return _WHITESPACE_RUN.sub(lambda m: "\n" if "\n" in m.group() else " ", question)


def classify(question: str) -> str | None:
    """Return the measurable category for a question, or None if none applies.

    Order matters: ``count`` is tested before ``spatial`` so "how many" is not
    swallowed by a "between" keyword, and ``spatial`` before ``ocr``.
    """
    q = question.lower()
    if any(k in q for k in _COUNT_KEYWORDS):
        return COUNT
    if any(k in q for k in _SPATIAL_KEYWORDS):
        return SPATIAL
    if any(k in q for k in _OCR_KEYWORDS):
        return OCR
    if any(k in q for k in _SIZE_KEYWORDS):
        return SIZE
    return None


def _raw_names(question: str) -> list[str]:
    """Quoted strings first, then capitalized runs; stopwords filtered out."""
    names: list[str] = []
    for match in _QUOTED.finditer(question):
        token = (match.group(1) or match.group(2) or "").strip()
        if token and token.lower() not in _STOPWORDS:
            names.append(token)
    for match in _CAP_RUN.finditer(question):
        token = match.group(0).strip()
        if token and token.lower() not in _STOPWORDS and token not in names:
            names.append(token)
    return names


def _strip_quotes(token: str) -> str:
    return token.strip().strip("\"'")


# Filler words that end a "how many <noun>" phrase; the noun is the leading chunk
# before the first of these. Whole words only: a bare " in" or " do" would also cut
# "inside" or "dogs".
_COUNT_FILLER = (
    "are",
    "is",
    "there",
    "do",
    "does",
    "can",
    "will",
    "would",
    "should",
    "in",
    "on",
    "at",
    "with",
    "of",
    "and",
    "that",
    "you",
    "we",
    "they",
    "visible",
    "shown",
    "displayed",
    "present",
)
# Finite verbs: "matching pink vases stand on the mantelpiece". Many are nouns too ("red cross symbols", "stand
# mixers"), so one ends the noun only before a word that follows a verb (_AFTER_VERB) or the end of the question.
_COUNT_VERBS = (
    "stand",
    "stands",
    "appear",
    "appears",
    "lead",
    "leads",
    "flank",
    "flanks",
    "represent",
    "represents",
    "make",
    "makes",
    "surround",
    "surrounds",
    "remain",
    "remains",
    "rest",
    "rests",
    "sit",
    "sits",
    "lie",
    "lies",
    "hang",
    "hangs",
    "hold",
    "holds",
    "wear",
    "wears",
    "carry",
    "carries",
    "form",
    "forms",
    "touch",
    "touches",
    "cross",
    "crosses",
    "overlap",
    "overlaps",
    "border",
    "borders",
)
_AFTER_VERB = (
    "the|a|an|this|that|these|those|its|their|his|her|each|one|another|other|"
    "on|in|at|near|over|under|above|below|beside|behind|around|along|across|against|inside|outside|"
    "through|between|into|onto|up|down|out|off|together|next|by|from|to|within|beneath|underneath|atop"
)
_COUNT_FILLER_RE: re.Pattern[str] = re.compile(
    r"\s(?:" + "|".join(_COUNT_FILLER) + r")\b"
    r"|\s(?:" + "|".join(_COUNT_VERBS) + r")(?=\s+(?:" + _AFTER_VERB + r")\b|\s*[?.!,;:]|\s*$)"
)
# Stopwords that name the picture rather than its contents; "image panels" is a noun phrase, "image" alone is not.
_PICTURE_WORDS = frozenset({"image", "picture", "photo", "photograph"})


def _trim_count_noun(phrase: str) -> str:
    """Reduce 'dogs are in this image' to 'dogs'; '' if only filler remains."""
    noun = phrase.lower()
    for article in ("the ", "a ", "an "):
        noun = noun.removeprefix(article)
    match = _COUNT_FILLER_RE.search(noun)
    return (noun[: match.start()] if match else noun).strip()


def _is_object_name(noun: str) -> bool:
    """True when `noun` names something: not a stopword, and a leading picture word is followed by a real noun."""
    if not noun or noun in _STOPWORDS:
        return False
    words = noun.split()
    if words[0] in _PICTURE_WORDS and len(words) > 1:
        return words[-1] not in _STOPWORDS
    return words[0] not in _STOPWORDS


def names_for(category: str, question: str) -> list[str] | None:
    """Object names the fallback tool needs, or None if they can't be parsed.

    Returns None (meaning "omit the cross-check") rather than guessing when the
    required arity is not met: ``spatial`` needs two names, ``count`` needs one,
    ``ocr`` needs none. Pattern-based extraction is tried before quoted/capitalized
    runs so a plain "does the hand touch the shield" parses even without quotes.
    """
    if category == OCR:
        return []

    question = _short_gaps(question)
    if category == SPATIAL:
        match = _SPATIAL_PATTERN.search(question)
        if match:
            a = _strip_quotes(match.group(1)).lower()
            b = _strip_quotes(match.group(2)).lower()
            for article in ("the ", "a ", "an "):
                a = a.removeprefix(article)
                b = b.removeprefix(article)
            if a and b and a not in _STOPWORDS and b not in _STOPWORDS:
                return [a, b]
        names = _raw_names(question)
        return names[:2] if len(names) >= 2 else None

    if category == COUNT:
        match = _COUNT_PATTERN.search(question)
        if match:
            noun = _strip_quotes(_trim_count_noun(match.group(1)))
            if _is_object_name(noun):
                return [noun]
        names = _raw_names(question)
        return names[:1] if names else None

    if category == SIZE:
        match = _SIZE_PATTERN_1.search(question) or _SIZE_PATTERN_2.search(question)
        if match:
            noun = _strip_quotes(_trim_count_noun(match.group(1)))
            if _is_object_name(noun):
                return [noun]
        names = _raw_names(question)
        return names[:1] if names else None

    return None


#: The kinds `question_kind` returns. `query_image` reports one per answer so a caller can read the matching
#: reliability (`constants.QUERY_KIND_RELIABILITY`).
YES_NO = "yes_no"
COLOUR = "colour"
POSITION = "position"
TEXT = "text"
OBJECT = "object"
OTHER = "other"

_AUX_START = re.compile(
    r"^\s*(?:is|are|was|were|do|does|did|can|could|has|have|had|will|would|should|may|might)\b", re.IGNORECASE
)
_COUNT_Q = re.compile(r"\bhow\s+many\b|\bnumber\s+of\b|\bcount\s+the\b|\btotal\s+number\b", re.IGNORECASE)
_COLOUR_Q = re.compile(r"\bcolou?rs?\b|\bcoloured\b|\bcolored\b|\bshades?\b|\bhues?\b", re.IGNORECASE)
_POSITION_Q = re.compile(
    r"^\s*where\b|\bleft\s+or\s+right\b|\bright\s+or\s+left\b|\btop\s+or\s+(?:the\s+)?bottom\b|"
    r"\bbottom\s+or\s+(?:the\s+)?top\b|\bwhich\s+(?:side|corner|part|half|quadrant|edge|direction|way)\b|"
    r"\bon\s+which\s+(?:side|corner|part|half|edge)\b|"
    r"\bin\s+which\s+(?:corner|part|half|quadrant|direction|area|region)\b|"
    r"\bfacing\b|\blocated\b|\bposition(?:ed)?\b",
    re.IGNORECASE,
)
# An either/or question is a position question when its options are places.
_WHERE = re.compile(r"^\s*where\b", re.IGNORECASE)
_PLACE_OR = re.compile(
    r"\b(?:left|right|top|bottom|upper|lower|front|back|behind|foreground|background|centre|center|middle|side|"
    r"above|below|near|far|inside|outside|up|down|upward|downward|horizontal|vertical)\b",
    re.IGNORECASE,
)
_OPEN_START = re.compile(r"^\s*(?:what|which|who|whom|whose)\b", re.IGNORECASE)
_OR = re.compile(r"\bor\b", re.IGNORECASE)
_TEXT_RE: re.Pattern[str] = re.compile(VQA_TEXT_QUESTION, re.IGNORECASE)


def question_kind(question: str) -> str:
    """What kind of answer a question asks for: yes_no, colour, count, position, text, object or other.

    Deterministic and model-free. Written and tuned on the five seen VQA sets only (VisionBench `vqa_kinds_seen.py`);
    its precision per kind on fresh round 32 is `vqa_round32.py kinds`. A `text` kind is the question the tool would
    route to OCR (`VQA_TEXT_QUESTION`), so a caller reading `text` knows an OCR reading went into the prompt.
    """
    q = question.strip()
    if _COUNT_Q.search(q):
        return COUNT
    if _AUX_START.match(q):
        if _OR.search(q):
            return POSITION if _PLACE_OR.search(q) else OTHER
        return YES_NO
    if _COLOUR_Q.search(q):
        return COLOUR
    if _WHERE.match(q):
        return POSITION
    if _TEXT_RE.search(q):
        return TEXT
    if _POSITION_Q.search(q):
        return POSITION
    if _OPEN_START.match(q):
        return OBJECT
    return OTHER


#: `query_image(verify_presence=true)`'s routing: VisionBench `wave1_q2_seen_screen._IS_THERE_RE`, `_STOP_CLAUSE_RE`
#: and `_extract_target` verbatim (the Q2 screens and the Q2-F gate's rule). Changing them needs a fresh round.
_IS_THERE_RE = re.compile(r"^\s*(?:is|are)\s+there\s+(?:(?:a|an|any)\s+)?(.+)$", re.IGNORECASE)
_STOP_CLAUSE_RE = re.compile(
    r"\s+(?:in|on|at|inside|near|behind|above|below|under|beside|next\s+to|around|along|"
    r"visible|displayed|shown|hanging|parked|lined|extending|decorating|standing|sitting|"
    r"lying|wearing|holding|attached|mounted|placed|printed|written|extending|present)\b.*$",
    re.IGNORECASE,
)


def presence_target(question: str) -> str | None:
    """The thing an "Is/Are there ...?" question asks about, or None when `verify_presence` does not apply.

    Only visual questions: one `VQA_TEXT_QUESTION` routes to OCR is left alone, as the Q2 screens left it. The
    phrase is cut at the first location or pose word ("Is there a dog on the sofa?" -> "dog"), lowercased.
    """
    q = _short_gaps(question.strip())
    if _TEXT_RE.search(q):
        return None
    m = _IS_THERE_RE.match(q)
    if not m:
        return None
    phrase = m.group(1).strip().rstrip("?.! ")
    phrase = _STOP_CLAUSE_RE.sub("", phrase).strip(" ,?.!\"'")
    if not phrase or len(phrase) < 2:
        return None
    return phrase.lower()


__all__ = [
    "COLOUR",
    "COUNT",
    "OBJECT",
    "OCR",
    "OTHER",
    "POSITION",
    "SIZE",
    "SPATIAL",
    "TEXT",
    "YES_NO",
    "classify",
    "names_for",
    "presence_target",
    "question_kind",
]
