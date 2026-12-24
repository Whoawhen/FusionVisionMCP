"""Unit tests for the VQA question classifier and name extractor.

Pure-Python, no models: pins ``classify`` and ``names_for`` against the
question wordings the cross-check routes to a measurement, plus the negative
controls (no category, or a category whose names can't be parsed -> None).
"""

import time

import pytest

from fusion_vision_mcp.params import MAX_QUESTION_CHARS
from fusion_vision_mcp.question import COUNT, OCR, SIZE, SPATIAL, classify, names_for, presence_target, question_kind


class TestClassify:
    def test_count_question(self) -> None:
        assert classify("How many people are in this image?") == COUNT

    def test_spatial_touch_question(self) -> None:
        assert classify("Does the hand touch the shield?") == SPATIAL

    def test_spatial_contain_question(self) -> None:
        assert classify("Is the cup inside the box?") == SPATIAL

    def test_ocr_watermark_question(self) -> None:
        assert classify("What does the watermark say, exactly?") == OCR

    def test_open_ended_judgment_has_no_category(self) -> None:
        """Negative control: 'describe the mood' is a judgment, not measurable."""
        assert classify("Describe the mood of this image.") is None

    def test_count_takes_precedence_over_spatial_keyword(self) -> None:
        """'how many ... between' must classify as count, not spatial."""
        assert classify("How many fingers are between the hands?") == COUNT


class TestNamesFor:
    def test_spatial_quoted_names(self) -> None:
        names = names_for(SPATIAL, 'Does "hand" touch "shield"?')
        assert names == ["hand", "shield"]

    def test_spatial_plain_pattern_names(self) -> None:
        names = names_for(SPATIAL, "Does the hand touch the shield?")
        assert names == ["hand", "shield"]

    def test_spatial_single_name_returns_none(self) -> None:
        """Negative control: only one name parseable -> omit (need two)."""
        assert names_for(SPATIAL, "Does the hand touch something?") is None

    def test_count_quoted_name(self) -> None:
        assert names_for(COUNT, 'How many "cats"?') == ["cats"]

    def test_count_plain_pattern_name(self) -> None:
        assert names_for(COUNT, "How many dogs are in this image?") == ["dogs"]

    def test_count_no_name_returns_none(self) -> None:
        """Negative control: 'how many are there' with no noun -> omit."""
        assert names_for(COUNT, "How many are there?") is None

    def test_ocr_needs_no_names(self) -> None:
        assert names_for(OCR, "What does the text say?") == []

    def test_no_category_returns_none(self) -> None:
        assert names_for("nonexistent", "anything") is None


class TestCountNouns:
    @pytest.mark.parametrize(
        ("question", "names"),
        [
            ("How many matching pink vases stand on the mantelpiece?", ["matching pink vases"]),
            ("How many heraldic figures appear inside the top shield?", ["heraldic figures"]),
            ("How many image panels are shown side by side?", ["image panels"]),
            ("How many photo thumbnails are displayed along the right edge?", ["photo thumbnails"]),
            ("How many standing figures are there?", ["standing figures"]),
            ("How many inside doors are visible?", ["inside doors"]),
            ("How many red dogs are in this image?", ["red dogs"]),
            # Verbs that are also nouns end the noun only where a verb would.
            ("How many red cross symbols are on the flag?", ["red cross symbols"]),
            ("How many stand mixers are on the counter?", ["stand mixers"]),
            ("How many rest stops are listed on the sign?", ["rest stops"]),
            ("How many lines cross the river?", ["lines"]),
            ("How many stones form a circle?", ["stones"]),
            ("How many hedges border the garden?", ["hedges"]),
            ("How many pencils lie together?", ["pencils"]),
            ("How many people sit?", ["people"]),
        ],
    )
    def test_names(self, question: str, names: list[str]) -> None:
        assert names_for(COUNT, question) == names

    def test_picture_word_alone_is_not_a_name(self) -> None:
        assert names_for(COUNT, "How many are in this image?") is None
        assert names_for(COUNT, "How many images are there?") is not None
        assert names_for(COUNT, "How many image are shown?") is None


@pytest.mark.parametrize("start", ["is the ", "how many ", "what is the ", "is there a ", ""])
@pytest.mark.parametrize("filler", [" ", "\n", " \t", "a ", "in ", "touching ", "how many "])
@pytest.mark.parametrize("end", ["", "!", "\n!"])
def test_the_longest_question_is_parsed_quickly(start: str, filler: str, end: str) -> None:
    """A run of spaces made the spatial pattern take 90 s at this length."""
    text = (start + filler * MAX_QUESTION_CHARS)[: MAX_QUESTION_CHARS - len(end)] + end
    begun = time.perf_counter()
    classify(text)
    question_kind(text)
    presence_target(text)
    for category in (SPATIAL, COUNT, SIZE):
        names_for(category, text)
    assert time.perf_counter() - begun < 2


def test_extra_spaces_do_not_change_the_names() -> None:
    assert names_for(SPATIAL, "Does the  hand   touch the    shield?") == ["hand", "shield"]
    assert presence_target("Is there  a   dog  on the sofa?") == "dog"
