"""`aesthetic._strip_article`: style names come back without their article and without a leading space."""

import pytest

from fusion_vision_mcp.aesthetic import _STYLE_PROMPTS, _strip_article


@pytest.mark.parametrize(
    ("prompt", "style"),
    [("a photograph", "photograph"), ("an oil painting", "oil painting"), ("an anime drawing", "anime drawing"),
     ("a 3D render", "3D render"), ("collage", "collage")],
)  # fmt: skip
def test_strip_article(prompt: str, style: str) -> None:
    assert _strip_article(prompt) == style


def test_no_style_name_starts_with_a_space() -> None:
    assert all(not _strip_article(p).startswith(" ") for p in _STYLE_PROMPTS)
