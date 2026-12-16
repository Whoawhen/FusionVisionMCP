"""`Moondream.query` seeds torch's generator before each image, so a sampled answer repeats (no model downloaded)."""

from typing import Any

import torch
from PIL import Image

from fusion_vision_mcp.constants import MOONDREAM_SEED
from fusion_vision_mcp.moondream import Moondream


class _Sampler:
    """Stands in for the remote model: its answer is a draw from torch's global generator, as `torch.multinomial` is."""

    def query(self, image: Any, question: str) -> dict[str, str]:
        return {"answer": f"{question} {torch.rand(1).item():.6f}"}


def _moondream() -> Moondream:
    m = Moondream.__new__(Moondream)
    m.model = _Sampler()
    return m


def test_query_repeats_on_the_same_image() -> None:
    m, img = _moondream(), Image.new("RGB", (8, 8))
    torch.manual_seed(123)
    first = m.query([img, img], "q")
    torch.manual_seed(456)
    assert m.query([img], "q") == first[:1]
    assert first[0] == first[1]  # seeded per image, not once per call


def test_query_uses_the_shipped_seed() -> None:
    torch.manual_seed(MOONDREAM_SEED)
    expected = f"q {torch.rand(1).item():.6f}"
    assert _moondream().query([Image.new("RGB", (8, 8))], "q") == [expected]
