"""ViTMatte (hustvl, Apache-2.0): trimap-based alpha matting, `detect_objects(cutouts=true)`'s edge refiner.

`alpha` is VisionBench `cutout_matting_gate.py`'s `Vit.__call__` verbatim (the slow `VitMatteImageProcessor`, float32,
trimap 0/128/255, output cropped to the input size), at the revision the gate ran. Change it and re-run the gate.
"""

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image as PILImage
from PIL.Image import Image
from transformers import VitMatteForImageMatting, VitMatteImageProcessor

from .constants import VITMATTE_MODEL, VITMATTE_REVISION


class VitMatte:
    """Wraps ViTMatte-small (Composition-1k) on CPU."""

    processor: Any
    model: Any

    def __init__(self) -> None:
        self.processor = VitMatteImageProcessor.from_pretrained(VITMATTE_MODEL, revision=VITMATTE_REVISION)
        self.model = VitMatteForImageMatting.from_pretrained(VITMATTE_MODEL, revision=VITMATTE_REVISION).eval()

    def alpha(self, image: Image, trimap: NDArray[np.float64]) -> NDArray[np.float64]:
        """Alpha in [0, 1] (not yet clipped) for `image` (RGB) over `trimap` (0 background, 0.5 unknown, 1 foreground),
        same height and width."""
        t = PILImage.fromarray(np.where(trimap == 0.5, 128, (trimap * 255)).astype(np.uint8))
        inputs = self.processor(images=image, trimaps=t, return_tensors="pt")
        with torch.no_grad():
            a = self.model(**inputs).alphas[0, 0].numpy()
        out: NDArray[np.float64] = a[: trimap.shape[0], : trimap.shape[1]].astype(np.float64)
        return out
