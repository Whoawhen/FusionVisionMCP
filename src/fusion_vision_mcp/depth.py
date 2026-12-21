"""Depth Anything V2 Small (HKU / TikTok, Apache-2.0): relative depth, `estimate_depth`'s model.

`inverse_depth` is VisionBench `depth_stage0.py`'s pipeline verbatim (`AutoImageProcessor` + `AutoModelForDepthEstimation`
at `DEPTH_REVISION`, float32, CPU, the processor's default size; `predicted_depth` resized to the image with torch
bicubic interpolation). Stage 0 (rules `51eea02`, result `46ca9c9`, DIODE val 771): the nearer of two pixels whose true
depths differ by 25%+ got more predicted inverse depth 90.3% of the time (indoor 95.8, outdoor 86.3); DPT-Hybrid 89.7.
The user chose it over Stage 0's tie-break (2026-12-20). Change it and re-run Stage 0.
"""

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL.Image import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from .constants import DEPTH_MODEL, DEPTH_REVISION


class DepthAnything:
    """Wraps Depth Anything V2 Small on CPU."""

    processor: Any
    model: Any

    def __init__(self) -> None:
        self.processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL, revision=DEPTH_REVISION)
        self.model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL, revision=DEPTH_REVISION).eval()

    def inverse_depth(self, image: Image) -> NDArray[np.float32]:
        """Relative inverse depth (larger = nearer; no unit, no fixed scale) at the image's own size, height x width."""
        rgb = image.convert("RGB")
        inputs = self.processor(images=rgb, return_tensors="pt")
        with torch.no_grad():
            out = self.model(**inputs).predicted_depth
        pred = torch.nn.functional.interpolate(
            out[:, None].float(), size=(rgb.height, rgb.width), mode="bicubic", align_corners=False
        )[0, 0].numpy()
        result: NDArray[np.float32] = pred.astype(np.float32)
        return result
