"""SAM2-backed segmentation: turns a bounding box into the object's silhouette."""

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL.Image import Image
from transformers import Sam2Model, Sam2Processor

from .constants import DEFAULT_SAM2_MODEL, model_revision
from .device import resolve_device


class Sam2:
    """Wraps SAM2 for prompted segmentation.

    Florence-2 locates objects but only as bounding boxes, which cannot say
    whether two things touch: any two boxes overlap as soon as one object is in
    front of another. Segmentation gives the actual silhouette, which is what the
    measurements in `geometry` need.
    """

    device: str
    torch_dtype: torch.dtype
    model: Any
    processor: Any

    def __init__(self, model_id: str = DEFAULT_SAM2_MODEL, device: str | None = None) -> None:
        self.device = resolve_device(device)
        self.torch_dtype = torch.float32 if self.device == "cpu" else torch.float16

        revision = model_revision(model_id)
        self.processor = Sam2Processor.from_pretrained(model_id, revision=revision)
        model = Sam2Model.from_pretrained(model_id, revision=revision, dtype=self.torch_dtype)
        self.model = model.to(self.device)  # type: ignore[arg-type]
        self.model.eval()

    def segment(self, image: Image, boxes: list[list[int]]) -> list[NDArray[np.bool_]]:
        """Return one mask per input box, on the image's own pixel grid.

        SAM2 proposes several candidate masks per box; the one it scores highest
        is kept. Candidate logits are upscaled before thresholding rather than
        after, so the boundary follows the object rather than the decode grid.
        """
        if not boxes:
            return []

        with image.convert("RGB") as rgb:
            inputs = self.processor(images=rgb, input_boxes=[boxes], return_tensors="pt").to(
                self.device, self.torch_dtype
            )
            with torch.no_grad():
                outputs = self.model(**inputs)

            masks: list[NDArray[np.bool_]] = []
            for index in range(len(boxes)):
                best = int(outputs.iou_scores[0, index].argmax())
                logits = outputs.pred_masks[0, index, best][None, None]
                upscaled = torch.nn.functional.interpolate(
                    logits.float(), size=(rgb.height, rgb.width), mode="bilinear", align_corners=False
                )
                masks.append((upscaled[0, 0] > 0).cpu().numpy())
            return masks

    def segment_prompt(
        self,
        image: Image,
        points: list[list[float]] | None = None,
        labels: list[int] | None = None,
        box: list[int] | None = None,
    ) -> tuple[NDArray[np.bool_], float]:
        """One object's mask from clicks and/or a box, with no name: `points` ([x, y] pixels) with `labels` (1 = on
        the object, 0 = not on it), `box` ([x1, y1, x2, y2]), or both. Returns (mask on the image's grid, SAM2's own
        predicted IoU for it). The candidate SAM2 scores highest is kept, and upscaled before thresholding, as in
        `segment`."""
        if not points and box is None:
            raise ValueError("give points, a box, or both")
        kwargs: dict[str, Any] = {}
        if points:
            kwargs["input_points"] = [[[list(map(float, p)) for p in points]]]
            kwargs["input_labels"] = [[list(labels if labels is not None else [1] * len(points))]]
        if box is not None:
            kwargs["input_boxes"] = [[list(box)]]
        with image.convert("RGB") as rgb:
            inputs = self.processor(images=rgb, return_tensors="pt", **kwargs).to(self.device, self.torch_dtype)
            with torch.no_grad():
                outputs = self.model(**inputs)
            best = int(outputs.iou_scores[0, 0].argmax())
            logits = outputs.pred_masks[0, 0, best][None, None]
            upscaled = torch.nn.functional.interpolate(
                logits.float(), size=(rgb.height, rgb.width), mode="bilinear", align_corners=False
            )
            return (upscaled[0, 0] > 0).cpu().numpy(), float(outputs.iou_scores[0, 0, best])
