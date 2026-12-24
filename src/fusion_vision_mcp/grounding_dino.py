"""Grounding DINO: open-vocabulary detection that returns one box per instance.

Both detection heads already in this server emit regions as a *sequence*: Florence-2
decodes grounding results token by token, and Moondream's detect head generates points
until it stops. That is why both collapse instances that visually merge -- one run-on
emission covering the group. Grounding DINO instead scores a fixed set of parallel
object queries and suppresses duplicates, so overlapping instances stay separate
detections. It also carries a per-detection confidence, which a sequence head has no
equivalent of.

Ships inside the pinned `transformers`, so this costs a weights download on first use
rather than a new dependency.
"""

from typing import Any, Final

import torch
import transformers.models.grounding_dino.modeling_grounding_dino as _gd_modeling
from PIL.Image import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from fusion_vision_mcp import geometry

from .adaptive_threshold import ThresholdResult, choose_threshold
from .constants import DEFAULT_BOX_THRESHOLD, DEFAULT_GROUNDING_DINO_MODEL, model_revision
from .device import resolve_device

DEFAULT_TEXT_THRESHOLD: Final[float] = 0.25


_upstream_masks = _gd_modeling.generate_masks_with_special_tokens_and_transfer_map


def _phrase_position_ids(input_ids: torch.Tensor) -> torch.Tensor:
    """Each token's position within its phrase, the closing "." included, as transformers 4 numbered them.

    Transformers 5 rewrote this and gives the closing delimiter position 0 ("person." -> 0, 0, 0, 0 instead of
    0, 0, 1, 0), which moved scores by up to 0.05 and changed box counts on VisionBench's equivalence check
    (`transformers5_equivalence.py`, 2026-10-13). Every threshold here was measured with the old numbering.
    Ported from transformers 4.57's `generate_masks_with_special_tokens_and_transfer_map` (Apache 2.0).
    """
    batch_size, num_token = input_ids.shape
    special = torch.isin(input_ids, torch.tensor(_gd_modeling.SPECIAL_TOKENS, device=input_ids.device))
    position_ids = torch.zeros((batch_size, num_token), dtype=torch.long, device=input_ids.device)
    for row in range(batch_size):
        previous_col = 0
        for col in torch.nonzero(special[row]).flatten().tolist():
            if 0 < col < num_token - 1:
                position_ids[row, previous_col + 1 : col + 1] = torch.arange(
                    col - previous_col, device=input_ids.device
                )
            previous_col = col
    return position_ids


def _masks_and_positions(input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    attention_mask, _ = _upstream_masks(input_ids)  # type: ignore[arg-type]
    return attention_mask, _phrase_position_ids(input_ids)


_gd_modeling.generate_masks_with_special_tokens_and_transfer_map = _masks_and_positions  # type: ignore[assignment]

_upstream_sine = getattr(_gd_modeling, "encode_sinusoidal_position_embedding", None)


def _float_sine(pos_tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    """Transformers 5's sine embedding casts its result to the input's dtype, so the integer text position ids came
    back as 0s and 1s (position 1's embedding became 0, 1, 0, 0, ...). Transformers 4 returned floats."""
    if not pos_tensor.is_floating_point():
        pos_tensor = pos_tensor.float()
    return _upstream_sine(pos_tensor, *args, **kwargs)  # type: ignore[misc,no-any-return]


if _upstream_sine is not None:  # transformers 4 has `get_sine_pos_embed` instead, which returns floats
    _gd_modeling.encode_sinusoidal_position_embedding = _float_sine


class GroundingDino:
    """Wraps Grounding DINO for open-vocabulary object detection."""

    device: str
    torch_dtype: torch.dtype
    model: Any
    processor: Any

    def __init__(self, model_id: str = DEFAULT_GROUNDING_DINO_MODEL, device: str | None = None) -> None:
        self.device = resolve_device(device)
        # Full precision on every device. Transformers' Grounding DINO builds float32
        # tensors inside its text encoder, so half precision fails on CUDA ("mat1 and mat2
        # must have the same dtype"); it never ran there until VisionBench's first GPU run
        # (2026-10-03). The model is small, and float32 keeps scores, and so the 0.35 and
        # 0.15 thresholds, the same as on CPU.
        self.torch_dtype = torch.float32

        # use_fast=False: transformers 5 defaults to the fast (torchvision) image processor, which resizes
        # differently; every threshold here was measured through the slow one (equivalence check, 2026-10-13).
        revision = model_revision(model_id)
        self.processor = AutoProcessor.from_pretrained(
            model_id, revision=revision, trust_remote_code=False, use_fast=False
        )
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id, revision=revision, trust_remote_code=False, dtype=self.torch_dtype
        ).to(self.device)
        self.model.eval()

    #: One shared implementation in `geometry`; `inspection` used to carry a second copy.
    _iou = staticmethod(geometry.box_iou)

    @staticmethod
    def _envelope_indices(bboxes: list[list[float]]) -> set[int]:
        """Indices of group boxes among the detections; see `geometry.envelope_indices`."""
        return geometry.envelope_indices(bboxes)

    @staticmethod
    def _as_prompt(object_name: str) -> str:
        """Grounding DINO expects a lowercase, period-terminated phrase."""
        text = object_name.strip().lower()
        return text if text.endswith(".") else f"{text}."

    def detect_objects(
        self,
        images: list[Image],
        object_name: str,
        threshold: float = DEFAULT_BOX_THRESHOLD,
        text_threshold: float = DEFAULT_TEXT_THRESHOLD,
        drop_group_box: bool = True,
        adaptive_threshold: bool = True,
        candidates_floor: float | None = None,
    ) -> list[dict[str, Any]]:
        """Locate every instance of a named object, one entry per image.

        Returns `bboxes` ([x1, y1, x2, y2] in image pixels), `points` (box centres),
        `labels`, `scores` and `count`, all index-aligned. Unlike the sequence heads,
        `count` here is a genuine tally of separate detections rather than however many
        regions a decoder happened to emit before stopping.

        `drop_group_box` discards detections drawn around the whole arrangement rather
        than around one instance, reported as `group_boxes_dropped`. Set it false to
        see the raw detections, including any envelope.

        `adaptive_threshold` (default True) enables automatic threshold selection.
        When enabled, the model runs once with a minimal threshold to collect all
        raw scores, then `choose_threshold` selects a conservative floor based on
        the score distribution's "confidence cliff". The result includes an
        `adaptive_threshold` field with the selected threshold, whether it was used,
        confidence, and reason.

        `candidates_floor`, when set, adds `candidates_below`: every raw box scoring at least
        the floor but under `threshold` that was not returned, as `{box, score}` from the
        highest score down. `count_objects` reads it for `possibly_more`; it costs no extra pass.
        """
        prompt = self._as_prompt(object_name)
        results = []
        for img in images:
            with img.convert("RGB") as rgb:
                inputs = self.processor(images=rgb, text=prompt, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    outputs = self.model(**inputs)

                # Run post-processing with a minimal threshold to get ALL raw scores
                # (0.0 is the absolute floor; the processor will still filter at some internal level)
                processed = self.processor.post_process_grounded_object_detection(
                    outputs,
                    inputs["input_ids"],
                    threshold=0.0,
                    text_threshold=text_threshold,
                    target_sizes=[(rgb.height, rgb.width)],
                )[0]

                raw_bboxes = [[float(v) for v in box] for box in processed["boxes"].tolist()]
                raw_scores = [float(s) for s in processed["scores"].tolist()]
                # `text_labels` is the phrase each box matched; older builds only carry
                # `labels`. Fall back rather than failing on a key name.
                labels = processed.get("text_labels") or processed.get("labels") or [object_name] * len(raw_bboxes)
                labels = [str(label) for label in labels]

                # Compute adaptive threshold from raw scores
                threshold_result: ThresholdResult | None = None
                if adaptive_threshold and raw_scores:
                    threshold_result = choose_threshold(raw_scores, base_threshold=threshold)
                    effective_threshold = threshold_result.threshold
                else:
                    effective_threshold = threshold

                # Filter by the effective threshold
                keep_scores = [i for i, s in enumerate(raw_scores) if s >= effective_threshold]
                bboxes = [raw_bboxes[i] for i in keep_scores]
                scores = [raw_scores[i] for i in keep_scores]
                labels = [labels[i] for i in keep_scores]

                envelopes = self._envelope_indices(bboxes) if drop_group_box else set()
                keep = [i for i in range(len(bboxes)) if i not in envelopes]
                returned = {keep_scores[i] for i in keep}
                bboxes = [bboxes[i] for i in keep]
                scores = [scores[i] for i in keep]
                labels = [labels[i] for i in keep]

                result = {
                    "count": len(bboxes),
                    "bboxes": bboxes,
                    "points": [[(x1 + x2) / 2, (y1 + y2) / 2] for x1, y1, x2, y2 in bboxes],
                    "labels": labels,
                    "scores": scores,
                    "group_boxes_dropped": len(envelopes),
                }
                if candidates_floor is not None:
                    below = [
                        i for i, s in enumerate(raw_scores) if candidates_floor <= s < threshold and i not in returned
                    ]
                    result["candidates_below"] = [
                        {"box": raw_bboxes[i], "score": raw_scores[i]}
                        for i in sorted(below, key=lambda i: -raw_scores[i])
                    ]
                if threshold_result is not None:
                    result["adaptive_threshold"] = {
                        "threshold": threshold_result.threshold,
                        "used": threshold_result.used,
                        "confidence": threshold_result.confidence,
                        "reason": threshold_result.reason,
                        "base_threshold": threshold,
                        "raw_detection_count": len(raw_bboxes),
                    }
                results.append(result)
        return results
