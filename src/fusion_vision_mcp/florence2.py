"""Florence-2 wrapper: runs task prompts and parses the answers into captions, boxes and labels."""

import json
from typing import Any

import torch
from PIL.Image import Image
from transformers import AutoProcessor, Florence2ForConditionalGeneration

from fusion_vision_mcp import device as device_module
from fusion_vision_mcp.constants import CaptionLevel, model_revision


class Florence2:
    """Runs Microsoft's Florence-2 image tasks through Transformers."""

    def __init__(self, model_id: str, device: str | None = None) -> None:
        self.device = device_module.resolve_device(device)
        # Both dtypes are half precision (accurate with lower memory): bfloat16 on CPU, float16 elsewhere.
        self.torch_dtype = torch.bfloat16 if self.device == "cpu" else torch.float16
        # Pin the downloaded repository revision.
        revision = model_revision(model_id)
        self.model = Florence2ForConditionalGeneration.from_pretrained(
            model_id,
            revision=revision,
            dtype=self.torch_dtype,  # Half precision was measured as accurate and saves memory.
            attn_implementation="sdpa",  # Measured attention implementation.
        ).to(self.device)  # type: ignore[arg-type]
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            revision=revision,
            # Security: --model can name any repository, and leaving this unset may prompt on stdin (the MCP channel).
            trust_remote_code=False,
            use_fast=False,  # The fast image processor resizes differently.
            clean_up_tokenization_spaces=True,  # Controls spacing in returned text.
            # Required in Transformers 5 or clean_up_tokenization_spaces is ignored.
            clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output=True,
        )

    def _run(self, task: str, images: list[Image], text: str | None = None) -> list[Any]:
        if not images:
            return []

        prompt = task if text is None else task + text
        results: list[Any] = []
        for image in images:
            rgb = image.convert("RGB")
            inputs = self.processor(text=prompt, images=rgb, return_tensors="pt")
            inputs = inputs.to(self.device, self.torch_dtype)
            generated = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3,
                do_sample=False,
            )
            decoded = self.processor.batch_decode(generated, skip_special_tokens=False)[0]
            parsed = self.processor.post_process_generation(
                decoded,
                task=task,
                image_size=(rgb.width, rgb.height),
            )
            results.append(parsed[task])
        return results

    def generate(self, prompt: str, images: list[Image]) -> list[str]:
        """Runs the whole prompt as the task and returns one reply per image."""
        replies: list[str] = []
        for parsed in self._run(prompt, images):
            if isinstance(parsed, str):
                replies.append(parsed.strip())
            else:
                replies.append(json.dumps(parsed))
        return replies

    def generate_structured(
        self,
        task: str,
        images: list[Image],
        text: str | None = None,
    ) -> list[dict[str, Any]]:
        """Runs a structured task and returns the parsed result for each image."""
        return self._run(task, images, text)

    def ocr(self, images: list[Image]) -> list[str]:
        """Reads plain text from each image."""
        return self.generate("<OCR>", images)

    def caption(self, images: list[Image], level: CaptionLevel = CaptionLevel.NORMAL) -> list[str]:
        """Writes a prose caption at the requested detail level for each image."""
        return self.generate(level.value, images)

    def dense_region_caption(self, images: list[Image]) -> list[dict[str, Any]]:
        """Produces dense region boxes and labels for each image."""
        return self.generate_structured("<DENSE_REGION_CAPTION>", images)

    def ocr_with_regions(self, images: list[Image]) -> list[dict[str, Any]]:
        """Reads text and adds axis-aligned boxes around the quadrilateral regions."""
        results = self.generate_structured("<OCR_WITH_REGION>", images)
        output: list[dict[str, Any]] = []
        for result in results:
            quad_boxes = result.get("quad_boxes")
            labels = result.get("labels")
            if quad_boxes is None:
                quad_boxes = []
            if labels is None:
                labels = []
            bboxes: list[list[float]] = []
            for quad in quad_boxes:
                xs = [quad[i] for i in range(0, 8, 2)]
                ys = [quad[i] for i in range(1, 8, 2)]
                bboxes.append([min(xs), min(ys), max(xs), max(ys)])
            output.append({"quad_boxes": quad_boxes, "bboxes": bboxes, "labels": labels})
        return output

    def detect_objects(
        self,
        images: list[Image],
        object_name: str,
        exclude_full_frame: bool = False,
    ) -> list[dict[str, Any]]:
        """Locates named objects and returns pixel boxes, centres and labels.

        On an empty picture Florence-2 tends to return one box around the whole frame,
        so `exclude_full_frame=True` lets a caller get "nothing found". It is off by
        default because a close-up can really fill the frame.
        """
        results = self.generate_structured(
            "<CAPTION_TO_PHRASE_GROUNDING>",
            images,
            text=object_name,
        )
        output: list[dict[str, Any]] = []
        for image, result in zip(images, results, strict=True):
            bboxes = result.get("bboxes") or []
            labels = result.get("labels") or []
            if exclude_full_frame:
                kept_bboxes: list[list[float]] = []
                kept_labels: list[Any] = []
                image_area = image.width * image.height
                for box, label in zip(bboxes, labels, strict=True):
                    if image_area == 0:
                        kept_bboxes.append(box)
                        kept_labels.append(label)
                        continue
                    x1, y1, x2, y2 = box
                    width = max(0.0, float(x2) - float(x1))
                    height = max(0.0, float(y2) - float(y1))
                    # Must match `query_policy.FULL_FRAME_AREA_RATIO`.
                    if (width * height) / image_area >= 0.98:
                        continue
                    kept_bboxes.append(box)
                    kept_labels.append(label)
                bboxes = kept_bboxes
                labels = kept_labels
            points = [[(float(box[0]) + float(box[2])) / 2, (float(box[1]) + float(box[3])) / 2] for box in bboxes]
            output.append({"bboxes": bboxes, "points": points, "labels": labels})
        return output
