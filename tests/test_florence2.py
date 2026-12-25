from dataclasses import dataclass, field
from typing import Any

import pytest
import torch
from PIL import Image

import fusion_vision_mcp.florence2 as florence_module
from fusion_vision_mcp.constants import CaptionLevel
from fusion_vision_mcp.florence2 import Florence2


class FakeBatch(dict[str, Any]):
    def __init__(self, input_ids: torch.Tensor, pixel_values: torch.Tensor) -> None:
        super().__init__(input_ids=input_ids, pixel_values=pixel_values)
        self.to_calls: list[tuple[str, torch.dtype]] = []
        self.moved_batch: FakeBatch | None = None

    def to(self, device: str, dtype: torch.dtype) -> "FakeBatch":
        self.to_calls.append((device, dtype))
        moved = FakeBatch(
            input_ids=self["input_ids"] + 1,
            pixel_values=self["pixel_values"] + 1.0,
        )
        self.moved_batch = moved
        return moved


class FakeModel:
    def __init__(self) -> None:
        self.from_pretrained_args: tuple[Any, ...] = ()
        self.from_pretrained_kwargs: dict[str, Any] = {}
        self.to_calls: list[str] = []
        self.generate_calls: list[dict[str, Any]] = []
        self.generated_outputs: list[list[list[int]]] = []

    def to(self, device: str) -> "FakeModel":
        self.to_calls.append(device)
        return self

    def generate(self, **kwargs: Any) -> list[list[int]]:
        self.generate_calls.append(kwargs)
        output = [[len(self.generate_calls), 2, 3]]
        self.generated_outputs.append(output)
        return output


class FakeProcessor:
    def __init__(self) -> None:
        self.from_pretrained_args: tuple[Any, ...] = ()
        self.from_pretrained_kwargs: dict[str, Any] = {}
        self.calls: list[dict[str, Any]] = []
        self.batches: list[FakeBatch] = []
        self.batch_decode_calls: list[tuple[object, bool]] = []
        self.post_process_calls: list[tuple[str, str, tuple[int, int]]] = []
        self.decoded_queue: list[str] = []
        self.decoded = "</s><s>plain text</s>"
        self.parsed_queue: list[Any] = []
        self.parsed: Any = None
        self.raw_post_process_return: dict[str, Any] | None = None

    def __call__(self, **kwargs: Any) -> FakeBatch:
        self.calls.append(kwargs)
        batch = FakeBatch(
            input_ids=torch.tensor([[len(self.calls)]]),
            pixel_values=torch.tensor([[[float(len(self.calls))]]]),
        )
        self.batches.append(batch)
        return batch

    def batch_decode(self, sequences: object, skip_special_tokens: bool) -> list[str]:
        self.batch_decode_calls.append((sequences, skip_special_tokens))
        text = self.decoded_queue.pop(0) if self.decoded_queue else self.decoded
        return [text, "ignored-second-sequence"]

    def post_process_generation(
        self,
        text: str,
        task: str,
        image_size: tuple[int, int],
    ) -> dict[str, Any]:
        self.post_process_calls.append((text, task, image_size))
        if self.raw_post_process_return is not None:
            return self.raw_post_process_return
        if self.parsed_queue:
            return {task: self.parsed_queue.pop(0)}
        if self.parsed is not None:
            return {task: self.parsed}
        return {task: text}


@dataclass
class WrapperHarness:
    wrapper: Florence2
    model: FakeModel
    processor: FakeProcessor
    resolve_device_calls: list[str | None] = field(default_factory=list)


def make_wrapper(
    monkeypatch: pytest.MonkeyPatch,
    *,
    model_id: str = "test/model",
    device: str | None = None,
    resolved_device: str = "cpu",
    revision: str = "rev-pinned",
) -> WrapperHarness:
    model = FakeModel()
    processor = FakeProcessor()
    resolve_device_calls: list[str | None] = []

    class FakeModelLoader:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> FakeModel:
            model.from_pretrained_args = args
            model.from_pretrained_kwargs = kwargs
            return model

    class FakeProcessorLoader:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> FakeProcessor:
            processor.from_pretrained_args = args
            processor.from_pretrained_kwargs = kwargs
            return processor

    def fake_resolve_device(explicit: str | None = None) -> str:
        resolve_device_calls.append(explicit)
        return resolved_device

    monkeypatch.setattr(florence_module, "Florence2ForConditionalGeneration", FakeModelLoader)
    monkeypatch.setattr(florence_module, "AutoProcessor", FakeProcessorLoader)
    monkeypatch.setattr(florence_module.device_module, "resolve_device", fake_resolve_device)
    monkeypatch.setattr(florence_module, "model_revision", lambda mid: revision if mid == model_id else "unexpected")

    wrapper = Florence2(model_id, device=device)
    return WrapperHarness(
        wrapper=wrapper,
        model=model,
        processor=processor,
        resolve_device_calls=resolve_device_calls,
    )


@pytest.mark.parametrize(
    ("requested_device", "resolved_device", "expected_dtype"),
    [
        (None, "cpu", torch.bfloat16),
        ("cuda:1", "cuda:1", torch.float16),
        ("mps", "mps", torch.float16),
    ],
)
def test_constructor_arguments_and_attributes(
    monkeypatch: pytest.MonkeyPatch,
    requested_device: str | None,
    resolved_device: str,
    expected_dtype: torch.dtype,
) -> None:
    harness = make_wrapper(
        monkeypatch,
        model_id="org/florence-test",
        device=requested_device,
        resolved_device=resolved_device,
        revision="abc123",
    )

    assert harness.resolve_device_calls == [requested_device]
    assert harness.wrapper.device == resolved_device
    assert harness.wrapper.torch_dtype == expected_dtype
    assert harness.wrapper.model is harness.model
    assert harness.wrapper.processor is harness.processor
    assert harness.model.to_calls == [resolved_device]

    assert harness.model.from_pretrained_args == ("org/florence-test",)
    assert harness.model.from_pretrained_kwargs == {
        "revision": "abc123",
        "dtype": expected_dtype,
        "attn_implementation": "sdpa",
    }

    assert harness.processor.from_pretrained_args == ("org/florence-test",)
    assert harness.processor.from_pretrained_kwargs == {
        "revision": "abc123",
        "trust_remote_code": False,
        "use_fast": False,
        "clean_up_tokenization_spaces": True,
        "clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output": True,
    }


@pytest.mark.parametrize(
    ("resolved_device", "expected_dtype"),
    [("cpu", torch.bfloat16), ("cuda:0", torch.float16)],
)
def test_batch_moved_to_device_and_dtype_and_exact_generate_args(
    monkeypatch: pytest.MonkeyPatch,
    resolved_device: str,
    expected_dtype: torch.dtype,
) -> None:
    harness = make_wrapper(monkeypatch, resolved_device=resolved_device)
    image = Image.new("RGB", (640, 200))

    harness.wrapper.generate("<OD>", [image])

    assert len(harness.processor.calls) == 1
    assert set(harness.processor.calls[0].keys()) == {"text", "images", "return_tensors"}
    assert harness.processor.calls[0]["text"] == "<OD>"
    assert harness.processor.calls[0]["return_tensors"] == "pt"

    assert len(harness.processor.batches) == 1
    batch = harness.processor.batches[0]
    assert batch.to_calls == [(resolved_device, expected_dtype)]
    assert batch.moved_batch is not None

    assert len(harness.model.generate_calls) == 1
    gen_kwargs = harness.model.generate_calls[0]
    assert set(gen_kwargs.keys()) == {
        "input_ids",
        "pixel_values",
        "max_new_tokens",
        "num_beams",
        "do_sample",
    }
    assert gen_kwargs["input_ids"] is batch.moved_batch["input_ids"]
    assert gen_kwargs["pixel_values"] is batch.moved_batch["pixel_values"]
    assert gen_kwargs["max_new_tokens"] == 1024
    assert gen_kwargs["num_beams"] == 3
    assert gen_kwargs["do_sample"] is False

    assert harness.processor.batch_decode_calls == [(harness.model.generated_outputs[0], False)]


def test_several_images_non_rgb_non_square_and_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = make_wrapper(monkeypatch)
    images = [
        Image.new("RGBA", (640, 200), (1, 2, 3, 4)),
        Image.new("L", (31, 17), 7),
        Image.new("CMYK", (12, 9), (1, 2, 3, 4)),
        Image.new("P", (15, 25), 2),
        Image.new("1", (8, 14), 1),
        Image.new("RGB", (20, 10), (5, 6, 7)),
    ]
    originals = [image.copy() for image in images]
    harness.processor.decoded_queue = [f"  answer-{i}  " for i in range(len(images))]

    result = harness.wrapper.generate("<OD>", images)

    assert result == [f"answer-{i}" for i in range(len(images))]
    assert [call["text"] for call in harness.processor.calls] == ["<OD>"] * len(images)
    assert [call["images"].mode for call in harness.processor.calls] == ["RGB"] * len(images)
    assert [call["images"].size for call in harness.processor.calls] == [
        (640, 200),
        (31, 17),
        (12, 9),
        (15, 25),
        (8, 14),
        (20, 10),
    ]
    assert [size for _, _, size in harness.processor.post_process_calls] == [
        (640, 200),
        (31, 17),
        (12, 9),
        (15, 25),
        (8, 14),
        (20, 10),
    ]
    assert [batch.to_calls for batch in harness.processor.batches] == [[("cpu", torch.bfloat16)] for _ in images]
    assert len(harness.model.generate_calls) == len(images)

    for image, original in zip(images, originals, strict=True):
        assert image.mode == original.mode
        assert image.size == original.size
        assert image.tobytes() == original.tobytes()
        image.getpixel((0, 0))


def test_empty_input_does_not_call_model(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = make_wrapper(monkeypatch)
    assert harness.wrapper.generate("<OD>", []) == []
    assert harness.wrapper.generate_structured("<OD>", []) == []
    assert harness.wrapper.ocr([]) == []
    assert harness.wrapper.caption([]) == []
    assert harness.wrapper.dense_region_caption([]) == []
    assert harness.wrapper.ocr_with_regions([]) == []
    assert harness.wrapper.detect_objects([], "car") == []
    assert harness.model.generate_calls == []
    assert harness.processor.calls == []


def test_missing_task_key_and_library_errors_propagate(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = make_wrapper(monkeypatch)
    image = Image.new("RGB", (20, 10))
    harness.processor.raw_post_process_return = {"<OTHER>": "value"}

    with pytest.raises(KeyError):
        harness.wrapper.generate("<OD>", [image])

    def raise_value_error(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise ValueError("Invalid task prompt")

    monkeypatch.setattr(harness.processor, "post_process_generation", raise_value_error)
    with pytest.raises(ValueError, match="Invalid task prompt"):
        harness.wrapper.generate("<OD> cars", [image])


def test_generate_ocr_and_caption_levels(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = make_wrapper(monkeypatch)
    image = Image.new("RGB", (640, 200))

    harness.processor.decoded = "  hello world \n"
    assert harness.wrapper.generate("<OD>", [image]) == ["hello world"]
    assert harness.processor.post_process_calls[-1] == ("  hello world \n", "<OD>", (640, 200))

    harness.processor.parsed = {"bboxes": [], "labels": []}
    assert harness.wrapper.generate("<OD>", [image]) == ['{"bboxes": [], "labels": []}']
    harness.processor.parsed = None

    harness.processor.decoded = "</s><s>car<loc_100><loc_200><loc_500><loc_700></s>"
    assert harness.wrapper.generate("<CAPTION_TO_PHRASE_GROUNDING>a red car", [image]) == [
        "</s><s>car<loc_100><loc_200><loc_500><loc_700></s>"
    ]
    assert harness.processor.calls[-1]["text"] == "<CAPTION_TO_PHRASE_GROUNDING>a red car"
    assert harness.processor.post_process_calls[-1][1] == "<CAPTION_TO_PHRASE_GROUNDING>a red car"

    harness.processor.decoded = "  Alice  "
    assert harness.wrapper.ocr([image]) == ["Alice"]
    assert harness.processor.calls[-1]["text"] == "<OCR>"
    assert harness.processor.post_process_calls[-1][1] == "<OCR>"

    harness.processor.decoded = "  a flower  "
    assert harness.wrapper.caption([image]) == ["a flower"]
    assert harness.processor.calls[-1]["text"] == CaptionLevel.NORMAL.value
    assert harness.processor.post_process_calls[-1][1] == "<CAPTION>"

    assert harness.wrapper.caption([image], CaptionLevel.DETAILED) == ["a flower"]
    assert harness.processor.calls[-1]["text"] == CaptionLevel.DETAILED.value
    assert harness.processor.post_process_calls[-1][1] == "<DETAILED_CAPTION>"

    assert harness.wrapper.caption([image], CaptionLevel.MORE_DETAILED) == ["a flower"]
    assert harness.processor.calls[-1]["text"] == CaptionLevel.MORE_DETAILED.value
    assert harness.processor.post_process_calls[-1][1] == "<MORE_DETAILED_CAPTION>"


def test_structured_tasks_extra_text_and_dense_region_caption(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = make_wrapper(monkeypatch)
    image = Image.new("RGB", (640, 200))
    payload = {"bboxes": [[1, 2, 3, 4]], "labels": ["car"]}
    harness.processor.parsed = payload

    assert harness.wrapper.generate_structured("<OD>", [image]) == [payload]
    assert harness.processor.calls[-1]["text"] == "<OD>"
    assert harness.processor.post_process_calls[-1][1] == "<OD>"

    assert harness.wrapper.generate_structured("<OD>", [image], "cars") == [payload]
    assert harness.processor.calls[-1]["text"] == "<OD>cars"
    assert harness.processor.post_process_calls[-1][1] == "<OD>"
    assert harness.processor.post_process_calls[-1][2] == (640, 200)

    # Confirm generate_structured does not double-unwrap a nested dict with the same key.
    nested = {"<OD>": {"inner": 1}}
    harness.processor.parsed = nested
    assert harness.wrapper.generate_structured("<OD>", [image]) == [nested]

    dense_payload = {"bboxes": [[5, 6, 7, 8]], "labels": ["red flower"]}
    harness.processor.parsed = dense_payload
    assert harness.wrapper.dense_region_caption([image]) == [dense_payload]
    assert harness.processor.calls[-1]["text"] == "<DENSE_REGION_CAPTION>"
    assert harness.processor.post_process_calls[-1][1] == "<DENSE_REGION_CAPTION>"


def test_ocr_with_regions_normal_none_and_missing_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = make_wrapper(monkeypatch)
    image = Image.new("RGB", (100, 50))
    harness.processor.parsed = {
        "quad_boxes": [[12, 18, 35, 22, 30, 44, 8, 39]],
        "labels": ["Alice"],
    }
    res = harness.wrapper.ocr_with_regions([image])
    assert harness.processor.calls[-1]["text"] == "<OCR_WITH_REGION>"
    assert harness.processor.post_process_calls[-1][1] == "<OCR_WITH_REGION>"
    assert res == [
        {
            "quad_boxes": [[12, 18, 35, 22, 30, 44, 8, 39]],
            "bboxes": [[8, 18, 35, 44]],
            "labels": ["Alice"],
        }
    ]
    assert list(res[0].keys()) == ["quad_boxes", "bboxes", "labels"]

    harness.processor.parsed = {"quad_boxes": None, "labels": None}
    none_res = harness.wrapper.ocr_with_regions([image])
    assert none_res == [{"quad_boxes": [], "bboxes": [], "labels": []}]
    assert list(none_res[0].keys()) == ["quad_boxes", "bboxes", "labels"]

    harness.processor.parsed = {}
    missing_res = harness.wrapper.ocr_with_regions([image])
    assert missing_res == [{"quad_boxes": [], "bboxes": [], "labels": []}]
    assert list(missing_res[0].keys()) == ["quad_boxes", "bboxes", "labels"]


@pytest.mark.parametrize(
    ("box", "drop"),
    [
        ([0, 0, 640, 195], False),
        ([0, 0, 640, 196], True),
    ],
)
def test_full_frame_threshold(monkeypatch: pytest.MonkeyPatch, box: list[int], drop: bool) -> None:
    harness = make_wrapper(monkeypatch)
    image = Image.new("RGB", (640, 200))
    harness.processor.parsed = {"bboxes": [box], "labels": ["car"]}
    result = harness.wrapper.detect_objects([image], "car", exclude_full_frame=True)[0]
    assert result["bboxes"] == ([] if drop else [box])
    assert result["labels"] == ([] if drop else ["car"])


def test_detect_objects_keeps_full_frame_by_default_and_drops_matching_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = make_wrapper(monkeypatch)
    image = Image.new("RGB", (640, 200))

    harness.processor.parsed = {"bboxes": [[0, 0, 640, 200]], "labels": ["frame"]}
    default_res = harness.wrapper.detect_objects([image], "frame")
    assert default_res == [{"bboxes": [[0, 0, 640, 200]], "points": [[320.0, 100.0]], "labels": ["frame"]}]
    assert list(default_res[0].keys()) == ["bboxes", "points", "labels"]

    harness.processor.parsed = {
        "bboxes": [[0, 0, 640, 200], [10, 20, 50, 60]],
        "labels": ["whole", "target"],
    }
    filtered = harness.wrapper.detect_objects([image], "target", exclude_full_frame=True)
    assert filtered == [{"bboxes": [[10, 20, 50, 60]], "points": [[30.0, 40.0]], "labels": ["target"]}]


def test_detect_objects_example_missing_keys_and_negative_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = make_wrapper(monkeypatch)
    image = Image.new("RGB", (640, 200))
    harness.processor.decoded = "</s><s>car<loc_100><loc_200><loc_500><loc_700></s>"
    harness.processor.parsed = {"bboxes": [[64, 40, 320, 140]], "labels": ["car"]}
    result = harness.wrapper.detect_objects([image], "car")
    assert result == [{"bboxes": [[64, 40, 320, 140]], "points": [[192.0, 90.0]], "labels": ["car"]}]
    assert list(result[0].keys()) == ["bboxes", "points", "labels"]
    assert harness.processor.calls[-1]["text"] == "<CAPTION_TO_PHRASE_GROUNDING>car"
    assert harness.processor.post_process_calls[-1][1] == "<CAPTION_TO_PHRASE_GROUNDING>"

    harness.processor.parsed = {}
    missing_res = harness.wrapper.detect_objects([image], "car")
    assert missing_res == [{"bboxes": [], "points": [], "labels": []}]
    assert list(missing_res[0].keys()) == ["bboxes", "points", "labels"]

    harness.processor.parsed = {"bboxes": [[640, 0, 0, 200]], "labels": ["car"]}
    assert harness.wrapper.detect_objects([image], "car", exclude_full_frame=True)[0]["bboxes"] == [[640, 0, 0, 200]]


def test_detect_objects_empty_area_and_mismatched_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = make_wrapper(monkeypatch)
    empty = Image.new("RGB", (0, 0))
    harness.processor.parsed = {"bboxes": [[0, 0, 0, 0]], "labels": ["car"]}
    assert harness.wrapper.detect_objects([empty], "car", exclude_full_frame=True)[0]["bboxes"] == [[0, 0, 0, 0]]

    normal = Image.new("RGB", (100, 100))
    harness.processor.parsed = {"bboxes": [[1, 1, 2, 2]], "labels": []}
    # Mismatched lengths raise ValueError only when exclude_full_frame=True.
    assert harness.wrapper.detect_objects([normal], "car", exclude_full_frame=False) == [
        {"bboxes": [[1, 1, 2, 2]], "points": [[1.5, 1.5]], "labels": []}
    ]
    with pytest.raises(ValueError):
        harness.wrapper.detect_objects([normal], "car", exclude_full_frame=True)
