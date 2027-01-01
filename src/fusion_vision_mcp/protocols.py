"""Structural types the tools are written against, and the per-session context.

These are `Protocol`s rather than imports of the concrete wrappers on purpose: the
package entry point must stay torch-free, and every wrapper imports
torch at its own module level. Writing the tools against a protocol lets them be
type-checked without the real class ever being imported at module scope -- and lets
`IdleProxy` stand in for one at runtime.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from PIL.Image import Image

from fusion_vision_mcp.constants import DEFAULT_BOX_THRESHOLD, CaptionLevel
from fusion_vision_mcp.ocr_fusion import SpecialistOCR

__all__ = [
    "AestheticScorer",
    "AppContext",
    "InstanceDetector",
    "Processor",
    "Segmenter",
    "VqaProcessor",
]


class Processor(Protocol):
    """The Florence-2 operations used by the MCP tools."""

    def ocr(self, images: list[Image]) -> list[str]:
        """Reads plain text from each image."""
        ...

    def caption(self, images: list[Image], level: CaptionLevel = CaptionLevel.NORMAL) -> list[str]:
        """Writes a prose caption at the requested detail level for each image."""
        ...

    def detect_objects(
        self,
        images: list[Image],
        object_name: str,
        exclude_full_frame: bool = False,
    ) -> list[dict[str, Any]]:
        """Locates a named object in each image and returns pixel boxes, centres and labels."""
        ...

    def dense_region_caption(self, images: list[Image]) -> list[dict[str, Any]]:
        """Produces dense region boxes and labels for each image."""
        ...

    def ocr_with_regions(self, images: list[Image]) -> list[dict[str, Any]]:
        """Reads text together with quadrilateral regions for each image."""
        ...

    def generate(self, prompt: str, images: list[Image]) -> list[str]:
        """Runs Florence-2 with a whole prompt and returns one reply per image."""
        ...


class VqaProcessor(Protocol):
    """Represents a protocol for free-form visual question answering (VQA)."""

    def query(self, images: list[Image], question: str) -> list[str]:
        """Answers a free-form question about each image."""
        ...

    def caption(
        self, images: list[Image], length: str = "long", theme: bool = False, max_crops: list[int] | None = None
    ) -> list[str]:
        """Describes each image in prose ("short", "normal" or "long"); `theme` adds what it conveys.

        `max_crops`, one per image, caps the local crops the image is tiled into (the model's default if None)."""
        ...


class Captioner(Protocol):
    """Represents a protocol for a prose captioner (`caption`'s default, and `caption(deep=true)`)."""

    def caption(self, images: list[Image]) -> list[str]:
        """One detailed prose caption per image."""
        ...


class Answerer(Protocol):
    """Represents a protocol for `query_image`'s answerer (LFM2.5-VL-3B ONNX), given a finished prompt per image."""

    def answer(self, images: list[Image], prompts: list[str], *, max_new_tokens: int = ...) -> list[str]:
        """One reply per image to its prompt, at most `max_new_tokens` tokens (VQA_MAX_NEW_TOKENS by default)."""
        ...

    def answer_with_probs(self, images: list[Image], prompts: list[str]) -> list[tuple[str, list[float]]]:
        """`answer`, with each reply token's probability (`vqa_confidence`'s input)."""
        ...


class BoxCounter(Protocol):
    """Represents a protocol for `count_objects`' LFM3-VL-2B box request (C1)."""

    def box_reply(self, image: Image, target: str) -> dict[str, Any]:
        """The model's reply to C1's box prompt for `target`: `answer` (raw text), `hit_token_cap`, `seconds`."""
        ...

    def crop_check_reply(self, crop: Image, name: str) -> dict[str, Any]:
        """The model's reply to C3's "is this a `name`?" question about one cropped box: `answer`, `seconds`."""
        ...


class TableFinder(Protocol):
    """Represents a protocol for Table Transformer, the second reader `ocr(tables=true)` needs to agree."""

    def tables(self, image: Image) -> list[dict[str, Any]]:
        """Each table found as `{bbox, rows: [[cell box]]}`, in the image's pixels."""
        ...

    def structure(self, image: Image, bbox: list[float]) -> dict[str, Any] | None:
        """Rows x columns of the table at `bbox` as `{bbox, rows: [[cell box]]}`, or None if none are found."""
        ...


class Matter(Protocol):
    """Represents a protocol for ViTMatte, `detect_objects(cutouts=true)`'s edge refiner."""

    def alpha(self, image: Image, trimap: NDArray[np.float64]) -> NDArray[np.float64]:
        """Alpha for `image` over `trimap` (0 background, 0.5 unknown, 1 foreground), same height and width."""
        ...


class DepthEstimator(Protocol):
    """Represents a protocol for DPT-Hybrid, `estimate_depth`'s model."""

    def inverse_depth(self, image: Image) -> NDArray[np.float32]:
        """Relative inverse depth (larger = nearer) at the image's own size."""
        ...


class LayoutFinder(Protocol):
    """Represents a protocol for IBM's Heron layout model, `ocr(tables="aggressive")`'s table finder."""

    def table_boxes(self, image: Image) -> list[list[float]]:
        """Boxes of the tables it is confident of, `[x1, y1, x2, y2]` in the image's pixels."""
        ...


class InstanceDetector(Protocol):
    """Represents a protocol for open-vocabulary detection that tallies instances."""

    def detect_objects(
        self,
        images: list[Image],
        object_name: str,
        threshold: float = DEFAULT_BOX_THRESHOLD,
        adaptive_threshold: bool = True,
        candidates_floor: float | None = None,
    ) -> list[dict[str, Any]]:
        """Locates every instance of the named object, with a count and per-box scores.

        With `candidates_floor`, also `candidates_below`: unreturned boxes scoring from the floor up to
        `threshold`, for `count_objects`' `possibly_more`. A detector that does not count ignores it.
        """
        ...


class Segmenter(Protocol):
    """Represents a protocol for turning bounding boxes into segmentation masks."""

    def segment(self, image: Image, boxes: list[list[int]]) -> list[NDArray[np.bool_]]:
        """Returns one boolean mask per box, on the image's own pixel grid."""
        ...

    def segment_prompt(
        self,
        image: Image,
        points: list[list[float]] | None = None,
        labels: list[int] | None = None,
        box: list[int] | None = None,
    ) -> tuple[NDArray[np.bool_], float]:
        """One object's mask from clicks and/or a box, with SAM2's predicted IoU for it."""
        ...


class AestheticScorer(Protocol):
    """Represents a protocol for rating how aesthetically pleasing an image is."""

    def score(self, images: list[Image]) -> list[dict[str, Any]]:
        """Returns a {"score": float, "rating": str} dict per image."""
        ...

    def score_and_classify(self, images: list[Image]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Both of the above off a single image encode."""
        ...

    def image_embeddings(self, images: list[Image]) -> list[list[float]]:
        """Unnormalised CLIP image embeddings, one 768-float list per image."""
        ...

    def classify_style(self, images: list[Image]) -> list[dict[str, Any]]:
        """Zero-shot medium/genre classification reusing the CLIP backbone.

        Returns a `{style, distribution}` dict per image; `style` is the top-ranked
        medium (e.g. "photograph", "oil painting") and `distribution` is a sorted
        list of `{style, score}` probabilities.
        """
        ...

    def zero_shot(self, images: list[Image], prompts: list[str]) -> list[list[float]]:
        """CLIP zero-shot probabilities of each caller-supplied prompt, one softmax row per image."""
        ...


class CropEmbedder(Protocol):
    """Represents a protocol for embedding image crops for the learned defect probe."""

    def crop_features(self, images: list[Image]) -> list[list[float]]:
        """One feature list per image, in the layout the shipped probe was trained on."""
        ...


class LineReader(Protocol):
    """Reads text lines someone else found."""

    def read(self, lines: Sequence[NDArray[Any]]) -> list[tuple[str, float]]:
        """Text and confidence of each line, given as upright RGB arrays."""
        ...


@dataclass
class AppContext:
    """The models and services shared by the tools for the lifetime of the server."""

    florence2: Processor
    vqa: VqaProcessor
    segmenter: Segmenter
    aesthetic: AestheticScorer
    counter: InstanceDetector
    # Both always provided by `app_lifespan` as lazy IdleProxies, never None.
    # `ocr_specialist` is EasyOCR, kept only for structured_analysis's gibberish check:
    # its 0.20 confidence threshold is calibrated to EasyOCR's scores. `ocr_engine` backs
    # the `ocr` tool, caption's text line, `query_image`'s OCR context and table cells: PP-OCRv6 (small),
    # or EasyOCR again for --ocr-languages PP-OCRv6 lacks.
    ocr_specialist: SpecialistOCR
    ocr_engine: SpecialistOCR
    iqa: Any | None = None
    # The defect probe's backbone (DINOv2), lazy like the rest; None only in tests and callers
    # that build an AppContext by hand, which then can only run a CLIP-backed probe.
    defect_embedder: CropEmbedder | None = None
    # SAM 3, `detect_objects`' photo detector. None in tests and hand-built contexts, where
    # `detect_objects` falls back to Grounding DINO (`counter`) as it does when SAM 3 can't load.
    locator: InstanceDetector | None = None
    # LFM2.5-VL-3B, `caption(deep=true)`'s captioner. None in tests and hand-built contexts, where `deep` falls back
    # to Moondream2's long caption (`vqa`), the captioner before 2026-10-22.
    deep_captioner: Captioner | None = None
    # LFM2.5-VL-3B on ONNX Runtime, `caption`'s default captioner since 2026-10-23. None with
    # `--caption-model florence2`, in tests and in hand-built contexts, where the default caption is Florence-2's.
    captioner: Captioner | None = None
    # The same LFM2.5-VL-3B ONNX model (one proxy, one loaded copy), `query_image`'s answerer since 2026-10-24. None
    # with `--vqa-model moondream`, in tests and in hand-built contexts, where `query_image` answers with Moondream2.
    answerer: Answerer | None = None
    # The memory manager every model shares (`memory.MemoryManager`), for `server_status`. None in tests and
    # hand-built contexts, where `server_status` reports that memory is not managed.
    memory: Any | None = None
    # LFM3-VL-2B on ONNX Runtime, `count_objects`' box count (C1, 2026-11-27). None in tests and hand-built contexts,
    # where `count_objects` returns today's count (detector + `lfm_check`) unchanged.
    box_counter: BoxCounter | None = None
    # Table Transformer, `ocr(tables=true)`'s second reader (tables round 44, 2026-12-17). None in tests and hand-built
    # contexts, where `tables=true` reports that table reading is unavailable.
    table_finder: TableFinder | None = None
    # IBM's Heron layout model, `ocr(tables="aggressive")`'s table finder (tables round 45 arm H1, 2026-12-18). None in
    # tests and hand-built contexts, where the aggressive mode reports that table reading is unavailable.
    layout_finder: LayoutFinder | None = None
    # ViTMatte, `detect_objects(cutouts=true)`'s edge refiner (Track N 1b, 2026-12-20). None in tests and hand-built
    # contexts, where every cutout's alpha is the raw SAM2 mask (`fallback_reason` says so).
    matter: Matter | None = None
    # DPT-Hybrid, `estimate_depth`'s model (Track N item 4; Depth Anything V2 Small 2026-12-20 to 12-21). None in tests and hand-built contexts, where
    # `estimate_depth` reports that depth is unavailable.
    depth: DepthEstimator | None = None
    # PP-OCRv6's medium models: `ocr`'s second try on a page where `ocr_engine` found no text (2026-12-30, VisionBench
    # round 50). None off English, in tests and in hand-built contexts, where such a page stays empty.
    ocr_large_engine: SpecialistOCR | None = None
    # OpenOCRv2, the `ocr` tool's second reading of each line `ocr_engine` found (2027-01-01, VisionBench round 51). None
    # off English, in tests and in hand-built contexts, where `ocr` returns `ocr_engine`'s reading of each line alone.
    second_reader: LineReader | None = None
