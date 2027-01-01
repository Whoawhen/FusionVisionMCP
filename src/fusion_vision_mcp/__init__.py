"""FusionVisionMCP: local vision models behind the MCP tools in `fusion_vision_mcp.tools`.

This module is the entry point: it builds the server, owns the per-session model
lifetimes in `app_lifespan`, and delegates the tool definitions to
`fusion_vision_mcp.tools`. Loading images lives in `images`, the structural types in
`protocols`, and the shared cross-checks in `analysis`.

**This module must import without pulling in torch.** Every model
wrapper imports torch at its own module level, and paying that at import time cost
4.5s warm / 14.1s cold and produced real MCP connect timeouts. The wrappers are
imported inside their factories in `app_lifespan` instead, which run on first tool use.
"""

import importlib.util
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from functools import partial
from importlib.metadata import version
from typing import TYPE_CHECKING, Final, cast

from mcp.server.mcpserver import MCPServer

from fusion_vision_mcp import access, defect_probe
from fusion_vision_mcp.constants import (
    CAPTION_MODELS,
    DEFAULT_AESTHETIC_MODEL,
    DEFAULT_FLORENCE2_MODEL,
    DEFAULT_GROUNDING_DINO_MODEL,
    DEFAULT_MOONDREAM_MODEL,
    DEFAULT_MOONDREAM_REVISION,
    DEFAULT_SAM2_MODEL,
    MEMORY_RESERVE_GB,
    PPOCR_V6_LANGUAGES,
    VQA_MODELS,
)
from fusion_vision_mcp.idle import IdleProxy, IdleReleased
from fusion_vision_mcp.images import SERVER_NAME, get_images
from fusion_vision_mcp.instructions import SERVER_INSTRUCTIONS
from fusion_vision_mcp.memory import MemoryManager
from fusion_vision_mcp.ocr_fusion import SpecialistOCR
from fusion_vision_mcp.tools import register_all

logger = logging.getLogger(__name__)

# These names are needed only for the quoted return annotations on the factories in
# `app_lifespan`; each is imported for real inside its own factory. The annotations must
# stay quoted -- this module has no `from __future__ import annotations`, so an unquoted
# name would be a NameError at `def` time (and ruff TC004 flags it).
if TYPE_CHECKING:
    from fusion_vision_mcp.aesthetic import Aesthetic
    from fusion_vision_mcp.depth import DptHybrid
    from fusion_vision_mcp.dinov2 import Dinov2
    from fusion_vision_mcp.easyocr_engine import EasyOCREngine
    from fusion_vision_mcp.florence2 import Florence2
    from fusion_vision_mcp.grounding_dino import GroundingDino
    from fusion_vision_mcp.image_quality import ImageQuality
    from fusion_vision_mcp.lfm import LfmCaptioner
    from fusion_vision_mcp.lfm3_onnx import Lfm3OnnxBoxCounter
    from fusion_vision_mcp.lfm3_openvino import Lfm3OpenVinoBoxCounter
    from fusion_vision_mcp.lfm_onnx import LfmOnnxCaptioner
    from fusion_vision_mcp.moondream import Moondream
    from fusion_vision_mcp.ppocr_engine import PPOCREngine
    from fusion_vision_mcp.sam2 import Sam2
    from fusion_vision_mcp.sam3 import Sam3Detector
    from fusion_vision_mcp.second_reader import SecondReader
    from fusion_vision_mcp.tables import HeronLayout, TableTransformer
    from fusion_vision_mcp.vitmatte import VitMatte


from fusion_vision_mcp.protocols import (
    AestheticScorer,
    Answerer,
    AppContext,
    BoxCounter,
    Captioner,
    CropEmbedder,
    DepthEstimator,
    InstanceDetector,
    LayoutFinder,
    LineReader,
    Matter,
    Processor,
    Segmenter,
    TableFinder,
    VqaProcessor,
)


@asynccontextmanager
async def app_lifespan(
    _server: MCPServer,
    model_id: str,
    moondream_model_id: str,
    moondream_revision: str,
    sam2_model_id: str = DEFAULT_SAM2_MODEL,
    aesthetic_model_id: str = DEFAULT_AESTHETIC_MODEL,
    grounding_dino_model_id: str = DEFAULT_GROUNDING_DINO_MODEL,
    ocr_languages: tuple[str, ...] = ("en",),
    idle_timeout: float = 0,
    device: str | None = None,
    caption_model: str = CAPTION_MODELS[0],
    vqa_model: str = VQA_MODELS[0],
    memory_budget_gb: float | None = None,
    memory_reserve_gb: float = MEMORY_RESERVE_GB,
) -> AsyncIterator[AppContext]:
    """Builds the shared tool context and keeps it alive for as long as the server runs.

    Each model has its own lazy wrapper, so a request loads only the models it needs.
    `idle_timeout` is in seconds: positive values release a model that long after its
    last use, while 0 disables the idle timer. The command line's `--memory-mode`
    sets this value.

    All models share one MemoryManager. Before a load it releases idle models, least
    recently used first (LFM2.5-VL, the slowest to reload, last if the others free enough),
    when memory or `memory_budget_gb` is short. If that is not enough, the load is refused with a tool error. These checks also apply at 0.
    """
    vqa: VqaProcessor
    segmenter: Segmenter
    aesthetic: AestheticScorer

    # Each factory imports its own wrapper. `IdleReleased` calls these on first real
    # use, so the torch/transformers cost lands then rather than during startup -- the
    # lifespan runs before the MCP handshake is answered, so an import here would block
    # the connect exactly as a module-level one did.
    def _make_florence2() -> "Florence2":
        from fusion_vision_mcp.florence2 import Florence2

        return Florence2(model_id, device)

    def _make_moondream() -> "Moondream":
        from fusion_vision_mcp.moondream import Moondream

        return Moondream(moondream_model_id, moondream_revision, device)

    def _make_lfm() -> "LfmCaptioner":
        from fusion_vision_mcp.lfm import LfmCaptioner

        return LfmCaptioner(device=device)

    def _make_lfm_onnx() -> "LfmOnnxCaptioner":
        from fusion_vision_mcp.lfm_onnx import LfmOnnxCaptioner

        return LfmOnnxCaptioner()

    def _make_lfm3_onnx() -> "Lfm3OnnxBoxCounter":
        from fusion_vision_mcp.lfm3_onnx import Lfm3OnnxBoxCounter

        return Lfm3OnnxBoxCounter()

    openvino_broken = False

    def _make_lfm3_openvino() -> "Lfm3OpenVinoBoxCounter | Lfm3OnnxBoxCounter":
        """The OpenVINO copy, or the ONNX one (4.5 GB at peak against 4.7) once OpenVINO has failed to load here."""
        nonlocal openvino_broken
        from fusion_vision_mcp.lfm3_openvino import Lfm3OpenVinoBoxCounter, OpenVinoLoadError

        if not openvino_broken:
            try:
                return Lfm3OpenVinoBoxCounter()
            except OpenVinoLoadError as exc:
                openvino_broken = True
                logger.warning("%s; count_objects uses the ONNX copy of LFM3-VL instead", exc)
                memory.record_failure("LFM3-VL OpenVINO", exc)
        return _make_lfm3_onnx()

    def _make_table_transformer() -> "TableTransformer":
        from fusion_vision_mcp.tables import TableTransformer

        return TableTransformer()

    def _make_heron() -> "HeronLayout":
        from fusion_vision_mcp.tables import HeronLayout

        return HeronLayout()

    def _make_depth() -> "DptHybrid":
        from fusion_vision_mcp.depth import DptHybrid

        return DptHybrid()

    def _make_vitmatte() -> "VitMatte":
        from fusion_vision_mcp.vitmatte import VitMatte

        return VitMatte()

    def _make_sam2() -> "Sam2":
        from fusion_vision_mcp.sam2 import Sam2

        return Sam2(sam2_model_id, device)

    def _make_aesthetic() -> "Aesthetic":
        from fusion_vision_mcp.aesthetic import Aesthetic

        return Aesthetic(aesthetic_model_id, device)

    def _make_dinov2() -> "Dinov2":
        from fusion_vision_mcp.dinov2 import Dinov2

        # The probe file names the backbone it was trained on, so the two can't drift apart.
        return Dinov2(defect_probe.load_probe()["backbone_model"], device)

    def _make_grounding_dino() -> "GroundingDino":
        from fusion_vision_mcp.grounding_dino import GroundingDino

        return GroundingDino(grounding_dino_model_id, device)

    def _make_sam3() -> "Sam3Detector":
        from fusion_vision_mcp.sam3 import Sam3Detector

        return Sam3Detector(device=device)

    def _make_easyocr() -> "EasyOCREngine":
        from fusion_vision_mcp.easyocr_engine import EasyOCREngine

        return EasyOCREngine(device, list(ocr_languages))

    english_ocr = set(ocr_languages) == {"en"}

    def _make_ppocr() -> "PPOCREngine":
        from fusion_vision_mcp.ppocr_engine import PPOCREngine

        return PPOCREngine(english_pipeline=english_ocr)

    def _make_ppocr_large() -> "PPOCREngine":
        from fusion_vision_mcp.ppocr_engine import PPOCREngine

        return PPOCREngine(large=True)

    def _make_second_reader() -> "SecondReader":
        from fusion_vision_mcp.second_reader import SecondReader

        return SecondReader()

    def _make_image_quality() -> "ImageQuality":
        from fusion_vision_mcp.image_quality import ImageQuality

        return ImageQuality()

    memory = MemoryManager(budget_gb=memory_budget_gb, reserve_gb=memory_reserve_gb)

    def _lazy(factory: Callable[[], object], name: str) -> IdleProxy:
        # The name is also the key into `constants.MODEL_MEMORY_GB`.
        return IdleProxy(IdleReleased(factory, idle_timeout, name, manager=memory))

    # Keep each model in this process so repeat calls stay fast, and let the idle timer
    # hand its memory back once the work stops. A timeout of 0 never schedules a
    # release, so that is a persistent in-process model, still built lazily on first use.
    florence2 = cast(Processor, _lazy(_make_florence2, "Florence-2"))
    vqa = cast(VqaProcessor, _lazy(_make_moondream, "Moondream"))

    # Always lazy, on both paths. `IdleReleased` builds on first use and, with a
    # timeout of 0, simply never schedules a release — so a session that never
    # calls `spatial_relations` never pays for SAM2 at all.
    segmenter = cast(
        Segmenter,
        _lazy(_make_sam2, "SAM2"),
    )
    # Same rationale as SAM2: always idle-wrapped regardless of idle_timeout, since only
    # score_aesthetics/measure_framing pay for the CLIP backbone, and most sessions
    # never call either.
    aesthetic = cast(
        AestheticScorer,
        _lazy(_make_aesthetic, "Aesthetic"),
    )
    # Same rationale again: only count_objects loads Grounding DINO, so a session that
    # never counts never pays the ~690MB.
    counter = cast(
        InstanceDetector,
        _lazy(_make_grounding_dino, "Grounding DINO"),
    )
    # Both OCR engines are lazy too. EasyOCR loads for structured_analysis's gibberish check, and
    # for `ocr` only when a requested language is one PP-OCRv6 lacks (Korean, Arabic, Cyrillic,
    # Greek, Devanagari, ...). PP-OCRv6's recognizer is one multilingual model, and on the
    # languages it covers it read 83.7% of lines to EasyOCR's 61.2% (NEXT_GEN M-N6). Off English,
    # it runs without the English-only second passes (`PPOCREngine(english_pipeline=False)`).
    ocr_specialist = cast(
        SpecialistOCR,
        _lazy(_make_easyocr, "EasyOCR"),
    )
    if set(ocr_languages) <= PPOCR_V6_LANGUAGES:
        ocr_engine = cast(SpecialistOCR, _lazy(_make_ppocr, "PP-OCRv6"))
    else:
        ocr_engine = ocr_specialist
    # Loaded by the `ocr` tool (and batch "ocr" and `query_image`'s cross-check, which must match it), and only on a page
    # where `ocr_engine` found no text.
    # English only: the medium models were not measured on anything else.
    ocr_large_engine = cast(SpecialistOCR, _lazy(_make_ppocr_large, "PP-OCRv6 medium")) if english_ocr else None
    # Loaded by the `ocr` tool and batch "ocr", on a page where `ocr_engine` found text. Measured on English only.
    second_reader = cast(LineReader, _lazy(_make_second_reader, "OpenOCRv2")) if english_ocr else None

    # `find_spec` answers "is onnxruntime installed?" without importing it, so the
    # optional [iqa] extra stays genuinely optional and genuinely lazy.
    iqa = None
    if importlib.util.find_spec("onnxruntime") is not None:
        iqa = _lazy(_make_image_quality, "ImageQuality")

    # Only query_image(structured_analysis=true) loads it, and only when an image has a hand or face.
    defect_embedder = cast(CropEmbedder, _lazy(_make_dinov2, "DINOv2"))

    # Only detect_objects (and batch "detect") loads SAM 3, on photographs.
    locator = cast(InstanceDetector, _lazy(_make_sam3, "SAM 3"))

    # Only caption(deep=true) loads it (~6.4 GB in bf16).
    deep_captioner = cast(Captioner, _lazy(_make_lfm, "LFM2.5-VL"))

    # `caption`'s default (~8 GB at peak, CPU). `--caption-model florence2` keeps Florence-2's caption instead.
    # `query_image`'s answerer is the same model: one proxy, so one loaded copy serves both. `--vqa-model moondream`
    # answers with Moondream2 instead.
    lfm_onnx = _lazy(_make_lfm_onnx, "LFM2.5-VL ONNX") if "lfm-onnx" in (caption_model, vqa_model) else None
    captioner = cast(Captioner, lfm_onnx) if caption_model == "lfm-onnx" else None
    answerer = cast(Answerer, lfm_onnx) if vqa_model == "lfm-onnx" else None

    # Only count_objects loads it (~5 GB at peak, CPU), and only for a count of 1 or more (C1).
    # OpenVINO is installed on x86-64 Windows and Linux only (`pyproject.toml`); anywhere else the ONNX copy counts.
    if importlib.util.find_spec("openvino_genai") is not None:
        box_counter = cast(BoxCounter, _lazy(_make_lfm3_openvino, "LFM3-VL OpenVINO"))
    else:
        box_counter = cast(BoxCounter, _lazy(_make_lfm3_onnx, "LFM3-VL ONNX"))

    # Only ocr(tables=true) loads it (~1.2 GB), and only on a page where img2table found a ruled table.
    table_finder = cast(TableFinder, _lazy(_make_table_transformer, "Table Transformer"))
    # Only ocr(tables="aggressive") loads it.
    layout_finder = cast(LayoutFinder, _lazy(_make_heron, "Heron"))
    # Only detect_objects(cutouts=true) loads it (~1 GB at peak).
    matter = cast(Matter, _lazy(_make_vitmatte, "ViTMatte"))
    # Only estimate_depth loads it (~1.4 GB at peak, 0.2 held).
    depth = cast(DepthEstimator, _lazy(_make_depth, "DPT-Hybrid"))

    memory.start_watcher()
    try:
        yield AppContext(
            florence2,
            vqa,
            segmenter,
            aesthetic,
            counter,
            ocr_specialist,
            ocr_engine,
            iqa,
            defect_embedder,
            locator,
            deep_captioner,
            captioner,
            answerer,
            memory,
            box_counter=box_counter,
            table_finder=table_finder,
            layout_finder=layout_finder,
            matter=matter,
            depth=depth,
            ocr_large_engine=ocr_large_engine,
            second_reader=second_reader,
        )
    finally:
        memory.stop_watcher()


def server(
    name: str,
    model_id: str = DEFAULT_FLORENCE2_MODEL,
    moondream_model_id: str = DEFAULT_MOONDREAM_MODEL,
    moondream_revision: str = DEFAULT_MOONDREAM_REVISION,
    sam2_model_id: str = DEFAULT_SAM2_MODEL,
    aesthetic_model_id: str = DEFAULT_AESTHETIC_MODEL,
    grounding_dino_model_id: str = DEFAULT_GROUNDING_DINO_MODEL,
    ocr_languages: tuple[str, ...] = ("en",),
    idle_timeout: float = 0,
    device: str | None = None,
    caption_model: str = CAPTION_MODELS[0],
    vqa_model: str = VQA_MODELS[0],
    memory_budget_gb: float | None = None,
    memory_reserve_gb: float = MEMORY_RESERVE_GB,
    allow_urls: bool = False,
    allow_local_network: bool = False,
) -> MCPServer:
    """Builds the MCP server and registers its tools.

    `allow_urls` and `allow_local_network` widen where images may come from for the
    whole process through `access`.
    """
    sources = access.Access(urls=allow_urls, local_network=allow_local_network)
    access.configure(sources)
    mcp = MCPServer(
        name,
        version=version("fusion-vision-mcp"),
        instructions=f"{SERVER_INSTRUCTIONS}\n{sources.describe()}\n",
        lifespan=partial(
            app_lifespan,
            model_id=model_id,
            moondream_model_id=moondream_model_id,
            moondream_revision=moondream_revision,
            sam2_model_id=sam2_model_id,
            aesthetic_model_id=aesthetic_model_id,
            grounding_dino_model_id=grounding_dino_model_id,
            ocr_languages=ocr_languages,
            idle_timeout=idle_timeout,
            device=device,
            caption_model=caption_model,
            vqa_model=vqa_model,
            memory_budget_gb=memory_budget_gb,
            memory_reserve_gb=memory_reserve_gb,
        ),
    )

    # Tool definitions live in `fusion_vision_mcp.tools`, grouped by domain. They
    # used to be declared inline here, which is most of why this module reached
    # 1,900 lines.
    register_all(mcp)

    return mcp


__all__: Final = [
    "CAPTION_MODELS",
    "DEFAULT_AESTHETIC_MODEL",
    "DEFAULT_GROUNDING_DINO_MODEL",
    "DEFAULT_MOONDREAM_MODEL",
    "DEFAULT_MOONDREAM_REVISION",
    "DEFAULT_SAM2_MODEL",
    "SERVER_NAME",
    "VQA_MODELS",
    "get_images",
    "server",
]
