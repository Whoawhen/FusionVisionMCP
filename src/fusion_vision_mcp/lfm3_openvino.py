"""LiquidAI LFM3-VL-2B on OpenVINO (Intel's int8 export, CPU): `count_objects`' box count since 2026-12-27.

The same model, prompts and decoding as `lfm3_onnx`, about 1.6 times as fast; `lfm3_onnx` stays the fallback where
OpenVINO is not installed or cannot load (`OpenVinoLoadError`). Ported from the overnight gate's runner, and measured as VisionBench
`benchmarks/lfm3_same_label_gate.py` and `benchmarks/ov_lfm3_round40.py` record: exactly these calls, so a change here
needs a new measurement. That includes `start_chat`, which OpenVINO GenAI has deprecated: `ChatHistory` sends the same
prompt but samples differently (2 of 4 replies changed), so `pyproject.toml` caps the version instead.

Imported only inside its lazy factory in `app_lifespan`; openvino is imported inside `__init__`.
"""

from __future__ import annotations

import math
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image as PILImage
from PIL.Image import Image

from .constants import (
    COUNT_CROP_CHECK_ANSWER_TOKENS,
    COUNT_CROP_CHECK_IMAGE_TOKENS,
    COUNT_CROP_CHECK_SYSTEM_PROMPT,
    COUNT_CROP_CHECK_TEMPLATE,
    LFM3_BOX_MAX_ANSWER_TOKENS,
    LFM3_BOX_MAX_IMAGE_TOKENS,
    LFM3_BOX_SYSTEM_PROMPT,
    LFM3_BOX_USER_TEMPLATE,
    LFM3_DECODING,
    LFM3_OPENVINO_FILES,
    LFM3_OPENVINO_MODEL,
    LFM3_OPENVINO_REVISION,
    VQA_SEED,
)

#: The export's `processor_config.json`: patch 16 x merge 2, so one image token is 32 x 32 pixels, at least 64 tokens.
_TOKEN_SIDE = 32
_MIN_PIXELS = 65536

_THINK_ON = "enable_thinking | default(true)"
_THINK_OFF = "enable_thinking | default(false)"


class OpenVinoLoadError(OSError):
    """OpenVINO is installed but cannot run this model here (a missing DLL, an unsupported processor).

    A failed download is not one: the ONNX copy would have to be downloaded too.
    """


def fit_image_tokens(image: Image, max_tokens: int) -> Image:
    """`image` at the size the model's own processor would give it within `max_tokens`, so OpenVINO resizes nothing."""
    width, height = image.size
    max_pixels = max_tokens * _TOKEN_SIDE**2
    new_w = max(_TOKEN_SIDE, round(width / _TOKEN_SIDE) * _TOKEN_SIDE)
    new_h = max(_TOKEN_SIDE, round(height / _TOKEN_SIDE) * _TOKEN_SIDE)
    if new_w * new_h > max_pixels:
        scale = math.sqrt(width * height / max_pixels)
        new_w = max(_TOKEN_SIDE, math.floor(width / scale / _TOKEN_SIDE) * _TOKEN_SIDE)
        new_h = max(_TOKEN_SIDE, math.floor(height / scale / _TOKEN_SIDE) * _TOKEN_SIDE)
    elif new_w * new_h < _MIN_PIXELS:
        scale = math.sqrt(_MIN_PIXELS / (width * height))
        new_w = math.ceil(width * scale / _TOKEN_SIDE) * _TOKEN_SIDE
        new_h = math.ceil(height * scale / _TOKEN_SIDE) * _TOKEN_SIDE
    if (new_w, new_h) == (width, height):
        return image
    return image.resize((new_w, new_h), PILImage.Resampling.BICUBIC)


def _download() -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            LFM3_OPENVINO_MODEL, revision=LFM3_OPENVINO_REVISION, allow_patterns=list(LFM3_OPENVINO_FILES)
        )
    )


def _import_openvino() -> tuple[Any, Any]:
    """`openvino` and `openvino_genai`, without Intel's usage reporting.

    `openvino` imports `openvino_telemetry` when it is there. It reports model conversions, which this server never
    does, but nothing here should be able to phone home: a None entry makes that import fail, and openvino then uses its
    own stub.
    """
    sys.modules.setdefault("openvino_telemetry", None)  # type: ignore[arg-type]
    import openvino
    import openvino_genai

    return openvino, openvino_genai


class Lfm3OpenVinoBoxCounter:
    """LFM3-VL-2B (OpenVINO, int8) on CPU, asked for boxes of one named object (`box_reply`)."""

    def __init__(self) -> None:
        try:
            self._ov, genai = _import_openvino()
        except (ImportError, OSError, RuntimeError) as exc:
            raise OpenVinoLoadError(f"OpenVINO could not start: {exc}") from exc
        root = _download()
        template = (root / "chat_template.jinja").read_text(encoding="utf-8")
        if _THINK_ON not in template:
            raise OpenVinoLoadError(f"{LFM3_OPENVINO_MODEL}: the chat template has no thinking switch to turn off")
        try:
            self._pipe = genai.VLMPipeline(str(root), "CPU")
        except RuntimeError as exc:  # openvino's only error type; OSError is what callers treat as "cannot load"
            raise OpenVinoLoadError(f"OpenVINO could not load {LFM3_OPENVINO_MODEL}: {exc}") from exc
        self._pipe.get_tokenizer().set_chat_template(template.replace(_THINK_ON, _THINK_OFF))
        # The pipeline holds one conversation at a time, and tool calls run on several threads.
        self._lock = threading.Lock()

    def generate(
        self, image: Image, *, system_prompt: str, user_prompt: str, max_image_tokens: int, max_answer_tokens: int
    ) -> dict[str, Any]:
        """One system + user request about `image`, thinking off."""
        t0 = time.perf_counter()
        with image.convert("RGB") as rgb:
            pixels = np.ascontiguousarray(np.asarray(fit_image_tokens(rgb, max_image_tokens), dtype=np.uint8)[None])
        with self._lock, warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*start_chat", category=DeprecationWarning)
            config = self._pipe.get_generation_config()
            config.do_sample = True
            config.temperature = LFM3_DECODING["temperature"]
            config.top_k = int(LFM3_DECODING["top_k"])
            config.top_p = LFM3_DECODING["top_p"]
            config.repetition_penalty = LFM3_DECODING["repeat_penalty"]
            config.rng_seed = VQA_SEED
            config.max_new_tokens = max_answer_tokens
            self._pipe.start_chat(system_prompt)
            try:
                out = self._pipe.generate(user_prompt, images=[self._ov.Tensor(pixels)], generation_config=config)
            finally:
                self._pipe.finish_chat()
        return {
            "answer": out.texts[0].strip(),
            "hit_token_cap": out.perf_metrics.get_num_generated_tokens() >= max_answer_tokens,
            "seconds": round(time.perf_counter() - t0, 3),
        }

    def box_reply(self, image: Image, target: str) -> dict[str, Any]:
        """C1's box request for `target`, with the prompts `lfm3_onnx` sends."""
        return self.generate(
            image,
            system_prompt=LFM3_BOX_SYSTEM_PROMPT,
            user_prompt=LFM3_BOX_USER_TEMPLATE.format(target=target),
            max_image_tokens=LFM3_BOX_MAX_IMAGE_TOKENS,
            max_answer_tokens=LFM3_BOX_MAX_ANSWER_TOKENS,
        )

    def crop_check_reply(self, crop: Image, name: str) -> dict[str, Any]:
        """C3's question about one cropped box, with the prompts `lfm3_onnx` sends."""
        return self.generate(
            crop,
            system_prompt=COUNT_CROP_CHECK_SYSTEM_PROMPT,
            user_prompt=COUNT_CROP_CHECK_TEMPLATE.format(name=name),
            max_image_tokens=COUNT_CROP_CHECK_IMAGE_TOKENS,
            max_answer_tokens=COUNT_CROP_CHECK_ANSWER_TOKENS,
        )
