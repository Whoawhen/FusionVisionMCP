"""OpenOCRv2's CTC recognizer: `ocr`'s second reading of each line PP-OCRv6 found (constants.OCR_SECOND_MIN_CONFIDENCE).

It gets the pixels of one line at a time, so it can only read a line another way, never find one. `data/openocrv2_ctc.onnx`
is the model's graph without weights, exported from the publisher's PyTorch code. The weights come from the publisher's own
file at a pinned commit, and `weights` puts them in the form the exporter gave them. That equals the model VisionBench
round 51 measured bit for bit (`ocr_second_reader_graph.py`), and its text equalled PyTorch's on 1,107 of 1,107 lines.

No torch.
"""

import json
import os
import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
from PIL.Image import Resampling, fromarray

from fusion_vision_mcp.constants import (
    OCR_SECOND_BATCH,
    OCR_SECOND_MODEL,
    OCR_SECOND_REVISION,
    OCR_SECOND_THREADS,
)

#: Input sizes as (width, height) for lines up to 4 times as wide as high; a longer line is 32 px high.
_SHORT_LINES = ((64, 64), (96, 48), (112, 40), (128, 32))
_MAX_RATIO = 20
#: The `eps` of the model's batch norms.
_NORM_EPS = np.float32(1e-5)


class SecondReader:
    def __init__(self) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from safetensors.numpy import load_file

        def download(name: str) -> Path:
            return Path(hf_hub_download(OCR_SECOND_MODEL, f"rec_ctc/{name}", revision=OCR_SECOND_REVISION))

        self._chars: list[str] = json.loads(download("config.json").read_text(encoding="utf-8"))["characters"]
        # ONNX Runtime reads these arrays while it builds the session and copies them then. Until that is done they must stay
        # referenced here: an `OrtValue` does not keep its array alive, and a freed one crashed the process on Linux.
        tensors = {
            name: np.ascontiguousarray(t) for name, t in weights(load_file(download("model.safetensors"))).items()
        }
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(OCR_SECOND_THREADS, os.cpu_count() or OCR_SECOND_THREADS)
        # With the arena on, a page of long lines took 2.3 GB and kept it.
        options.enable_cpu_mem_arena = False
        options.add_external_initializers(
            list(tensors), [ort.OrtValue.ortvalue_from_numpy(t) for t in tensors.values()]
        )
        graph = files("fusion_vision_mcp").joinpath("data/openocrv2_ctc.onnx").read_bytes()
        self._session = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])

    def read(self, lines: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        """Each line's text and the mean probability of its characters. A line is an upright RGB array."""
        out: list[tuple[str, float]] = [("", 0.0)] * len(lines)
        sizes: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
        for i, line in enumerate(lines):
            if min(line.shape[:2]) >= 2:
                sizes[input_size(line.shape[1], line.shape[0])].append(i)
        for size, members in sizes.items():
            for start in range(0, len(members), OCR_SECOND_BATCH):
                batch = members[start : start + OCR_SECOND_BATCH]
                pixels = np.stack([np.asarray(fromarray(lines[i]).resize(size, Resampling.BICUBIC)) for i in batch])
                scaled = pixels.transpose(0, 3, 1, 2).astype(np.float32) / np.float32(255)
                image = (scaled - np.float32(0.5)) / np.float32(0.5)
                found: Any = self._session.run(["token", "prob"], {"image": image})
                for i, tokens, probs in zip(batch, *found, strict=True):
                    out[i] = self._decode(tokens, probs)
        return out

    def _decode(self, tokens: np.ndarray, probs: np.ndarray) -> tuple[str, float]:
        keep = tokens != 0
        keep[1:] &= tokens[1:] != tokens[:-1]
        if not keep.any():
            return "", 0.0
        return cut_loop("".join(self._chars[t] for t in tokens[keep])).strip(), float(probs[keep].mean())


def input_size(width: int, height: int) -> tuple[int, int]:
    """The (width, height) the model reads a line of this shape at."""
    ratio = min(max(1, round(width / height)), _MAX_RATIO)
    return _SHORT_LINES[ratio - 1] if ratio <= len(_SHORT_LINES) else (32 * ratio, 32)


def cut_loop(text: str) -> str:
    """`text` with an ending that repeats the same 1-3 characters cut to one of them, or "" when one character is all that
    leaves. A loop is 4+ repeats over 8+ characters and 60% of the line (the publisher's own rule)."""
    loop = re.search(r"(.{1,3}?)\1{3,}$", text, re.DOTALL)
    if not loop or len(loop[0]) < 8 or len(loop[0]) < 0.6 * len(text):
        return text
    cut = text[: loop.start()] + loop[1]
    return cut if len(cut.strip()) >= 2 else ""


def same_text(a: str, b: str) -> bool:
    """Whether two readings have the same letters and digits, whatever their case, accents, spaces and punctuation."""
    return _letters(a) == _letters(b)


def _letters(text: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", unicodedata.normalize("NFKD", text).lower())


def weights(published: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The publisher's tensors under the names and in the form `data/openocrv2_ctc.onnx` expects: matrices transposed, and
    each batch norm folded into the convolution before it."""
    out = {k: v.T if v.ndim == 2 else v for k, v in published.items() if v.dtype == np.float32}
    for name in [k for k in published if k.endswith(".norm.running_var")]:
        stem = name.removesuffix(".norm.running_var")
        by = out.pop(f"{stem}.norm.weight") / np.sqrt(out.pop(name) + _NORM_EPS)
        out[f"{stem}.fused.weight"] = out.pop(f"{stem}.conv.weight") * by[:, None, None, None]
        out[f"{stem}.fused.bias"] = out.pop(f"{stem}.norm.bias") - out.pop(f"{stem}.norm.running_mean") * by
    return out
