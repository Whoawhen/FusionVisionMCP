"""What to install when an optional package is missing. Imports no torch."""

from typing import Final

_FULL_COMMAND: Final = "uv sync --extra cpu --extra ocr-specialist --extra iqa"

_TORCH: Final = "add `--extra cpu` or `--extra cu130` (exactly one)"
_OCR: Final = "add `--extra ocr-specialist`"
_IQA: Final = "add `--extra iqa`"

#: Top-level module name -> how to get it. A module not listed is not an install choice, so it gets no advice.
_ADVICE: Final[dict[str, str]] = {
    "torch": _TORCH,
    "torchvision": _TORCH,
    "easyocr": _OCR,
    "rapidocr": _OCR,
    "img2table": _OCR,
    "cv2": _OCR,
    "onnxruntime": _IQA,
}


def install_advice(exc: BaseException) -> str | None:
    """Advice for a `ModuleNotFoundError` about a package an extra installs; None for any other error."""
    if not isinstance(exc, ModuleNotFoundError) or not exc.name:
        return None
    module = exc.name.partition(".")[0]
    advice = _ADVICE.get(module)
    if advice is None:
        return None
    return (
        f"The package `{module}` is not installed: {advice} to the server's install command, then restart the server. "
        f"The full command, run in the server's folder: {_FULL_COMMAND}"
    )
