"""What to do when an optional package is missing or cannot be loaded. Imports no torch."""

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
    """Advice for an `ImportError` about a package an extra installs; None for any other error."""
    if not isinstance(exc, ImportError) or not exc.name:
        return None
    module = exc.name.partition(".")[0]
    advice = _ADVICE.get(module)
    if advice is None:
        return None
    if not isinstance(exc, ModuleNotFoundError):
        # Installed, but broken: usually a system library it needs is missing (`libGL.so.1`), or a damaged install.
        reason = (str(exc).strip().splitlines() or ["no reason given"])[0][:200]
        return (
            f"The package `{module}` is installed but could not be loaded: {reason}. If a system library is missing, "
            f"install it. Otherwise repeat the install in the server's folder, then restart the server: {_FULL_COMMAND}"
        )
    return (
        f"The package `{module}` is not installed: {advice} to the server's install command, then restart the server. "
        f"The full command, run in the server's folder: {_FULL_COMMAND}"
    )
