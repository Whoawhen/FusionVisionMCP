"""What to do when an optional package is missing or cannot be loaded. Imports no torch."""

from typing import Final

_FULL_COMMAND: Final = "uv sync --extra cpu --extra ocr-specialist --extra iqa"

#: PyTorch, ONNX Runtime and the OCR packages need it, and Windows does not always have it (a clean Windows Server 2025
#: did not, 2026-12-27).
_VC_REDIST: Final = (
    "The usual cause on Windows is a missing Microsoft Visual C++ Redistributable (x64). Install it from "
    "https://aka.ms/vs/17/release/vc_redist.x64.exe, then restart the server. If that does not help, repeat the "
    f"install in the server's folder: {_FULL_COMMAND}"
)

#: Windows' "The specified module could not be found": a DLL, or one it needs, is missing.
_WINERROR_MOD_NOT_FOUND: Final = 126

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
    """Advice for a package that is missing or cannot load its libraries; None for any other error.

    A DLL that Windows cannot load gets advice whatever the package: the name is often one the user never asked for
    (`_pyclipper`). PyTorch raises its own as an `OSError`.
    """
    reason = (str(exc).strip().splitlines() or ["no reason given"])[0][:200]
    if isinstance(exc, ImportError) and "DLL load failed" in reason:
        return f"The package `{exc.name or 'unknown'}` is installed but could not be loaded: {reason} {_VC_REDIST}"
    if isinstance(exc, OSError) and getattr(exc, "winerror", None) == _WINERROR_MOD_NOT_FOUND:
        return f"An installed package could not be loaded: {reason} {_VC_REDIST}"
    if not isinstance(exc, ImportError) or not exc.name:
        return None
    module = exc.name.partition(".")[0]
    advice = _ADVICE.get(module)
    if advice is None:
        return None
    if not isinstance(exc, ModuleNotFoundError):
        # Installed, but broken: usually a system library it needs is missing (`libGL.so.1`), or a damaged install.
        return (
            f"The package `{module}` is installed but could not be loaded: {reason}. If a system library is missing, "
            f"install it. Otherwise repeat the install in the server's folder, then restart the server: {_FULL_COMMAND}"
        )
    return (
        f"The package `{module}` is not installed: {advice} to the server's install command, then restart the server. "
        f"The full command, run in the server's folder: {_FULL_COMMAND}"
    )
