"""Does releasing a model give its memory back on Linux? Loads each model through the server's own IdleReleased,
makes one real call, releases it the server's way, then calls glibc's malloc_trim(0). Prints process RSS and
MemAvailable at each step. Linux only (glibc). Usage: python scripts/release_probe.py <checkout> [model names...]
In a Docker container, MemAvailable reports the whole VM, not a --memory cap: read RSS.
"""

import ctypes
import gc
import sys
from pathlib import Path

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "src"))
from PIL import Image

from fusion_vision_mcp.idle import IdleReleased

LIBC = ctypes.CDLL("libc.so.6")


def _field(path: str, key: str) -> float:
    """A `/proc` field in kB, as GB."""
    with open(path, encoding="ascii") as fh:
        return next(int(line.split()[1]) for line in fh if line.startswith(key)) / 1048576


def mem() -> tuple[float, float]:
    return _field("/proc/self/status", "VmRSS:"), _field("/proc/meminfo", "MemAvailable:")


def show(label: str) -> float:
    rss, avail = mem()
    print(f"  {label:28s} RSS {rss:6.2f} GB   MemAvailable {avail:6.2f} GB", flush=True)
    return rss


img = Image.open(repo / "tests" / "sample.jpg").convert("RGB")


def lfm_deep():
    from fusion_vision_mcp.lfm import LfmCaptioner

    return LfmCaptioner()


def lfm3():
    from fusion_vision_mcp.lfm3_onnx import Lfm3OnnxBoxCounter

    return Lfm3OnnxBoxCounter()


def lfm_onnx():
    from fusion_vision_mcp.lfm_onnx import LfmOnnxCaptioner

    return LfmOnnxCaptioner()


def gdino():
    from fusion_vision_mcp.grounding_dino import GroundingDino

    return GroundingDino()


calls = {
    "LFM2.5-VL bf16 (deep)": (lfm_deep, lambda m: m.caption([img])),
    "LFM3-VL ONNX": (lfm3, lambda m: m.box_reply(img, "petal")),
    "LFM2.5-VL ONNX": (lfm_onnx, lambda m: m.caption([img])),
    "Grounding DINO": (gdino, lambda m: m.detect_objects([img], "petal")),
}
which = sys.argv[2:] or list(calls)
base = show("start")
for name in which:
    factory, call = calls[name]
    print(name, flush=True)
    cache = IdleReleased(factory, 0, name)
    with cache.in_use():
        call(cache.get())
    loaded = show("loaded + one call")
    cache.release()
    gc.collect()
    released = show("released (server's way)")
    LIBC.malloc_trim(0)
    trimmed = show("after malloc_trim(0)")
    print(
        f"  -> release freed {loaded - released:.2f} GB; malloc_trim freed {released - trimmed:.2f} GB more; "
        f"{trimmed - base:.2f} GB above start",
        flush=True,
    )
