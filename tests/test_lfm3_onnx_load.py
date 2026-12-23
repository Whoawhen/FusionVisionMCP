"""`Lfm3OnnxBoxCounter`'s constructor without the model: the parallel build (NEXT_GEN R2) makes the same sessions as
the serial one, and a failed build surfaces as its own exception type on both paths."""

import json
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

from fusion_vision_mcp import lfm3_onnx
from fusion_vision_mcp.constants import LFM3_ONNX_FILES


class _FakeOrt(types.ModuleType):
    """Stands in for `onnxruntime`: records each session's file and options, or raises for one file."""

    def __init__(self, fail_on: str | None = None, error: type[BaseException] = MemoryError) -> None:
        super().__init__("onnxruntime")
        self.fail_on, self.error = fail_on, error
        self.built: list[tuple[str, Any]] = []
        self._lock = threading.Lock()

    class SessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0
            self.enable_mem_pattern = True
            self.entries: dict[str, str] = {}

        def add_session_config_entry(self, key: str, value: str) -> None:
            self.entries[key] = value

    def InferenceSession(self, path: str, opts: Any, providers: list[str]) -> Any:
        if self.fail_on and path.replace("\\", "/").endswith(self.fail_on):
            raise self.error("fake build failure")
        with self._lock:
            self.built.append((path.replace("\\", "/"), opts))
        inputs = [
            types.SimpleNamespace(name=n, type="tensor(float)")
            for n in ("pixel_values", "image_features", "video_features")
        ]
        return types.SimpleNamespace(get_inputs=lambda: inputs)


def _setup(monkeypatch: Any, tmp_path: Path, ort: _FakeOrt) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps(
            {"vision_config": {"spatial_merge_size": 2}, "text_config": {"hidden_size": 8}, "image_token_id": 5}
        ),
        encoding="utf-8",
    )
    tok = types.SimpleNamespace(eos_token_id=1, convert_tokens_to_ids=lambda _t: 2, encode=lambda _t, **_k: [3])
    processor = types.SimpleNamespace(size={"shortest_edge": 64}, patch_size=16)
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setattr(lfm3_onnx, "_download", lambda: tmp_path)
    monkeypatch.setattr(lfm3_onnx, "_load_tokenizer", lambda _root: tok)
    monkeypatch.setattr(lfm3_onnx, "_load_image_processor", lambda _root: processor)


def test_parallel_load_builds_both_sessions_with_their_own_options(monkeypatch: Any, tmp_path: Path) -> None:
    ort = _FakeOrt()
    _setup(monkeypatch, tmp_path, ort)
    m = lfm3_onnx.Lfm3OnnxBoxCounter(parallel_load=True)
    assert sorted(p.split(tmp_path.as_posix() + "/")[1] for p, _ in ort.built) == sorted(LFM3_ONNX_FILES.values())
    assert m.vision is not None and m.decoder is not None and m.shortest_edge == 64
    opts = [o for _, o in ort.built]
    assert len({id(o) for o in opts}) == 2
    # M2's memory patterns stay off on every session.
    assert all(o.entries == {"session.set_denormal_as_zero": "1"} and o.enable_mem_pattern is False for o in opts)


_RACE_SCRIPT = r"""
import json, sys, threading, types
from pathlib import Path
assert "transformers" not in sys.modules
from fusion_vision_mcp import lfm3_onnx

root = Path(sys.argv[1])
(root / "config.json").write_text(json.dumps(
    {"vision_config": {"spatial_merge_size": 2}, "text_config": {"hidden_size": 8}, "image_token_id": 5}))
ort = types.ModuleType("onnxruntime")
class SessionOptions:
    def __init__(self):
        self.intra_op_num_threads = 0
        self.enable_mem_pattern = True
    def add_session_config_entry(self, key, value):
        pass
ort.SessionOptions = SessionOptions
inputs = [types.SimpleNamespace(name=n, type="tensor(float)") for n in ("pixel_values", "image_features", "video_features")]
ort.InferenceSession = lambda *a, **k: types.SimpleNamespace(get_inputs=lambda: inputs)
sys.modules["onnxruntime"] = ort
seen = []
def tok(_root):
    seen.append(("tok", threading.current_thread().name, "transformers" in sys.modules))
    return types.SimpleNamespace(eos_token_id=1, convert_tokens_to_ids=lambda _t: 2, encode=lambda _t, **_k: [3])
def proc(_root):
    seen.append(("proc", threading.current_thread().name, "transformers" in sys.modules))
    return types.SimpleNamespace(size={"shortest_edge": 64}, patch_size=16)
lfm3_onnx._download = lambda: root
lfm3_onnx._load_tokenizer = tok
lfm3_onnx._load_image_processor = proc
lfm3_onnx.Lfm3OnnxBoxCounter(parallel_load=True)
print(json.dumps(seen))
"""


def test_parallel_load_imports_transformers_before_the_worker_threads(tmp_path: Path) -> None:
    """Regression (2026-12-23): with transformers not yet imported, the two loader threads raced on its first import.
    In a fresh process, transformers must already be imported when either worker-thread loader starts."""
    import subprocess

    out = subprocess.run(
        [sys.executable, "-c", _RACE_SCRIPT, str(tmp_path)], capture_output=True, text=True, timeout=120, check=True
    )
    seen = json.loads(out.stdout.strip().splitlines()[-1])
    assert sorted(s[0] for s in seen) == ["proc", "tok"]
    assert all(name.startswith("lfm3-onnx-load") and imported for _, name, imported in seen), seen


@pytest.mark.parametrize("parallel", [True, False])
@pytest.mark.parametrize("error", [MemoryError, OSError])
def test_a_failed_build_raises_its_own_type(
    monkeypatch: Any, tmp_path: Path, parallel: bool, error: type[BaseException]
) -> None:
    _setup(monkeypatch, tmp_path, _FakeOrt(fail_on=LFM3_ONNX_FILES["decoder"], error=error))
    with pytest.raises(error, match="fake build failure"):
        lfm3_onnx.Lfm3OnnxBoxCounter(parallel_load=parallel)
