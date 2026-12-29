"""`Lfm3OpenVinoBoxCounter` without the model: image sizes, one conversation at a time, load errors, no usage reporting."""

import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from fusion_vision_mcp import app_lifespan, lfm3_openvino
from fusion_vision_mcp.constants import (
    DEFAULT_FLORENCE2_MODEL,
    DEFAULT_MOONDREAM_MODEL,
    DEFAULT_MOONDREAM_REVISION,
    LFM3_BOX_MAX_ANSWER_TOKENS,
    LFM3_BOX_SYSTEM_PROMPT,
    MODEL_MEMORY_GB,
    MODEL_RESIDENT_GB,
)

_TEMPLATE = "{%- set enable_thinking = enable_thinking | default(true) -%}"


class _Pipe:
    def __init__(self, tokens: int = 5, fail: Exception | None = None) -> None:
        self.tokens, self.fail = tokens, fail
        self.template, self.system, self.config = "", "", SimpleNamespace()
        self.open = self.most_open = self.finished = 0

    def get_tokenizer(self) -> Any:
        return SimpleNamespace(set_chat_template=lambda text: setattr(self, "template", text))

    def get_generation_config(self) -> Any:
        return self.config

    def start_chat(self, system: str) -> None:
        self.system = system
        self.open += 1
        self.most_open = max(self.most_open, self.open)

    def finish_chat(self) -> None:
        self.open -= 1
        self.finished += 1

    def generate(self, prompt: str, images: list[Any], generation_config: Any) -> Any:
        time.sleep(0.01)
        if self.fail is not None:
            raise self.fail
        return SimpleNamespace(
            texts=[" [] "], perf_metrics=SimpleNamespace(get_num_generated_tokens=lambda: self.tokens)
        )


def _build(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pipe: Any, template: str = _TEMPLATE) -> Any:
    (tmp_path / "chat_template.jinja").write_text(template, encoding="utf-8")
    monkeypatch.setattr(lfm3_openvino, "_download", lambda: tmp_path)
    make = pipe if callable(pipe) else lambda *_: pipe
    monkeypatch.setattr(
        lfm3_openvino,
        "_import_openvino",
        lambda: (SimpleNamespace(Tensor=lambda a: a), SimpleNamespace(VLMPipeline=make)),
    )
    return lfm3_openvino.Lfm3OpenVinoBoxCounter()


@pytest.mark.parametrize(
    ("size", "tokens", "expected"),
    [
        ((512, 512), 512, (512, 512)),
        ((1280, 960), 512, (832, 608)),
        ((100, 100), 256, (256, 256)),
        ((3000, 20), 256, (3008, 32)),
    ],
)
def test_images_get_the_models_own_size(size: tuple[int, int], tokens: int, expected: tuple[int, int]) -> None:
    assert lfm3_openvino.fit_image_tokens(Image.new("RGB", size), tokens).size == expected


def test_sizes_match_the_processor_the_onnx_engine_uses() -> None:
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    for w in (40, 333, 512, 1280, 2999):
        for h in (64, 480, 777, 1920):
            for tokens in (256, 512):
                expected = smart_resize(h, w, factor=32, min_pixels=65536, max_pixels=tokens * 1024)
                got = lfm3_openvino.fit_image_tokens(Image.new("RGB", (w, h)), tokens).size
                assert got == (expected[1], expected[0]), (w, h, tokens)


def test_a_box_request_sends_the_measured_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pipe = _Pipe()
    out = _build(monkeypatch, tmp_path, pipe).box_reply(Image.new("RGB", (640, 480)), "cat")
    assert out["answer"] == "[]" and out["hit_token_cap"] is False
    assert pipe.system == LFM3_BOX_SYSTEM_PROMPT and "default(false)" in pipe.template
    c = pipe.config
    assert (c.do_sample, c.temperature, c.top_k, c.repetition_penalty, c.rng_seed) == (True, 0.1, 50, 1.1, 0)
    assert c.max_new_tokens == LFM3_BOX_MAX_ANSWER_TOKENS


def test_a_reply_at_the_limit_is_marked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    counter = _build(monkeypatch, tmp_path, _Pipe(tokens=LFM3_BOX_MAX_ANSWER_TOKENS))
    assert counter.box_reply(Image.new("RGB", (64, 64)), "cat")["hit_token_cap"] is True


def test_calls_from_several_threads_take_turns(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pipe = _Pipe()
    counter = _build(monkeypatch, tmp_path, pipe)
    threads = [threading.Thread(target=counter.box_reply, args=(Image.new("RGB", (64, 64)), "cat")) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert pipe.finished == 4 and pipe.most_open == 1


def test_a_failed_call_closes_its_conversation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pipe = _Pipe(fail=RuntimeError("boom"))
    counter = _build(monkeypatch, tmp_path, pipe)
    with pytest.raises(RuntimeError):
        counter.box_reply(Image.new("RGB", (64, 64)), "cat")
    assert pipe.open == 0


def test_a_failed_load_is_an_oserror(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """`count_objects` treats OSError as "LFM3 cannot load" and keeps the count before it."""

    def broken(*_: Any) -> Any:
        raise RuntimeError("bad file")

    with pytest.raises(OSError, match="bad file"):
        _build(monkeypatch, tmp_path, broken)
    with pytest.raises(OSError, match="thinking"):
        _build(monkeypatch, tmp_path, _Pipe(), template="no switch")


def test_usage_reporting_cannot_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "openvino_telemetry", raising=False)
    monkeypatch.setitem(sys.modules, "openvino", ModuleType("openvino"))
    monkeypatch.setitem(sys.modules, "openvino_genai", ModuleType("openvino_genai"))
    lfm3_openvino._import_openvino()
    with pytest.raises(ImportError):
        import openvino_telemetry  # noqa: F401
    monkeypatch.delitem(sys.modules, "openvino_telemetry")


@pytest.mark.anyio
@pytest.mark.parametrize(("installed", "name"), [(True, "LFM3-VL OpenVINO"), (False, "LFM3-VL ONNX")])
async def test_onnx_counts_where_openvino_is_missing(
    monkeypatch: pytest.MonkeyPatch, installed: bool, name: str
) -> None:
    import fusion_vision_mcp as pkg

    real = pkg.importlib.util.find_spec
    monkeypatch.setattr(
        pkg.importlib.util,
        "find_spec",
        lambda n, *a: (object() if installed else None) if n == "openvino_genai" else real(n, *a),
    )
    models = (DEFAULT_FLORENCE2_MODEL, DEFAULT_MOONDREAM_MODEL, DEFAULT_MOONDREAM_REVISION)
    async with app_lifespan(None, *models) as app:  # type: ignore[arg-type]
        assert object.__getattribute__(app.box_counter, "_cache")._name == name
    assert MODEL_MEMORY_GB[name] > MODEL_RESIDENT_GB[name]


@pytest.mark.anyio
async def test_onnx_counts_where_openvino_is_installed_but_broken(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tried once: a reload goes straight to the ONNX copy. `server_status` shows why OpenVINO failed."""
    import fusion_vision_mcp as pkg
    from fusion_vision_mcp import lfm3_onnx

    tried: list[str] = []

    def broken() -> Any:
        tried.append("openvino")
        raise ImportError("DLL load failed")

    real = pkg.importlib.util.find_spec
    monkeypatch.setattr(
        pkg.importlib.util, "find_spec", lambda n, *a: object() if n == "openvino_genai" else real(n, *a)
    )
    monkeypatch.setattr(lfm3_openvino, "_import_openvino", broken)
    monkeypatch.setattr(lfm3_onnx, "Lfm3OnnxBoxCounter", lambda: SimpleNamespace(box_reply=lambda *_: {"answer": "[]"}))
    models = (DEFAULT_FLORENCE2_MODEL, DEFAULT_MOONDREAM_MODEL, DEFAULT_MOONDREAM_REVISION)
    async with app_lifespan(None, *models) as app:  # type: ignore[arg-type]
        for _ in range(2):
            assert app.box_counter.box_reply(None, "cat") == {"answer": "[]"}
            app.box_counter.release()  # type: ignore[attr-defined]
        events = app.memory.status()["recent_events"]
    assert tried == ["openvino"]
    assert any(e["event"] == "load_failed" and "DLL load failed" in e["detail"] for e in events)


def test_a_failed_download_does_not_fall_back(monkeypatch: pytest.MonkeyPatch) -> None:
    def offline() -> Any:
        raise ConnectionError("no network")

    monkeypatch.setattr(lfm3_openvino, "_import_openvino", lambda: (None, None))
    monkeypatch.setattr(lfm3_openvino, "_download", offline)
    with pytest.raises(OSError, match="no network") as caught:
        lfm3_openvino.Lfm3OpenVinoBoxCounter()
    assert not isinstance(caught.value, lfm3_openvino.OpenVinoLoadError)
