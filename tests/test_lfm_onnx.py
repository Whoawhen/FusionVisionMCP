"""The default captioner without the model: its sampling step (`lfm_onnx.pick_token`) and its encode cache (S3)."""

import threading
from typing import Any

import numpy as np

from fusion_vision_mcp.lfm_onnx import DECODING, LfmOnnxCaptioner, pick_token


def test_temperature_zero_is_argmax() -> None:
    logits = np.array([0.1, 2.0, 1.9, -1.0])
    assert pick_token(logits, np.array([], np.int64), {"temperature": 0.0}, np.random.default_rng(0)) == 1


def test_repetition_penalty_divides_positive_and_multiplies_negative_logits() -> None:
    # Token 1 leads by less than the penalty takes off it, so a seen token 1 loses to token 2.
    logits = np.array([-5.0, 2.0, 1.95, -5.0])
    greedy = {"temperature": 0.0, "repeat_penalty": 1.05}
    assert pick_token(logits, np.array([1]), greedy, np.random.default_rng(0)) == 2
    # A negative logit is pushed further down, not up.
    logits = np.array([-1.0, -1.02, -9.0])
    assert pick_token(logits, np.array([0]), greedy, np.random.default_rng(0)) == 1


def test_min_p_keeps_only_tokens_near_the_top() -> None:
    # At temperature 0.1 a 1-logit gap is a factor of e^10, far under min_p 0.15: only the top token survives.
    logits = np.array([3.0, 2.0, 2.0, 0.0])
    rng = np.random.default_rng(123)
    assert {pick_token(logits, np.array([], np.int64), DECODING, rng) for _ in range(50)} == {0}


def test_same_seed_same_choices() -> None:
    # Two near-tied tokens, so sampling really chooses; one seed must repeat its choices exactly.
    logits = np.array([1.0, 1.0, 0.99, -3.0])
    decoding = {"temperature": 1.0, "min_p": 0.0, "repeat_penalty": 1.0}

    def draws(seed: int) -> list[int]:
        rng = np.random.default_rng(seed)
        return [pick_token(logits, np.array([], np.int64), decoding, rng) for _ in range(20)]

    assert draws(7) == draws(7)
    assert len(set(draws(7))) > 1


class _FakeVision:
    def __init__(self) -> None:
        self.runs = 0

    def run(self, _outputs: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.runs += 1
        return [feeds["pixel_values"].reshape(-1, 2) * 2]


def _captioner() -> tuple[LfmOnnxCaptioner, _FakeVision]:
    m = LfmOnnxCaptioner.__new__(LfmOnnxCaptioner)
    vision = _FakeVision()
    m.sessions = {"vision": vision}
    m._cache_lock = threading.Lock()
    m._cached = None
    return m, vision


def _inp(pixels: list[float], shape: tuple[int, int] = (1, 1)) -> dict[str, np.ndarray]:
    return {
        "pixel_values": np.array(pixels, np.float32),
        "pixel_attention_mask": np.ones(len(pixels), np.int64),
        "spatial_shapes": np.array([shape], np.int64),
    }


def test_encode_cache_reuses_the_last_image() -> None:
    """Speed plan S3: the same pixels are encoded once; the cached tokens are the encoder's own and read-only."""
    m, vision = _captioner()
    first = m._features(_inp([1, 2, 3, 4]))
    again = m._features(_inp([1, 2, 3, 4]))
    assert vision.runs == 1
    assert again is first
    np.testing.assert_array_equal(first, [[2, 4], [6, 8]])
    assert not first.flags.writeable


def test_encode_cache_misses_on_other_pixels_or_shapes() -> None:
    m, vision = _captioner()
    m._features(_inp([1, 2, 3, 4]))
    m._features(_inp([1, 2, 3, 5]))
    assert vision.runs == 2
    m._features(_inp([1, 2, 3, 5], shape=(2, 2)))
    assert vision.runs == 3
    m._features(_inp([1, 2, 3, 4]))  # only the last image is kept
    assert vision.runs == 4


class _FakeOrt:
    """Stands in for `onnxruntime` in the constructor: records each session's file and options, or raises."""

    def __init__(self, fail_on: str | None = None, error: type[BaseException] = MemoryError) -> None:
        self.fail_on, self.error = fail_on, error
        self.built: list[tuple[str, Any]] = []
        self._lock = threading.Lock()

    class SessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0
            self.entries: dict[str, str] = {}

        def add_session_config_entry(self, key: str, value: str) -> None:
            self.entries[key] = value

    def InferenceSession(self, path: str, opts: Any, providers: list[str]) -> Any:
        if self.fail_on and path.replace("\\", "/").endswith(self.fail_on):
            raise self.error("fake build failure")
        with self._lock:
            self.built.append((path, opts))
        io = type("IO", (), {"name": "x"})()
        return type("Session", (), {"get_inputs": lambda _s: [io], "get_outputs": lambda _s: [io]})()


def _fake_modules(monkeypatch: Any, ort: _FakeOrt) -> None:
    import sys
    import types

    tok = type("Tok", (), {"eos_token_id": 0, "convert_tokens_to_ids": lambda _s, _t: 1})()
    processor = type("P", (), {"tokenizer": tok})()
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = lambda *a, **k: "C:/fake"  # type: ignore[attr-defined]
    tf = types.ModuleType("transformers")
    tf.AutoProcessor = type("AP", (), {"from_pretrained": staticmethod(lambda *a, **k: processor)})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "transformers", tf)


def test_parallel_load_builds_every_session_with_its_own_options(monkeypatch: Any) -> None:
    # R2: the threaded build must make the same sessions as the serial one, each with an unshared, identical config.
    from fusion_vision_mcp.constants import CAPTION_ONNX_FILES

    ort = _FakeOrt()
    _fake_modules(monkeypatch, ort)
    m = LfmOnnxCaptioner(parallel_load=True)
    assert set(m.sessions) == set(CAPTION_ONNX_FILES)
    assert sorted(p.replace("\\", "/").split("fake/")[1] for p, _ in ort.built) == sorted(CAPTION_ONNX_FILES.values())
    opts = [o for _, o in ort.built]
    assert len({id(o) for o in opts}) == len(opts)
    assert all(o.entries == {"session.set_denormal_as_zero": "1"} for o in opts)
    assert len({o.intra_op_num_threads for o in opts}) == 1


def test_a_failed_build_raises_its_own_type_on_both_paths(monkeypatch: Any) -> None:
    # The LFM -> Moondream2 fallback catches OSError, ImportError and MemoryError: a build failing on a worker
    # thread must surface as that same type, not wrapped.
    import pytest

    for parallel in (True, False):
        for error in (MemoryError, OSError):
            _fake_modules(monkeypatch, _FakeOrt(fail_on="decoder_model_merged_q8.onnx", error=error))
            with pytest.raises(error, match="fake build failure"):
                LfmOnnxCaptioner(parallel_load=parallel)
