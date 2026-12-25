import pytest
from PIL import Image

try:
    from fusion_vision_mcp.image_quality import HAS_ONNX, ImageQuality
except ImportError:
    HAS_ONNX = False


@pytest.mark.skipif(not HAS_ONNX, reason="onnxruntime or huggingface_hub not installed")
def test_image_quality_musiq() -> None:
    iqa = ImageQuality()

    # Create a dummy image
    img = Image.new("RGB", (224, 224), color=(128, 128, 128))

    result = iqa.score(img)

    assert "technical_quality" in result
    assert "model" in result
    assert result["model"] == "86Cao/IQA-ONNX-Models/musiq_model"
    assert isinstance(result["technical_quality"], float)


@pytest.mark.skipif(not HAS_ONNX, reason="onnxruntime or huggingface_hub not installed")
def test_image_quality_always_runs_on_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import fusion_vision_mcp.image_quality as iq

    seen: dict[str, object] = {}

    class _FakeSession:
        def __init__(self, path: str, providers: list[str] | None = None) -> None:
            seen["providers"] = providers

        def get_inputs(self) -> list[object]:
            return [type("Inp", (), {"name": "input"})()]

    monkeypatch.setattr(iq, "hf_hub_download", lambda *a, **kw: "fake.onnx")
    monkeypatch.setattr(iq.ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(iq.ort, "InferenceSession", _FakeSession)

    iq.ImageQuality()._load_model()
    assert seen["providers"] == ["CPUExecutionProvider"]


@pytest.mark.skipif(not HAS_ONNX, reason="onnxruntime or huggingface_hub not installed")
def test_image_quality_download_failure_raises_oserror(monkeypatch: pytest.MonkeyPatch) -> None:
    import fusion_vision_mcp.image_quality as iq

    def _boom(*a: object, **kw: object) -> str:
        raise ConnectionError("offline")

    monkeypatch.setattr(iq, "hf_hub_download", _boom)
    with pytest.raises(OSError, match="Could not obtain the MUSIQ ONNX weights"):
        iq.ImageQuality()._load_model()


def test_image_quality_without_onnxruntime_names_the_package(monkeypatch: pytest.MonkeyPatch) -> None:
    import fusion_vision_mcp.image_quality as iq

    monkeypatch.setattr(iq, "HAS_ONNX", False)
    with pytest.raises(ModuleNotFoundError) as caught:
        iq.ImageQuality()
    assert caught.value.name == "onnxruntime"


def test_a_missing_onnxruntime_is_explained_in_the_score() -> None:
    from types import SimpleNamespace
    from typing import Any

    from fusion_vision_mcp.analysis import _enrich_aesthetics

    def score(image: object) -> dict[str, Any]:
        raise ModuleNotFoundError("Technical IQA requires `onnxruntime`.", name="onnxruntime")

    app: Any = SimpleNamespace(iqa=SimpleNamespace(score=score))
    result: dict[str, Any] = {}
    _enrich_aesthetics(app, Image.new("RGB", (4, 4)), result, None)
    assert "--extra iqa" in result["technical_quality_error"]
