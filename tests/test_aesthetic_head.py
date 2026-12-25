"""The aesthetic head's cached download: checked on every load, replaced when damaged, never half written."""

import hashlib
import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from fusion_vision_mcp import aesthetic


@pytest.fixture
def head(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """A tiny stand-in checkpoint, its cache path, and a count of downloads."""
    buffer = io.BytesIO()
    torch.save({"w": torch.ones(2)}, buffer)
    served = SimpleNamespace(content=buffer.getvalue(), raise_for_status=lambda: None)
    state = SimpleNamespace(path=tmp_path / "aesthetic_head.pth", served=served, downloads=0)

    def get(*a: Any, **k: Any) -> Any:
        state.downloads += 1
        return served

    monkeypatch.setattr(aesthetic, "_cache_path", lambda: state.path)
    monkeypatch.setattr(aesthetic, "_HEAD_SHA256", hashlib.sha256(served.content).hexdigest())
    monkeypatch.setattr(aesthetic.requests, "get", get)
    return state


def test_a_damaged_cached_file_is_replaced_and_a_good_one_is_kept(head: Any) -> None:
    head.path.write_bytes(b"cut short")
    for _ in range(2):
        assert torch.equal(aesthetic._load_head_state_dict()["w"], torch.ones(2))
    assert head.downloads == 1
    assert [p.name for p in head.path.parent.iterdir()] == ["aesthetic_head.pth"]


def test_a_wrong_download_leaves_no_file(head: Any) -> None:
    head.served.content = b"something else"
    with pytest.raises(ValueError, match="checksum mismatch"):
        aesthetic._load_head_state_dict()
    assert list(head.path.parent.iterdir()) == []
