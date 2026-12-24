"""The `.mcpb` bundle starts the server on the locked packages, with everything the tools need."""

import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent
MANIFEST = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
ARGS: list[str] = MANIFEST["server"]["mcp_config"]["args"]


def test_the_bundle_uses_the_lockfile() -> None:
    assert MANIFEST["server"]["mcp_config"]["command"] == "uv"
    assert ARGS[:2] == ["run", "--project"] and "--frozen" in ARGS
    ignored = (ROOT / ".mcpbignore").read_text(encoding="utf-8").split()
    assert not {"uv.lock", "pyproject.toml", "src/", "README.md", "LICENSE"} & set(ignored)


def test_the_bundle_installs_every_extra() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = {ARGS[i + 1] for i, arg in enumerate(ARGS) if arg == "--extra"}
    # cpu and cu130 are the two torch builds; the user picks one.
    assert extras == set(project["optional-dependencies"]) - {"cpu", "cu130"} | {"${user_config.device}"}
    assert MANIFEST["user_config"]["device"]["default"] == "cpu"
