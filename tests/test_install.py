"""The install a new user gets: one OpenCV that needs no desktop, and `uv run` commands that keep the chosen extras."""

import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPENCV = "opencv-contrib-python-headless"
OTHER_OPENCVS = {"opencv-python", "opencv-python-headless", "opencv-contrib-python"}


def _never_installed(lines: list[str]) -> set[str]:
    """The packages an override list switches off."""
    pairs = (line.replace('"', "'").split(";") for line in lines if ";" in line and not line.startswith("#"))
    return {name.strip() for name, marker in pairs if marker.strip() == "sys_platform == 'never'"}


def test_only_the_headless_contrib_opencv_is_installed() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extra = project["project"]["optional-dependencies"]["ocr-specialist"]
    assert [d.split("==")[0] for d in extra if d.startswith("opencv")] == [OPENCV]
    assert _never_installed(project["tool"]["uv"]["override-dependencies"]) >= OTHER_OPENCVS
    tool = (ROOT / "scripts" / "tool_overrides.txt").read_text(encoding="utf-8").splitlines()
    assert _never_installed(tool) >= OTHER_OPENCVS


def test_the_lock_file_installs_no_other_opencv() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    needed = {
        dep["name"]
        for package in lock["package"]
        for deps in (package.get("dependencies", []), *package.get("optional-dependencies", {}).values())
        for dep in deps
        if dep["name"].startswith("opencv") and dep.get("marker") != "sys_platform == 'never'"
    }
    assert needed == {OPENCV}


def test_documented_run_commands_keep_the_installed_extras() -> None:
    """A plain `uv run` reinstalls without `--extra cpu`, which on Linux swaps in the CUDA build of PyTorch."""
    listed = subprocess.run(["git", "ls-files", "*.md", "*.yml"], cwd=ROOT, capture_output=True, text=True, check=True)
    bare = [
        f"{name}: {line.strip()}"
        for name in listed.stdout.splitlines()
        if (ROOT / name).exists()
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines()
        if re.search(r"""\brun["']?,?\s+["']?fusion-vision-mcp""", line)
    ]
    assert bare == []
