"""Every model download names a commit, and only Moondream2 may run code from its repository.

Read from the source rather than by loading models, so a new loader is covered the day it is written.
"""

import ast
import re
from pathlib import Path

import pytest

from fusion_vision_mcp import constants, defect_probe

SRC = Path(constants.__file__).parent
DOWNLOADERS = {"from_pretrained", "hf_hub_download", "snapshot_download"}
#: Reads a folder that `snapshot_download` already fetched at a pinned commit.
LOCAL_FOLDER_CALLS = {("lfm3_onnx.py", "AutoTokenizer.from_pretrained(str(root), config=PretrainedConfig())")}
COMMIT = re.compile(r"[0-9a-f]{40}")


def _calls() -> list[tuple[str, ast.Call]]:
    found = []
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                if name in DOWNLOADERS:
                    found.append((path.relative_to(SRC).as_posix(), node))
    return found


def test_every_download_names_a_revision() -> None:
    calls = _calls()
    assert len(calls) > 20, "the scan no longer finds the loaders"
    unpinned = [
        f"{name}:{node.lineno}"
        for name, node in calls
        if "revision" not in {k.arg for k in node.keywords} and (name, ast.unparse(node)) not in LOCAL_FOLDER_CALLS
    ]
    assert unpinned == []


def test_only_moondream_runs_repository_code() -> None:
    trusting = {
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.keyword)
        and node.arg == "trust_remote_code"
        and not (isinstance(node.value, ast.Constant) and node.value.value is False)
    }
    assert trusting == {"moondream.py"}


def test_revision_constants_are_full_commits() -> None:
    pins = {n: v for n, v in vars(constants).items() if n.endswith("_REVISION")} | constants.MODEL_REVISIONS
    assert [n for n, v in pins.items() if not COMMIT.fullmatch(v)] == []


@pytest.mark.parametrize(
    "model_id",
    [
        constants.DEFAULT_FLORENCE2_MODEL,
        constants.DEFAULT_GROUNDING_DINO_MODEL,
        constants.DEFAULT_SAM3_MODEL,
        constants.DEFAULT_SAM2_MODEL,
        constants.DEFAULT_AESTHETIC_MODEL,
        constants.DEFAULT_IQA_MODEL,
        defect_probe.load_probe()["backbone_model"],
    ],
)
def test_default_models_are_pinned(model_id: str) -> None:
    assert COMMIT.fullmatch(constants.model_revision(model_id))


def test_a_model_the_user_chose_follows_its_own_main() -> None:
    assert constants.model_revision("florence-community/Florence-2-base") == "main"
