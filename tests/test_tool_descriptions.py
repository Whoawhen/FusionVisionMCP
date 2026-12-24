"""Guards on the text a calling agent reads at tool-selection time.

Tools are registered on a bare server, so this loads no model and stays fast.
"""

import ast
import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest
from mcp.server.mcpserver import MCPServer

import fusion_vision_mcp
from fusion_vision_mcp.instructions import SERVER_INSTRUCTIONS
from fusion_vision_mcp.tools import register_all

# A caller cannot open CLAUDE.md, the benchmark tree or a spec/sprint number, and a
# version stamp describes history rather than current behaviour.
_INTERNAL_REFERENCE = re.compile(
    r"\bSpec \d+|CLAUDE\.md|benchmarks/|Sprint \d+|\bv\d+\.\d+\.\d+\b"
    r"|\b[Rr]ounds? \d+|\b[Pp]hase \d+|\bGate [A-Z0-9]|VisionBench|_gate\.py"
)

# Claude Code cuts server instructions and upfront descriptions at 4,096 characters (2,048 before v2.1.296).
_MAX_TEXT = 2_000
_MAX_PARAM = 400
_LONG_PARAMS = {"ocr.tables": 750, "query_image.structured_analysis": 750}
_MAX_TOOL_LIST = 50_000

# EasyOCR replaced the head this advice was written about; routing text away from
# `ocr` sends it to a model that paraphrases.
_STALE_OCR_ROUTING = re.compile(r"ocr\W{0,3}\s*(tool\s+)?misreads", re.IGNORECASE)


@pytest.fixture(scope="module")
def anyio_backend() -> str:
    return "asyncio"


async def _descriptions() -> list[tuple[str, str]]:
    mcp = MCPServer("descriptions")
    register_all(mcp)
    found = []
    for tool in await mcp.list_tools():
        found.append((tool.name, tool.description or ""))
        for name, prop in tool.input_schema["properties"].items():
            found.append((f"{tool.name}.{name}", prop.get("description", "")))
    return found


@pytest.mark.anyio
async def test_every_tool_and_parameter_is_described() -> None:
    missing = [where for where, text in await _descriptions() if not text.strip()]
    assert missing == []


@pytest.mark.anyio
async def test_descriptions_carry_no_internal_references() -> None:
    leaks = [(where, _INTERNAL_REFERENCE.findall(text)) for where, text in await _descriptions()]
    assert [leak for leak in leaks if leak[1]] == []


@pytest.mark.anyio
async def test_no_description_routes_text_reading_away_from_ocr() -> None:
    stale = [where for where, text in await _descriptions() if _STALE_OCR_ROUTING.search(text)]
    assert stale == []


def _tools() -> list[Any]:
    mcp = MCPServer("descriptions")
    register_all(mcp)
    return list(asyncio.run(mcp.list_tools()))


def test_the_tool_list_fits_what_a_client_shows() -> None:
    tools = _tools()
    long = {t.name: len(t.description or "") for t in tools if len(t.description or "") > _MAX_TEXT}
    for t in tools:
        for name, prop in t.input_schema["properties"].items():
            where, size = f"{t.name}.{name}", len(prop.get("description", ""))
            if size > _LONG_PARAMS.get(where, _MAX_PARAM):
                long[where] = size
    assert long == {}
    assert sum(len(json.dumps(t.model_dump(exclude_none=True, mode="json"))) for t in tools) < _MAX_TOOL_LIST


def test_every_tool_says_whether_it_writes_files() -> None:
    hints = {t.name: t.annotations for t in _tools()}
    assert all(hints.values())
    writers = {name for name, a in hints.items() if not a.read_only_hint}
    assert writers == {"detect_objects", "count_objects", "segment", "estimate_depth"}
    assert all(hints[name].destructive_hint is False for name in writers)


def test_server_instructions_fit_and_name_every_tool_a_caller_picks_by_question() -> None:
    assert len(SERVER_INSTRUCTIONS) <= _MAX_TEXT
    assert not _INTERNAL_REFERENCE.search(SERVER_INSTRUCTIONS)
    names = {t.name for t in _tools()}
    quoted = set(re.findall(r"`([a-z_]+)", SERVER_INSTRUCTIONS))
    assert quoted <= names
    # `process` and `dense_region_caption` are niche; the last sentence covers the two scoring tools by description.
    assert names - quoted <= {"process", "dense_region_caption", "score_aesthetics", "measure_framing"}


def _docstrings(tree: ast.AST) -> set[int]:
    owners = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    # A bare string statement is documentation too (attribute docstrings).
    return {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)} | {
        id(o.body[0]) for o in ast.walk(tree) if isinstance(o, owners) and o.body
    }


def test_no_string_a_result_can_carry_cites_internal_work() -> None:
    """Result notes and bases are read by the calling model, which cannot open a benchmark round or a gate script."""
    leaks = []
    for path in Path(fusion_vision_mcp.__file__).parent.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skip = _docstrings(tree)
        leaks += [
            f"{path.name}:{n.lineno}: {n.value[:80]}"
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant)
            and isinstance(n.value, str)
            and id(n) not in skip
            and _INTERNAL_REFERENCE.search(n.value)
        ]
    assert leaks == []
