"""The documentation must match the code: no dead links, and nothing a user can set left undocumented."""

import re
import subprocess
from pathlib import Path

import pytest
from mcp.server.mcpserver import MCPServer

from fusion_vision_mcp.cli import main
from fusion_vision_mcp.tools import register_all

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = (ROOT / "README_DETAILED.md").read_text(encoding="utf-8")
_LINK = re.compile(r"\]\(([^)\s]+)\)")


@pytest.fixture(scope="module")
def anyio_backend() -> str:
    return "asyncio"


def _tracked() -> set[Path]:
    """Files a visitor gets: tracked, or about to be, and not removed."""
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return {(ROOT / line).resolve() for line in listed.stdout.splitlines() if (ROOT / line).exists()}


def _anchors(path: Path) -> set[str]:
    """The anchors GitHub gives a Markdown file's headings."""
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    headings = re.findall(r"^#+ +(.+?) *$", text, flags=re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


def test_no_document_links_to_a_missing_file_or_heading() -> None:
    files = _tracked()
    dead = []
    for doc in sorted(f for f in files if f.suffix == ".md"):
        for link in _LINK.findall(doc.read_text(encoding="utf-8")):
            if re.match(r"[a-z]+:", link):
                continue
            name, _, anchor = link.partition("#")
            target = (doc.parent / name).resolve() if name else doc
            exists = target in files or any(target in f.parents for f in files)
            if not exists or (anchor and target.suffix == ".md" and anchor not in _anchors(target)):
                dead.append(f"{doc.relative_to(ROOT).as_posix()}: {link}")
    assert dead == []


@pytest.mark.anyio
async def test_every_tool_and_parameter_is_in_the_reference() -> None:
    mcp = MCPServer("docs")
    register_all(mcp)
    sections = dict(re.findall(r"^### (\w+)\n(.*?)(?=^##)", REFERENCE, flags=re.MULTILINE | re.DOTALL))
    # Shared by nearly every tool, so explained once, above the tool sections.
    shared = REFERENCE.split("## Images and pages")[1].split("\n## ")[0]
    missing = [name for name in ("src", "srcs", "pages") if f"`{name}" not in shared]
    for tool in await mcp.list_tools():
        section = sections.get(tool.name)
        if section is None:
            missing.append(tool.name)
            continue
        own = set(tool.input_schema["properties"]) - {"src", "srcs", "pages"}
        missing += [f"{tool.name}.{p}" for p in sorted(own) if not re.search(rf"`{p}\b", section)]
    assert missing == []


def test_every_option_is_in_the_reference() -> None:
    options = {opt for param in main.params for opt in param.opts if opt.startswith("--")}
    assert sorted(opt for opt in options if not re.search(re.escape(opt) + r"(?![\w-])", REFERENCE)) == []
