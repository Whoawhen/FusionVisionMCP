"""What a client reads when a tool refuses something. mcp 2.4 sends the text of a `ToolError` only, so an exception with
a helpful message is not enough: these go through a real client session. No model is loaded."""

import sys
from pathlib import Path
from typing import Any, cast

import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import TextContent

from fusion_vision_mcp.memory import ModelMemoryError
from fusion_vision_mcp.tools import _PresentableResults

SAMPLE = str(Path(__file__).parent / "sample.jpg")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_a_client_is_told_why(tmp_path: Path) -> None:
    broken_pdf = tmp_path / "broken.pdf"
    broken_pdf.write_bytes(b"%PDF-1.4\nnothing here")
    not_an_image = tmp_path / "notes.png"
    not_an_image.write_bytes(b"just text")
    cases: list[tuple[str, dict[str, Any], str]] = [
        ("score_aesthetics", {"src": "https://example.com/a.png"}, "--allow-urls"),
        ("score_aesthetics", {"src": str(not_an_image)}, "It opens PNG, JPEG, WebP"),
        ("score_aesthetics", {"src": str(broken_pdf)}, "could not be opened as a PDF"),
        ("score_aesthetics", {"src": str(tmp_path / "missing.png")}, "missing.png"),
        ("score_aesthetics", {"src": SAMPLE, "pages": [2]}, "out of range"),
        ("query_image", {"src": SAMPLE, "question": "x" * 2001}, "at most 2000 characters"),
    ]
    if sys.platform == "win32":  # elsewhere this is not a network path, only a file that does not exist
        cases.append(("score_aesthetics", {"src": r"\\192.0.2.1\share\a.png"}, "--allow-local-network"))
    server = StdioServerParameters(command=sys.executable, args=["-m", "fusion_vision_mcp"])
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        for tool, arguments, expected in cases:
            res = await session.call_tool(tool, arguments)
            text = cast(TextContent, res.content[0]).text
            assert res.is_error and expected in text, (arguments, text)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (ValueError("give a box"), True),
        (FileNotFoundError(2, "No such file", "a.png"), True),
        (ModelMemoryError("not enough memory for SAM 3"), True),
        (RuntimeError("internal detail"), False),
        (KeyError("internal detail"), False),
        (ImportError("cannot import name 'internal_detail'"), False),
        (ModuleNotFoundError("No module named 'internal_detail'", name="internal_detail"), False),
    ],
)
async def test_only_expected_errors_carry_their_text(error: Exception, shown: bool) -> None:
    mcp = MCPServer("test")

    @_PresentableResults(mcp).tool()
    def fails() -> dict[str, int]:
        raise error

    with pytest.raises(ToolError) as caught:
        await mcp.call_tool("fails", {})
    assert (str(error) in str(caught.value)) is shown


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("module", "extra"),
    [
        ("torch", "--extra cu130"),
        ("rapidocr.utils.process_img", "--extra ocr-specialist"),
        ("onnxruntime", "--extra iqa"),
    ],
)
async def test_a_missing_extra_says_what_to_install(module: str, extra: str) -> None:
    mcp = MCPServer("test")

    @_PresentableResults(mcp).tool()
    def fails() -> dict[str, int]:
        raise ModuleNotFoundError(f"No module named {module!r}", name=module)

    with pytest.raises(ToolError) as caught:
        await mcp.call_tool("fails", {})
    text = str(caught.value)
    assert module.partition(".")[0] in text and extra in text
    assert "uv sync --extra cpu --extra ocr-specialist --extra iqa" in text


@pytest.mark.anyio
async def test_a_package_that_cannot_load_says_why() -> None:
    mcp = MCPServer("test")

    @_PresentableResults(mcp).tool()
    def fails() -> dict[str, int]:
        raise ImportError("libGL.so.1: cannot open shared object file\nmore", name="cv2", path="/x/cv2.abi3.so")

    with pytest.raises(ToolError) as caught:
        await mcp.call_tool("fails", {})
    text = str(caught.value)
    assert "`cv2` is installed but could not be loaded: libGL.so.1: cannot open" in text and "/x/" not in text
