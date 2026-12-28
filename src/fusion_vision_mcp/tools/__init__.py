"""MCP tool definitions, grouped by domain.

`server()` used to hold every tool inline, which is a large part of why the package
entry point reached 1,900 lines. Each module here registers its own tools against the
server; `register_all` fixes the order they are declared in, which is the order a
client sees them listed.
"""

import functools
import logging
from collections.abc import Callable
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.utilities.func_metadata import func_metadata
from mcp.types import CallToolResult, ContentBlock, TextContent

from fusion_vision_mcp.install_advice import install_advice
from fusion_vision_mcp.memory import ModelMemoryError
from fusion_vision_mcp.present import compact_text, presentable
from fusion_vision_mcp.tools import aesthetics, detection, status, text, vqa

logger = logging.getLogger(__name__)

#: Failures a caller can act on: a bad argument or refused source, a file or download that can't be read, no memory for a
#: model. Since mcp 2.4 the client gets the text of a `ToolError` only, so these are passed on as one. A missing or
#: broken optional package is passed on as `install_advice`. Anything else is a crash: the client learns only that the
#: tool failed, and the log has the rest.
_EXPLAINED = (ValueError, OSError, ModelMemoryError)


class _PresentableResults:
    """`mcp` as the tool modules see it: `tool()` registers a function whose result leaves through `presentable`, with
    its text blocks as compact JSON. The structured content is the SDK's own conversion of the same value.

    `functools.wraps` keeps the signature, annotations and docstring the SDK reads (it follows `__wrapped__`), so the
    listed tools and their schemas are unchanged; `tests/test_jsonsafe.py` checks that.
    """

    def __init__(self, mcp: MCPServer) -> None:
        self._mcp = mcp

    def tool(self, *args: Any, **kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        register = self._mcp.tool(*args, **kwargs)

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            # Only the output half is used, so the context argument is skipped rather than modelled.
            metadata = func_metadata(fn, skip_names=["ctx"])

            @functools.wraps(fn)
            def present(*a: Any, **kw: Any) -> Any:
                try:
                    value = presentable(fn(*a, **kw))
                except _EXPLAINED as exc:
                    logger.info("%s failed", fn.__name__, exc_info=True)
                    raise ToolError(install_advice(exc) or str(exc)) from exc
                except ImportError as exc:
                    advice = install_advice(exc)
                    if advice is None:
                        raise
                    logger.info("%s failed", fn.__name__, exc_info=True)
                    raise ToolError(advice) from exc
                converted = metadata.convert_result(value)
                if not isinstance(converted, CallToolResult):
                    return converted
                content: list[ContentBlock] = [TextContent(type="text", text=t) for t in compact_text(value)]
                return CallToolResult(content=content, structured_content=converted.structured_content)

            register(present)
            return fn

        return decorator


def register_all(mcp: MCPServer) -> None:
    """Attach every tool to `mcp`, each returning `presentable` results."""
    wrapped: Any = _PresentableResults(mcp)
    text.register(wrapped)
    detection.register(wrapped)
    vqa.register(wrapped)
    aesthetics.register(wrapped)
    status.register(wrapped)


__all__ = ["register_all"]
