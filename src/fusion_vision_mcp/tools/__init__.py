"""MCP tool definitions, grouped by domain.

`server()` used to hold all eleven inline, which is a large part of why the package
entry point reached 1,900 lines. Each module here registers its own tools against the
server; `register_all` fixes the order they are declared in, which is the order a
client sees them listed.
"""

import functools
from collections.abc import Callable
from typing import Any

from mcp.server.mcpserver import MCPServer

from fusion_vision_mcp.jsonsafe import finite_json
from fusion_vision_mcp.tools import aesthetics, detection, status, text, vqa


class _FiniteResults:
    """`mcp` as the tool modules see it: `tool()` registers a function whose result is passed through `finite_json`.

    `functools.wraps` keeps the signature, annotations and docstring the SDK reads (it follows `__wrapped__`), so the
    listed tools and their schemas are unchanged; `tests/test_jsonsafe.py` checks that.
    """

    def __init__(self, mcp: MCPServer) -> None:
        self._mcp = mcp

    def tool(self, *args: Any, **kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        register = self._mcp.tool(*args, **kwargs)

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(fn)
            def finite(*a: Any, **kw: Any) -> Any:
                return finite_json(fn(*a, **kw))

            register(finite)
            return fn

        return decorator


def register_all(mcp: MCPServer) -> None:
    """Attach every tool to `mcp`, each returning JSON-safe results (`finite_json`)."""
    wrapped: Any = _FiniteResults(mcp)
    text.register(wrapped)
    detection.register(wrapped)
    vqa.register(wrapped)
    aesthetics.register(wrapped)
    status.register(wrapped)


__all__ = ["register_all"]
