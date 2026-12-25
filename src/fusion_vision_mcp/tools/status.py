"""`server_status`: what the server holds in memory, and why a call was slow or refused."""

from dataclasses import asdict
from typing import Any

from mcp.server.mcpserver import Context, MCPServer

from fusion_vision_mcp import access
from fusion_vision_mcp.params import LOCAL_STATUS
from fusion_vision_mcp.protocols import AppContext


def register(mcp: MCPServer) -> None:
    @mcp.tool(annotations=LOCAL_STATUS)
    def server_status(ctx: Context[AppContext]) -> dict[str, Any]:
        """Report which models are loaded, what memory they hold and what is free, heavy calls running now, and recent loads,
        failed loads, releases and refusals with their reasons.

        Call it when a vision call was unexpectedly slow (usually a model being reloaded) or was refused for lack of memory.
        The server frees idle models by itself, so a refusal means the loaded ones were in use: wait and retry. Loads no model
        and returns at once. `image_sources` says whether URLs and the local network are allowed.
        """
        sources = {"image_sources": asdict(access.current())}
        app = ctx.request_context.lifespan_context
        if app.memory is None:
            return {"managed": False, **sources}
        return {"managed": True, **app.memory.status(), **sources}
