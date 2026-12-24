"""Annotated parameter types shared by the MCP tools.

These carry the `Field(description=...)` text a calling agent reads at tool-selection
time, so they are part of the server's public contract, not decoration. They lived as
locals inside `server()` until the tools were split into their own modules.
"""

import os
from typing import Annotated, Final, Literal

from mcp.types import ToolAnnotations
from pydantic import Field

#: Tool hints for clients that ask before running a tool. `src` may be a URL, hence the open world.
READ_ONLY: Final = ToolAnnotations(read_only_hint=True, open_world_hint=True)
#: Tools that can write new PNG/JPEG files to the server's temp folder; they never change or delete the caller's files.
WRITES_TEMP_FILES: Final = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True)
LOCAL_STATUS: Final = ToolAnnotations(read_only_hint=True, open_world_hint=False)

ImagePath = Annotated[
    os.PathLike[str] | str,
    Field(
        description=(
            "Path of a local image or PDF. An http(s) URL or network share works only if the server was started to "
            "allow it. A PDF is read as one image per page; tools that "
            "return a list give one entry per page."
        )
    ),
]
#: Longest question a tool accepts: far above any real one, and it bounds the time the question patterns can take.
MAX_QUESTION_CHARS: Final[int] = 2000


def require_text(value: str, name: str) -> None:
    """Refuse a blank name or question: a model given nothing to look for still answers something."""
    if not value.strip():
        raise ValueError(f"{name} is empty.")


CustomPrompt = Annotated[
    str,
    Field(
        description=(
            "A Florence-2 task token, e.g. '<OD>', '<CAPTION>', '<REGION_PROPOSAL>'. Plain English returns nonsense."
        )
    ),
]
Operation = Annotated[
    Literal["caption", "ocr", "detect", "count", "dense_caption", "query"],
    Field(
        description=(
            "Which tool to run: 'caption', 'ocr' (any text), 'detect' (where; needs `object_name`), 'count' (how many; "
            "needs `object_name`), 'dense_caption', or 'query' (needs `question`)."
        )
    ),
]
Pages = Annotated[
    list[int] | None,
    Field(description="PDF or multi-page TIFF pages to process, numbered from 1, e.g. [1, 3]. Default: every page."),
]
