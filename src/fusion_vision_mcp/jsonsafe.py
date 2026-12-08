"""Make tool results valid JSON: a non-finite float becomes None (`null`).

`geometry` returns `nan` for what it could not measure (a relation between empty masks, the
lobe strength of a convex shape, thirds offsets without a box), and the MCP SDK serialises
results with `pydantic_core.to_json`, which writes a bare `NaN` / `Infinity`. Neither is JSON
(RFC 8259), so a strict client fails to parse the whole reply. The internal helpers keep `nan`,
because their `isnan` / `isfinite` guards depend on it; results are cleaned once, on the way out
of each tool (`tools.register_all`). Output_And_Ingestion_Plan step 8, 2026-12-07.
"""

import math
from typing import Any


def finite_json(value: Any) -> Any:
    """`value` with every non-finite float (in nested dicts, lists and tuples) replaced by None.

    Everything else is returned unchanged, including key order and container type.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite_json(item) for item in value]
    if isinstance(value, tuple):
        return tuple(finite_json(item) for item in value)
    return value
