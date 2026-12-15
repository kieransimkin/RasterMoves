"""Optional, versioned workflow registration carried by the existing bitmap wire protocol."""
from __future__ import annotations

from math import isfinite
import re

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@+-]{0,191}\Z")
ROLES = {"fragment", "output", "cached", "intermediate"}


def checked_workflow(value):
    """Copy only known fields; return None for unregistered/invalid metadata.

    Coordinates are source-normalized XYWH, not tile pixels. A workflow can
    span processes; its explicit run ID must not be reused for unrelated work.
    """
    if not isinstance(value, dict) or value.get("schema") != 1:
        return None
    if any(not isinstance(value.get(k), str) or not _ID.fullmatch(value[k]) for k in ("id", "node")):
        return None
    parents = value.get("parents", [])
    if (not isinstance(parents, (list, tuple)) or len(parents) > 32 or
            any(not isinstance(p, str) or not _ID.fullmatch(p) or p == value["node"] for p in parents)):
        return None
    result = {"schema": 1, "id": value["id"], "node": value["node"], "parents": list(dict.fromkeys(parents))}
    for k in ("label", "title", "kind"):
        v = value.get(k)
        if not isinstance(v, str) or not 0 < len(v) <= 160 or any(ord(c) < 32 for c in v):
            return None
        result[k] = v
    zoom = value.get("zoom")
    if zoom is not None:
        if type(zoom) not in (int, float) or not 0 < zoom <= 1e12 or not isfinite(zoom):
            return None
        result["zoom"] = zoom
    xywh = value.get("world_xywh")
    if xywh is not None:
        if (not isinstance(xywh, (tuple, list)) or len(xywh) != 4 or
                any(type(v) not in (float, int) or abs(v) > 1e6 or not isfinite(v) for v in xywh) or
                min(xywh[2:]) < 1e-15):
            return None
        result["world_xywh"] = list(xywh)
    return result
