"""JSON-only wire format (no pickle) shared by the GPU client and server: bytes travel as base64."""

from __future__ import annotations

import base64
from typing import Any


def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii") if data else ""


def _b64d(s: str | None) -> bytes:
    return base64.b64decode(s) if s else b""


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy types and raw bytes (e.g. contact-sheet JPEG thumbs) to JSON-safe values."""
    if isinstance(obj, bytes):
        return {"__b64__": _b64e(obj)}
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def _from_json_safe(obj: Any) -> Any:
    """Restore base64-wrapped bytes (`{"__b64__": ...}`) inside JSON values."""
    if isinstance(obj, dict):
        if len(obj) == 1 and isinstance(obj.get("__b64__"), str):
            return _b64d(obj["__b64__"])
        return {k: _from_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_from_json_safe(v) for v in obj]
    return obj
