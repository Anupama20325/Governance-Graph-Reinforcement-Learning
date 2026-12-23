"""
GGRL Canonical JSON Specification v1 (GCJS-v1).
Deterministic, cross-platform serialization for cryptographic hashing and signing.
Strictly prohibits floats: all numerical quantities must be integers (e.g. micro-units).
"""

import json
from typing import Any


def _check_no_floats(obj: Any) -> None:
    """Recursively ensure zero float objects exist in the payload."""
    if isinstance(obj, float):
        raise TypeError(f"GCJS-v1 violation: Floats are prohibited in canonical serialization: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"GCJS-v1 violation: Dict keys must be strings, got {type(k)}")
            _check_no_floats(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _check_no_floats(item)


def canonical_json(obj: Any) -> str:
    """
    Serialize object to canonical JSON string:
    - Keys sorted by Unicode code points
    - Separators without whitespace (',', ':')
    - Strict integer-only enforcement for numbers
    - No NaN, Infinity, or Floats
    """
    _check_no_floats(obj)
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False
    )


def canonical_bytes(obj: Any) -> bytes:
    """Encode canonical JSON string as UTF-8 bytes."""
    return canonical_json(obj).encode("utf-8")

