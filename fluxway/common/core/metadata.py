"""Canonical MessagePack metadata serialization and digest helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from enum import Enum
from typing import Any, cast

import msgpack as _msgpack  # type: ignore[import-untyped]


def packb(value: Any, **kwargs: Any) -> bytes:
    return cast(bytes, _msgpack.packb(value, **kwargs))


def unpackb(
    payload: bytes | bytearray | memoryview,
    **kwargs: Any,
) -> Any:
    return _msgpack.unpackb(payload, **kwargs)


def _canonical_metadata(value: Any) -> Any:
    if isinstance(value, Enum):
        return _canonical_metadata(value.value)
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("metadata mappings require string keys")
        return {key: _canonical_metadata(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [_canonical_metadata(item) for item in value]
    return value


def pack_metadata(value: Any) -> bytes:
    return packb(_canonical_metadata(value), use_bin_type=True, strict_types=True)


def unpack_metadata(payload: bytes) -> Any:
    if not isinstance(payload, bytes):
        raise TypeError("metadata payload must be bytes")
    try:
        value = unpackb(payload, raw=False)
        if pack_metadata(value) != payload:
            raise ValueError("noncanonical encoding")
    except (TypeError, ValueError) as error:
        raise ValueError("metadata is not canonical MessagePack") from error
    return value


def metadata_digest(value: Any) -> str:
    return hashlib.sha256(pack_metadata(value)).hexdigest()
