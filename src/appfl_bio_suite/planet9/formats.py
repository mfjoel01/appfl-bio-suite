"""Model file formats the merge job can read and write.

The browser SDK never looks inside a model file. Only the site's trainer (the Wasm
module) and these codecs do. Each codec turns bytes into the ``{name: tensor}``
dictionary APPFL aggregates, and back.

``safetensors``
    The format the hello world uses: an 8-byte header length, a JSON header, then raw
    little-endian tensor data. It cannot carry code, unlike pickle, and a browser can read
    it with a ``DataView``. Implemented here without the ``safetensors`` package, which
    the suite does not depend on.

``optic-patch``
    The Optic model's format. Registered so a manifest that names it fails with a clear
    reason. Building it needs one real model file and an answer to whether the current
    merge averages parameters or sums counts.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Mapping
from typing import Protocol

import numpy as np
import torch

SAFETENSORS = "safetensors"
OPTIC_PATCH = "optic-patch"

# Upper bounds that keep a hostile file from allocating unbounded memory before any check.
MAX_HEADER_BYTES = 16 * 1024 * 1024
MAX_TENSORS = 100_000

_DTYPES: dict[str, np.dtype] = {
    "F64": np.dtype("<f8"),
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
    "I16": np.dtype("<i2"),
    "I8": np.dtype("i1"),
    "U8": np.dtype("u1"),
    "BOOL": np.dtype("?"),
}
_CODES = {(dtype.kind, dtype.itemsize): code for code, dtype in _DTYPES.items()}


class FormatError(ValueError):
    """A model file is malformed or does not match what was expected."""


class FormatUnavailable(FormatError):
    """The format is known but cannot be read or written yet."""


class ModelCodec(Protocol):
    name: str

    def decode(self, data: bytes) -> dict[str, torch.Tensor]: ...

    def encode(
        self, state: Mapping[str, torch.Tensor], metadata: Mapping[str, str] | None = None
    ) -> bytes: ...


class SafetensorsCodec:
    name = SAFETENSORS

    def encode(
        self, state: Mapping[str, torch.Tensor], metadata: Mapping[str, str] | None = None
    ) -> bytes:
        return encode_safetensors(state, metadata)

    def decode(self, data: bytes) -> dict[str, torch.Tensor]:
        return decode_safetensors(data)[0]


class OpticPatchCodec:
    name = OPTIC_PATCH

    def _unavailable(self):
        raise FormatUnavailable(
            "the optic-patch format is not implemented yet: it needs one real Optic model file "
            "and an answer to whether the current merge averages parameters or sums "
            "counts. See docs/coordinator/planet9/README.md, decision gate."
        )

    def decode(self, data: bytes) -> dict[str, torch.Tensor]:
        self._unavailable()

    def encode(self, state, metadata=None) -> bytes:
        self._unavailable()


_CODECS: dict[str, ModelCodec] = {SAFETENSORS: SafetensorsCodec(), OPTIC_PATCH: OpticPatchCodec()}


def get_codec(name: str) -> ModelCodec:
    try:
        return _CODECS[name]
    except KeyError:
        raise FormatUnavailable(
            f"unknown model format {name!r}; known formats: {', '.join(sorted(_CODECS))}"
        ) from None


def encode_safetensors(
    state: Mapping[str, torch.Tensor], metadata: Mapping[str, str] | None = None
) -> bytes:
    """Write tensors in the order given, so equal states give equal bytes."""
    header: dict[str, object] = {}
    chunks = []
    offset = 0
    for name, tensor in state.items():
        if not isinstance(name, str) or not name or name == "__metadata__":
            raise FormatError(f"invalid tensor name {name!r}")
        if not isinstance(tensor, torch.Tensor):
            raise FormatError(f"{name} is not a tensor")
        if tensor.dtype == torch.bfloat16:
            raise FormatError(f"{name}: bfloat16 is not supported; convert it to float32")
        # torch's contiguous() keeps 0-d tensors 0-d; np.ascontiguousarray would not.
        array = tensor.detach().cpu().contiguous().numpy()
        code = _CODES.get((array.dtype.kind, array.dtype.itemsize))
        if code is None:
            raise FormatError(f"{name}: dtype {array.dtype} is not supported")
        raw = array.astype(_DTYPES[code], copy=False).tobytes()
        header[name] = {
            "dtype": code,
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    if metadata:
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
            raise FormatError("metadata must map strings to strings")
        header["__metadata__"] = dict(metadata)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded)) + encoded + b"".join(chunks)


def decode_safetensors(data: bytes) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Read and fully validate a safetensors file before allocating any tensor."""
    view = memoryview(data)
    if len(view) < 8:
        raise FormatError("file is shorter than a safetensors header")
    (header_length,) = struct.unpack("<Q", view[:8])
    if header_length > MAX_HEADER_BYTES or header_length > len(view) - 8:
        raise FormatError("safetensors header length is out of range")
    try:
        header = json.loads(bytes(view[8 : 8 + header_length]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FormatError(f"safetensors header is not JSON: {error}") from None
    if not isinstance(header, dict):
        raise FormatError("safetensors header must be a JSON object")
    metadata = header.pop("__metadata__", {}) or {}
    if not isinstance(metadata, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()
    ):
        raise FormatError("safetensors metadata must map strings to strings")
    if len(header) > MAX_TENSORS:
        raise FormatError("too many tensors")
    body = view[8 + header_length :]
    spans = []
    entries = []
    for name, entry in header.items():
        if (
            not name
            or not isinstance(entry, dict)
            or set(entry)
            != {
                "dtype",
                "shape",
                "data_offsets",
            }
        ):
            raise FormatError(f"tensor {name!r} has a malformed header entry")
        dtype = _DTYPES.get(entry["dtype"])
        if dtype is None:
            raise FormatError(f"tensor {name!r} has unsupported dtype {entry['dtype']!r}")
        shape, offsets = entry["shape"], entry["data_offsets"]
        if not isinstance(shape, list) or not all(_plain_int(d) and d >= 0 for d in shape):
            raise FormatError(f"tensor {name!r} has an invalid shape")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(_plain_int(o) for o in offsets)
            or not 0 <= offsets[0] <= offsets[1] <= len(body)
        ):
            raise FormatError(f"tensor {name!r} has invalid data offsets")
        if math.prod(shape) * dtype.itemsize != offsets[1] - offsets[0]:
            raise FormatError(f"tensor {name!r}: shape and byte length disagree")
        spans.append((offsets[0], offsets[1], name))
        entries.append((name, dtype, shape, offsets))
    position = 0
    for begin, end, name in sorted(spans):
        if begin != position:
            raise FormatError(f"tensor {name!r} overlaps another or leaves a gap")
        position = end
    if position != len(body):
        raise FormatError("safetensors data has unindexed trailing bytes")
    tensors = {}
    for name, dtype, shape, (begin, end) in entries:
        array = np.frombuffer(body[begin:end], dtype=dtype).reshape(shape).copy()
        tensors[name] = torch.from_numpy(array.astype(dtype.newbyteorder("="), copy=False))
    return tensors, metadata


def _plain_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
