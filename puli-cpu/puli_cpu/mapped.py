"""Read-only views of CPU-ready SafeTensors. No model code is downloaded."""

from __future__ import annotations

import json
import math
import mmap
import struct
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open

from . import MAPPED_CREDIT
from ._kernels import Linear

DTYPES = {
    "BF16": np.dtype(ml_dtypes.bfloat16),
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
    "U8": np.dtype("u1"),
    "I8": np.dtype("i1"),
}
PARTS = tuple(f"model-{i:05d}-of-00015.safetensors" for i in range(1, 16))
EMBED = "model.language_model.embed_tokens.weight"


def read_tensors(path: Path, *, source=False):
    # The SafeTensors reader validates the full layout. The NumPy backend copies
    # returned tensors, so build read-only views over the same file separately.
    with path.open("rb") as f:
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    length = struct.unpack_from("<Q", data)[0]
    if length > min(len(data) - 8, 2**20):
        raise ValueError("Invalid SafeTensors header size")
    header = json.loads(data[8 : 8 + length])
    metadata = header.pop("__metadata__", None)
    base = 8 + length
    arrays = {}
    with safe_open(path, framework="np") as file:
        if (
            metadata != (None if source else {"credit": MAPPED_CREDIT})
            or file.metadata() != metadata
            or set(header) != set(file.keys())
        ):
            raise ValueError("Unexpected checkpoint metadata")
        for key, spec in header.items():
            ref = file.get_slice(key)
            if (
                ref.get_shape() != spec["shape"]
                or ref.get_dtype() != spec["dtype"]
                or ref.get_dtype() not in DTYPES
            ):
                raise ValueError("Invalid tensor specification")
            dtype = DTYPES[ref.get_dtype()]
            start, end = spec["data_offsets"]
            if (
                not (0 <= start < end <= len(data) - base)
                or end - start != math.prod(ref.get_shape()) * dtype.itemsize
                or (base + start) % dtype.alignment
            ):
                raise ValueError("Invalid tensor range")
            arrays[key] = np.ndarray(
                tuple(ref.get_shape()), dtype=dtype, buffer=data, offset=base + start
            )
    return arrays


def restore(arrays, key):
    d, s, q = (arrays[key + "." + suffix] for suffix in ("d", "s", "q"))
    if key + ".f" in arrays:
        return Linear.mapped(q, arrays[key + ".f"], s, d)
    return Linear.quantized(q, s, d)


def load(directory):
    from .model import NORM, PROJ

    embeddings = read_tensors(directory / PARTS[0])
    head = read_tensors(directory / PARTS[1])
    layers = []
    for part in PARTS[2:]:
        arrays = read_tensors(directory / part)
        for _ in range(4):
            prefix = f"layers.{len(layers)}."
            layer = {k: restore(arrays, prefix + name) for k, name in PROJ.items()}
            layer.update({name: arrays[prefix + name] for name in NORM})
            layers.append(layer)
    return (
        layers,
        restore(head, "lm_head"),
        head["norm"],
        tuple(embeddings[EMBED + "." + suffix] for suffix in ("q", "s", "d")),
    )


class PackedFile:
    """Expose the subset of SafeTensors used by the projection loader as read-only views."""

    def __init__(self, path):
        self.items = read_tensors(path, source=True)

    def get_tensor(self, name):
        return self.items[name]

    def keys(self):
        return self.items.keys()


def load_compact(directory, progress):
    from .model import load_layer, projection

    embeddings = PackedFile(directory / "embedding.st")
    head = PackedFile(directory / "head.st")
    aux = PackedFile(directory / "scales.st")
    layers = []
    for i in range(52):
        layers.append(load_layer(directory, aux, i, compact=True))
        if progress:
            progress(i + 1)
    return (
        layers,
        projection("lm_head", head, head),
        head.get_tensor("model.language_model.norm.weight").astype("f"),
        tuple(embeddings.get_tensor(EMBED + "." + k) for k in ("q", "s", "d")),
    )
