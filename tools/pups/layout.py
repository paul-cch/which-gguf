"""Pack of Pups GGUF V3 split directory. Shard zero holds the model metadata."""

from __future__ import annotations

import math
import struct

from gguf import GGML_QUANT_SIZES
from weights import WORK, Q, require, tensor_name

MODEL = "Pack-of-Pups-IQ2_XS-Mix"
COUNT = 882
ALIGN = 32


def file(number):
    require(number in (1, 2, 3), "Expected a split number from 1 to 3")
    return WORK / f"{MODEL}-{number:05d}-of-00003.gguf"


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def string(name):
    raw = name.encode()
    return struct.pack("<Q", len(raw)) + raw


def split_fields(number):
    return (
        string("split.no")
        + struct.pack("<IH", 2, number - 1)
        + string("split.count")
        + struct.pack("<IH", 2, 3)
        + string("split.tensors.count")
        + struct.pack("<Ii", 5, COUNT)
    )


def directory(fields, nfields, tensors):
    buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), nfields))
    buf.extend(fields)
    offset = 0
    table = {}
    for name, (shape, kind) in tensors.items():
        block, size = GGML_QUANT_SIZES[kind]
        require(shape[-1] % block == 0 and 1 <= len(shape) <= 4, name)
        buf.extend(string(name))
        buf.extend(
            struct.pack(
                "<I" + "Q" * len(shape) + "IQ",
                len(shape),
                *reversed(shape),
                int(kind),
                offset,
            )
        )
        nbytes = math.prod(shape) // block * size
        table[name] = (offset, nbytes)
        offset += align(nbytes)
    buf.extend(bytes(align(len(buf)) - len(buf)))
    return (
        bytes(buf),
        {k: (v[0] + len(buf), v[1]) for k, v in table.items()},
        offset + len(buf),
    )


def experts():
    return {
        tensor_name(layer, part): ((256, 2048, 512), Q.IQ2_S)
        if part == "down"
        else ((256, 512, 2048), Q.IQ2_XS)
        for layer in range(40)
        for part in ("gate", "up", "down")
    }


def lookup():
    return {"per_layer_token_embd.weight": ((160003584, 128), Q.PTQ1_0)}
