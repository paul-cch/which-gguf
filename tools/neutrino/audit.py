"""Check the GGUF index and sample all 6,144 expert matrices with two readers.

Use only a trusted local b13638 libggml-base and a verified conversion.
Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import gguf
import numpy as np
from weights import ATTRIBUTION, NOTICES, PINS, digest, require

HEADER = 11_999_872
SIZE = 18_648_080_320
PREFIX = "806171aabf08166a2ae5381b6682a63d1fc94da0aafdb22113eab878f8b0eec6"
I, P, S, SZ = C.c_int64, C.c_void_p, C.c_char_p, C.c_size_t


class Parameters(C.Structure):
    _fields_ = [("no_alloc", C.c_bool), ("ctx", P)]


def reader(path, model):
    lib = C.CDLL(str(path.resolve()))

    def bind(name, result, *args):
        f = getattr(lib, name)
        f.argtypes = args
        f.restype = result
        return f

    api = {
        "free": bind("gguf_free", None, P),
        "header": bind("gguf_get_data_offset", SZ, P),
        "count": bind("gguf_get_n_tensors", I, P),
        "find": bind("gguf_find_key", I, P, S),
        "text": bind("gguf_get_val_str", S, P, I),
        "name": bind("gguf_get_tensor_name", S, P, I),
        "offset": bind("gguf_get_tensor_offset", SZ, P, I),
        "size": bind("gguf_get_tensor_size", SZ, P, I),
        "type": bind("gguf_get_tensor_type", C.c_int, P, I),
        "Q5_0": bind("dequantize_row_q5_0", None, P, P, I),
        "Q8_0": bind("dequantize_row_q8_0", None, P, P, I),
    }
    open_file = bind("gguf_init_from_file", P, S, Parameters)
    ctx = open_file(os.fsencode(model), Parameters(True, None))
    require(ctx, "GGML could not read the file")
    return ctx, api


def blocks(f, note, kind):
    """First, middle and last block of each expert matrix or other quantized tensor."""
    group, width = gguf.GGML_QUANT_SIZES[kind]
    count = 128 if kind.name == "Q5_0" else 1
    n, rem = divmod(note["bytes"], width * count)
    require(group == 32 and not rem and n >= 3, "block boundaries")
    for matrix in range(count):
        for index in (0, n // 2, n - 1):
            f.seek(note["offset"] + (matrix * n + index) * width)
            b = f.read(width)
            require(len(b) == width, "short read")
            yield b


def check(f, info, ctx, api):
    def text(key):
        idx = api["find"](ctx, key.encode())
        require(idx >= 0, key)
        return api["text"](ctx, idx)

    require(api["header"](ctx) == HEADER, "data offset")
    require(api["count"](ctx) == len(info["records"]) == 704, "index length")
    require(text("general.architecture") == b"inkling2_loop", "architecture")
    require(ATTRIBUTION.encode() in text("conversion.changes"), "credit")
    require(text("conversion.sha256").decode() == PINS["weights"]["sha256"], "source")
    notices = {}
    for key in NOTICES:
        notices[key] = hashlib.sha256(text("conversion." + key)).hexdigest()
        require(notices[key] == PINS["files"][key], key)
    template = hashlib.sha256(text("tokenizer.chat_template")).hexdigest()
    require(template == PINS["files"]["chat_template.jinja"], "template")
    types, checks = Counter(), Counter()
    seen = set()
    for i, t in enumerate(info["records"]):
        name = api["name"](ctx, i).decode()
        kind = gguf.GGMLQuantizationType(api["type"](ctx, i))
        offset = HEADER + api["offset"](ctx, i)
        size = api["size"](ctx, i)
        require(name == t["name"] and name not in seen, "tensor names")
        seen.add(name)
        require(
            kind.name == t["type"] and size == t["bytes"] and offset == t["offset"],
            name,
        )
        types[kind.name] += 1
        if kind.name == "F32":
            f.seek(offset)
            data = f.read(size)
            require(hashlib.sha256(data).hexdigest() == t["sha256"], name)
            require(np.isfinite(np.frombuffer(data, dtype="<f4")).all(), name)
            continue
        data = b"".join(blocks(f, t, kind))
        width = gguf.GGML_QUANT_SIZES[kind][1]
        q = np.frombuffer(data, dtype=np.uint8).reshape(-1, width)
        expected = gguf.quants.dequantize(q, kind)
        values = np.empty((len(q), 32), dtype=np.float32)
        api[kind.name](q.ctypes.data, values.ctypes.data, values.size)
        require(np.isfinite(values).all() and np.array_equal(expected, values), name)
        checks[kind.name] += len(q)
    require(dict(types) == {"F32": 510, "Q5_0": 48, "Q8_0": 146}, "tensor types")
    require(dict(checks) == {"Q5_0": 18432, "Q8_0": 438}, "sample")
    return {
        "credit": ATTRIBUTION,
        "gguf_sha256": info["sha256"],
        "indexed_tensors": len(seen),
        "tensor_types": dict(types),
        "verified_f32": types["F32"],
        "license_digests": notices,
        "chat_template": template,
        "identical_32_value_blocks": dict(checks),
        "sampling": "First, middle and last block of each expert matrix and each Q8_0 tensor. GGML C and gguf-py.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("conversion", type=Path)
    parser.add_argument("libggml_base", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    require(not a.output.exists(), "Use a new report path")
    print(ATTRIBUTION, flush=True)
    info = json.loads(a.conversion.read_bytes())
    require(a.model.stat().st_size == info["size"] == SIZE, "GGUF size")
    with a.model.open("rb") as f:
        require(
            hashlib.sha256(f.read(HEADER)).hexdigest()
            == info["header_sha256"]
            == PREFIX,
            "header",
        )
        ctx, api = reader(a.libggml_base, a.model)
        try:
            result = check(f, info, ctx, api)
        finally:
            api["free"](ctx)
    result["libggml_base_sha256"] = digest(a.libggml_base)
    with a.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result["indexed_tensors"], result["identical_32_value_blocks"])


if __name__ == "__main__":
    main()
