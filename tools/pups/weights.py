"""Read the pinned Pack of Pups expert shards without executing any model code."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from gguf import GGML_QUANT_SIZES, GGUFReader
from gguf import GGMLQuantizationType as Q
from safetensors import safe_open

WORK = Path(os.environ["WORKDIR"]).resolve() / "pups"
SOURCE = WORK / "in"
REPO = "LoyalAI/Pack-of-Pups"
REV = "0fd0bfd5114e9bb85a1423a2908c6eac22ccdc66"
MANIFEST = "ba793eeceadd148d380ef3508f729cffa56b3bbf9aac36b3d57ad579f739123e"
MATRICES = {
    "unsloth": "47db5944ed3727c94f750061785bdb5949f34e77e8e5ecc715f313d9e5e96694",
    "bartowski": "af6d8100f32198a63bea804db12cf22634f15428d7346a8c9aaec23e2db50ad2",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, signature):
    require(
        path.is_file() and not path.is_symlink() and digest(path) == signature,
        f"Check {path.name}",
    )
    return path


def sources():
    require(sys.byteorder == "little", "Use a little-endian host")
    lines = verify(SOURCE / "SHA256SUMS", MANIFEST).read_text().splitlines()
    return {s[66:]: s[:64] for s in lines}


def config():
    pins = sources()
    spec = json.loads(verify(SOURCE / "pack.json", pins["pack.json"]).read_bytes())
    require(
        spec["format"] == "pack-of-pups" and spec["version"] == 2, "Unexpected pack"
    )
    return spec


def library():
    lib = ct.CDLL(str(WORK / "expert.so"))
    ptr = ct.c_void_p
    size = ct.c_size_t
    num = ct.c_int64
    lib.restore_rows.argtypes = [ptr, size, ptr, ptr, ptr, ptr, num, num, ct.c_int, ptr]
    lib.restore_rows.restype = ct.c_int
    lib.encode_rows.argtypes = [ct.c_int, ptr, ptr, num, num, ptr, size, ptr]
    lib.encode_rows.restype = ct.c_int
    return lib


def encode(lib, x, kind, importance=None, check=True):
    rows, width = x.shape
    x = np.ascontiguousarray(x, dtype=np.float32)
    require(np.isfinite(x).all(), "Nonfinite input")
    if importance is not None:
        importance = np.ascontiguousarray(importance, dtype=np.float32)
        require(
            importance.shape == (width,)
            and np.isfinite(importance).all()
            and np.all(importance >= 0)
            and np.any(importance),
            "Bad importance weights",
        )
    block, size = GGML_QUANT_SIZES[kind]
    require(width % block == 0, "Invalid block size")
    result = np.empty((rows, width // block * size), dtype=np.uint8)
    back = np.empty_like(x) if check else None
    status = lib.encode_rows(
        int(kind),
        x.ctypes.data,
        None if importance is None else importance.ctypes.data,
        rows,
        width,
        result.ctypes.data,
        result.nbytes,
        None if back is None else back.ctypes.data,
    )
    require(status == 0, f"ggml quantization error {status}")
    return result, back


class Matrix:
    def __init__(self, source):
        path = verify(WORK / (source + ".gguf"), MATRICES[source])
        self.reader = GGUFReader(str(path))
        self.data = {t.name: t.data for t in self.reader.tensors}
        self.label = source

    def get(self, name, rows, width):
        # llama.cpp tools/quantize uses ones for unseen experts.
        sums = self.data[name + ".in_sum2"].reshape(rows, width)
        counts = self.data[name + ".counts"].reshape(rows, 1)
        require(
            sums.dtype == np.float32
            and np.isfinite(sums).all()
            and (sums >= 0).all()
            and np.isfinite(counts).all()
            and (counts >= 0).all(),
            f"Missing or invalid inputs for {name}",
        )
        return np.divide(sums, counts, out=np.ones_like(sums), where=counts > 0)


def names(shard):
    require(0 <= shard < 4, "Expected shard 0...3")
    return tuple(
        f"{part}-{shard + 1:05d}-of-00004.safetensors"
        for part in ("experts", "expert-steps")
    )


def expert_sources(shard):
    pins = sources()
    return tuple(verify(SOURCE / name, pins[name]) for name in names(shard))


def tensors(files, layer, operation, spec):
    require(operation in ("down", "gate_up") and 0 <= layer < 40, "Invalid tensor")
    name = f"model.language_model.layers.{layer}.mlp.experts.{operation}_proj"
    _, rows, width = spec["expert_shapes"][name]
    with (
        safe_open(files[0], framework="np") as main,
        safe_open(files[1], framework="np") as extra,
    ):
        shape = main.get_tensor(name + ".shape").tolist()
        require(shape == [64 * rows, width], "Wrong expert shape")
        trits = main.get_tensor(name + ".trits")
        ratios = extra.get_tensor(name + ".ratio")
        scales = main.get_tensor(name + ".scale").astype(np.float32)
    n = 64 * rows * width
    require(
        trits.dtype == ratios.dtype == np.uint8
        and trits.size == (n + 4) // 5
        and ratios.size == n // 16
        and scales.size == n // 256
        and np.isfinite(scales).all(),
        "Expert payload shape",
    )
    signs = np.array(spec["signs"][str(width)], dtype=np.float32)
    levels = np.array(spec["levels"], dtype=np.float32)
    require(signs.size == width and levels.size == 4, "Unknown rotation or levels")
    return tuple(
        np.ascontiguousarray(x).reshape(-1)
        for x in (trits, scales, ratios, signs, levels)
    )


def restore(lib, packed, row, count):
    trits, scales, ratios, signs, levels = packed
    width = signs.size
    require(
        row >= 0 and 1 <= count <= 2048 and (row + count) * width <= scales.size * 256,
        "Invalid row range",
    )
    out = np.empty((count, width), np.float32)
    status = lib.restore_rows(
        trits.ctypes.data,
        trits.nbytes,
        scales.ctypes.data,
        ratios.ctypes.data,
        signs.ctypes.data,
        levels.ctypes.data,
        row * width,
        count,
        width,
        out.ctypes.data,
    )
    require(status == 0, f"Expert decode error {status}")
    return out


def role(operation, index):
    if operation == "down":
        return "down", index * 2048, 2048
    require(operation in {"gate", "up"}, "Invalid projection")
    return operation, index * 1024 + (512 if operation == "up" else 0), 512


def tensor_name(layer, part):
    return f"blk.{layer}.ffn_{part}_exps.weight"
