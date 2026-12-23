"""Fixed inputs, tensor geometry and numeric checks for the Dory last-loop download."""

from __future__ import annotations

import ctypes as ct
import gc
import hashlib
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import gguf
import numpy as np
from gguf import GGMLQuantizationType as Q

HERE = Path(__file__).resolve().parent
MATRICES = "5465c0a69fd8af8a53b6a12ebc5054767a3ff7b53e019a715aa1b2b80bd2e261"
SOURCE = "9cbc59e3100d768affe4372fb0cc5cbc2ed28c3e19529171aadd254f344ccd17"
BASE_HEADER = "4db375e5bc9530aef7f6ec15f0942bbbf4a27b62abad8d0a141c9bbaf33f8f05"
OUT_HEADER = "2ef598ce6d2a234a86b012a5979ae8551c6bf11d92d362a4aa78110a1fb2a740"
FILE = "Nemotron-Dory2.0-4B-LastLoop-Q4_K_M.gguf"
BYTES = 2_493_305_952
HEAD = 7_917_408
BASE_HEAD = 7_917_024
BASE_BYTES = 8_243_634_912
TOTAL = 4_116_202_816
ROWS = 256


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source():
    inputs = json.loads((HERE.parent / "manifest.json").read_bytes())["files"]
    (entry,) = [
        e for e in inputs if e["repo"].startswith("nvidia/") and e["sha256"] == SOURCE
    ]
    require(
        entry["bytes"] == BASE_BYTES
        and entry["header_bytes"] == BASE_HEAD
        and entry["header_sha256"] == BASE_HEADER,
        "Check BF16 manifest",
    )
    return entry


def matrix_list():
    raw = (HERE / "imatrices.json").read_bytes()
    require(sha(raw) == MATRICES, "Check importance matrix pins")
    return json.loads(raw)


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    kind: Q
    size: int
    offset: int


def layout(path, expected):
    require(sys.byteorder == "little", "Run on a little-endian host")
    reader = gguf.GGUFReader(path)
    require(
        path.stat().st_size == expected and len(reader.tensors) == 774,
        "Unexpected source shape",
    )
    tensors = []
    offset = int(reader.data_offset)
    for t in reader.tensors:
        require(
            t.data_offset == offset and not t.n_bytes % 32,
            "Unexpected tensor alignment",
        )
        tensors.append(
            Tensor(
                t.name, tuple(map(int, t.shape)), t.tensor_type, int(t.n_bytes), offset
            )
        )
        offset += int(t.n_bytes)
    require(
        offset == expected and len({t.name for t in tensors}) == 774, "Incomplete model"
    )
    return tensors


def prepare(raw, tool, directory):
    require(len(raw) == BASE_HEAD and sha(raw) == BASE_HEADER, "Wrong BF16 header")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        base = Path(tmp) / "input.gguf"
        new = Path(tmp) / "output.gguf"
        with base.open("xb") as f:
            f.write(raw)
            f.truncate(BASE_BYTES)
        subprocess.run([tool.resolve(), base, new], check=True, timeout=150)
        target = new.read_bytes()
        require(len(target) == HEAD and sha(target) == OUT_HEADER, "Wrong new header")
        with new.open("ab") as f:
            f.truncate(BYTES)
        before = layout(base, BASE_BYTES)
        gc.collect()
        after = layout(new, BYTES)
        gc.collect()
        for a, b in zip(before, after, strict=True):
            require(a.name == b.name and a.shape == b.shape, "Changed tensor or shape")
            if a.kind == Q.F32:
                require(b.kind == Q.F32 and a.size == b.size, "Changed F32 layout")
            else:
                require(
                    a.kind == Q.BF16
                    and b.kind in (Q.Q4_K, Q.Q5_K, Q.Q8_0)
                    and len(a.shape) == 2
                    and a.shape[0] % 256 == 0,
                    "Unexpected matrix",
                )
        require(
            sum(t.size // (4 if t.kind == Q.F32 else 2) for t in before) == TOTAL,
            "Unexpected parameter count",
        )
    return target, before, after


def moments(path, shapes):
    # Only use squared activation sums and counts. Other statistics are unnecessary.
    r = gguf.GGUFReader(path)
    raw = {t.name: t.data.ravel() for t in r.tensors}
    result = {}
    for k, data in raw.items():
        if not k.endswith(".in_sum2"):
            continue
        name = k.removesuffix(".in_sum2")
        cnt = raw[name + ".counts"]
        require(
            name in shapes
            and len(data) == shapes[name][0]
            and data.dtype == np.float32
            and len(cnt) == 1,
            "Wrong matrix width or count",
        )
        require(
            np.isfinite(cnt[0])
            and cnt[0] > 0
            and np.isfinite(data).all()
            and (data >= 0).all()
            and data.max() > 0,
            "Invalid second moment",
        )
        result[name] = np.asarray(data, dtype=np.float64) / float(cnt[0])
    return result


def importance(directory, before):
    vectors = []
    for f in matrix_list():
        p = directory / f["path"]
        require(
            not p.is_symlink()
            and p.stat().st_size == f["bytes"]
            and digest(p) == f["sha256"],
            "Check " + p.name,
        )
        vectors.append(moments(p, {t.name: t.shape for t in before}))
    four, three, two = vectors
    require(
        len(four) == 307
        and four.keys() == two.keys()
        and set(three) == set(four) | {"output.weight"},
        "Different coverage",
    )
    # Give both loop counts equal weight per matrix. The floor only affects near-silent channels.
    blended = {}
    for name in sorted(four):
        a, b = four[name], two[name]
        combined = (a / a.mean() + b / b.mean()) * 0.5
        blended[name] = np.maximum(combined, 1.0e-6).astype(np.float32)
    return blended, {n: v.astype(np.float32) for n, v in three.items()}


def library(path):
    lib = ct.CDLL(str(path.resolve()))
    ptr = ct.c_void_p
    lib.convert_rows.argtypes = [
        ptr,
        ptr,
        ct.c_size_t,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ptr,
        ptr,
        ptr,
        ptr,
    ]
    lib.convert_rows.restype = ct.c_int
    return lib


def matrix_pointer(values, width):
    if values is None:
        return None
    require(
        values.flags.c_contiguous
        and values.shape == (width,)
        and values.dtype == np.float32,
        "Wrong vector",
    )
    return values.ctypes.data


def encode(lib, raw, kind, rows, width, train, audit):
    require(
        kind in (Q.Q4_K, Q.Q5_K, Q.Q8_0)
        and 0 < rows <= ROWS
        and width in (256, 512, 3072, 12288)
        and len(raw) == rows * width * 2,
        "Invalid rows",
    )
    block, space = gguf.GGML_QUANT_SIZES[kind]
    src = np.frombuffer(raw, dtype="<u2")
    buf = np.empty((rows, width // block * space), dtype=np.uint8)
    decoded = np.empty(width, dtype=np.float32)
    stats = np.empty(5, dtype=np.float64)
    used = train if kind != Q.Q8_0 else None
    code = lib.convert_rows(
        src.ctypes.data,
        buf.ctypes.data,
        buf.nbytes,
        int(kind),
        rows,
        width,
        matrix_pointer(used, width),
        matrix_pointer(audit, width),
        stats.ctypes.data,
        decoded.ctypes.data,
    )
    require(
        code == 0 and np.isfinite(stats).all() and (stats >= 0).all(),
        f"GGML returned {code} or invalid errors",
    )
    # An independent NumPy decoder checks the first row in each block of at most 256 rows.
    reference = gguf.quants.dequantize(buf[:1], kind)[0]
    require(np.max(np.abs(decoded - reference)) < 1e-5, "GGML and NumPy disagree")
    return buf.tobytes(), stats, float(np.max(np.abs(decoded - reference)))
