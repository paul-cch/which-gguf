"""Reorder, fuse and quantize the shared Qwen4 projections from Loyal's source files."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import time
from contextlib import ExitStack
from pathlib import Path

import gguf
import ml_dtypes
import numpy as np
from layout import COUNT, directory, experts, file, lookup, split_fields
from metadata import fields
from safetensors import safe_open
from weights import (
    MATRICES,
    REV,
    SOURCE,
    WORK,
    Matrix,
    Q,
    config,
    digest,
    encode,
    library,
    require,
    sources,
    verify,
)


# Keep the gate router and the small recurrent parameters intact. Use more
# bits for the vocabulary output, full attention and n-gram projections.
def encoding(name, shape):
    if (
        len(shape) == 1
        or "conv1d" in name
        or "ssm_beta_alpha" in name
        or "ffn_gate_inp" in name
    ):
        return Q.F32
    if name == "output.weight" or name.endswith(
        (".ple_key.weight", ".ple_value.weight", ".attn_k.weight", ".attn_v.weight")
    ):
        return Q.Q6_K
    if name.endswith((".attn_q.weight", ".attn_output.weight")):
        return Q.Q5_K
    if ".indexer." in name:
        return Q.Q8_0
    return Q.Q4_K


def projection_map(spec):
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN4EXP, 40)
    todo = {}

    def add(name, key, dims, cut=None):
        require(name and name not in todo, "Unexpected or duplicate projection")
        todo[name] = (tuple(dim for dim in dims if dim != 1), [(key, cut)])

    for key, shape in spec["shapes"].items():
        if ".ple_embedding." in key:
            continue
        token = key.replace("model.language_model.", "model.").replace(
            ".dt_bias", ".dt_proj.bias"
        )
        if token.endswith(".indexer.index_qk_proj.weight"):
            layer = int(token.split(".")[2])
            require(shape == [640, 2048], "Unexpected indexer shape")
            add(
                f"blk.{layer}.indexer.q_proj.weight", key, [512, 2048], slice(None, 512)
            )
            add(
                f"blk.{layer}.indexer.k_proj.weight", key, [128, 2048], slice(512, None)
            )
        else:
            name = names.get_name(token, try_suffixes=(".weight", ".bias"))
            require(name is not None, token)
            add(name, key, shape)
    for layer in range(40):
        for dest, a, b in (
            ("hc_attn_down_inject", "hc_attn_down", "hc_attn_inject"),
            ("hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject"),
            ("attn_qkv_gate", "attn_qkv", "attn_gate"),
            ("ssm_beta_alpha", "ssm_beta", "ssm_alpha"),
        ):
            if dest in ("attn_qkv_gate", "ssm_beta_alpha") and layer % 4 == 3:
                continue
            dst, left, right = [f"blk.{layer}.{n}.weight" for n in (dest, a, b)]
            x, k = todo.pop(left)
            y, v = todo.pop(right)
            require(
                len(x) == len(y) == 2 and x[1] == y[1] and dst not in todo,
                "Cannot fuse tensors",
            )
            todo[dst] = ((x[0] + y[0], x[1]), k + v)
    require(
        len(todo) + len(experts()) + len(lookup()) == COUNT, "Unexpected tensor count"
    )
    return dict(sorted(todo.items()))


def header(todo):
    description = {
        name: (shape, encoding(name, shape)) for name, (shape, _) in todo.items()
    }
    f, n = fields()
    prefix, offsets, end = directory(f, n, description)
    total = end + sum(
        directory(split_fields(number), 3, t)[2]
        for number, t in ((2, experts()), (3, lookup()))
    )
    require(
        total <= 16_000_000_000,
        f"Over the 16 GB budget by {total - 16_000_000_000} bytes",
    )
    return description, prefix, offsets, end, total


def tiled(v):
    # HF groups two value heads under each of 16 keys. ggml tiles the keys.
    shape = v.shape
    return v.reshape(16, 2, -1, *shape[1:]).swapaxes(0, 1).reshape(shape)


def remap(key, x):
    if ".linear_attn." in key:
        if key.endswith(("in_proj_qkv.weight", "conv1d.weight")):
            x = np.concatenate((x[:4096], tiled(x[4096:])))
        elif key.endswith(
            (
                "in_proj_z.weight",
                "in_proj_a.weight",
                "in_proj_b.weight",
                "dt_bias",
                "A_log",
            )
        ):
            x = tiled(x)
        elif key.endswith("out_proj.weight"):
            x = tiled(x.T).T
        if key.endswith("A_log"):
            x = -np.exp(x)
    elif key.endswith(
        (
            "norm.weight",
            ".ple.norm_key.weight",
            ".ple.norm_query.weight",
            ".ple.norm_conv.weight",
        )
    ):
        x = x + 1
    return x


def decode(f, key, begin, end, shape):
    # The source tensors store unsigned codes with zero point 127 and one
    # FP16 step for every 128 consecutive values. Both arrays are flat.
    width = shape[1]
    require(width % 128 == 0 and 0 <= begin < end <= shape[0], "Bad projection range")
    a, b = begin * width, end * width
    codes = f.get_slice(key + ".q")[a:b]
    scales = f.get_slice(key + ".s")[a // 128 : b // 128]
    require(
        codes.dtype == np.uint8
        and scales.dtype == np.float16
        and codes.size == b - a
        and scales.size == (b - a) // 128,
        "Bad projection",
    )
    values = codes.astype(np.float32).reshape(-1, 128)
    values -= 127
    values *= np.maximum(scales.astype(np.float32), 1e-8)[:, None]
    return values.reshape(end - begin, width)


def blocks(spec, handles, keys):
    small, shared, emb = handles
    for key, cut in keys:
        dims = spec["shapes"][key]
        if key in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
            for i in range(0, dims[0], 4096):
                yield decode(emb, key, i, min(i + 4096, dims[0]), dims)
        else:
            if key in small.keys():
                x = small.get_tensor(key)
                require(x.dtype == ml_dtypes.bfloat16 and list(x.shape) == dims, key)
                x = x.astype(np.float32)
            else:
                x = decode(shared, key, 0, dims[0], dims)
            if cut is not None:
                x = x[cut]
            yield remap(key, x.squeeze())


def produce(stream, desc, pos, name, lib, fit, parts):
    shape, kind = desc
    offset, size = pos
    matrix = None
    if kind != Q.F32 and name + ".in_sum2" in fit.data:
        matrix = fit.get(name, 1, shape[-1])[0]
    sha = hashlib.sha256()
    stream.seek(offset)
    err = energy = 0.0
    rows = 0
    for data in parts:
        require(
            data.dtype == np.float32
            and data.shape[1:] == shape[1:]
            and np.isfinite(data).all(),
            name,
        )
        if kind == Q.F32:
            code = np.ascontiguousarray(data)
        else:
            code, restored = encode(lib, data, kind, matrix)
            err += float(np.sum((data - restored) ** 2, dtype=np.float64))
        energy += float(np.sum(data**2, dtype=np.float64))
        sha.update(code)
        rows += data.shape[0]
        require(stream.write(code) == code.nbytes, "Short write")
    require(
        rows == shape[0] and stream.tell() == offset + size, "Tensor length mismatch"
    )
    return dict(
        sha256=sha.hexdigest(),
        bytes=size,
        kind=kind.name,
        shape=list(shape),
        squared_error=err,
        energy=energy,
        imatrix=matrix is not None,
    )


def generate(plan_only=False):
    spec = config()
    todo = projection_map(spec)
    desc, prefix, offsets, end, total = header(todo)
    print("Shared shard", end, "bytes including", len(prefix), "header bytes")
    print("Total", total, "bytes across", COUNT, "tensors", flush=True)
    if plan_only:
        return
    target = file(1)
    path = target.with_suffix(".part")
    proof = WORK / "trunk.json"
    require(
        not any(p.exists() or p.is_symlink() for p in (target, path, proof)),
        "Use a clean output directory",
    )
    require(shutil.disk_usage(WORK).free > end + 6 * 2**30, "Low free disk space")
    lib = library()
    fit = Matrix("unsloth")
    pins = sources()
    received = {}
    first = time.monotonic()
    with ExitStack() as stack:
        handles = []
        for n in ("small.safetensors", "shared.safetensors", "embeddings.safetensors"):
            p = verify(SOURCE / n, pins[n])
            handles.append(stack.enter_context(safe_open(p, framework="np")))
        with path.open("xb") as stream:
            stream.write(prefix)
            for i, (name, (_, keys)) in enumerate(todo.items(), 1):
                received[name] = produce(
                    stream,
                    desc[name],
                    offsets[name],
                    name,
                    lib,
                    fit,
                    blocks(spec, handles, keys),
                )
                if i % 50 == 0:
                    print(
                        i,
                        "of",
                        len(todo),
                        "written",
                        round(time.monotonic() - first, 1),
                        "seconds",
                        flush=True,
                    )
            stream.truncate(end)
            stream.flush()
            os.fsync(stream.fileno())
    require(path.stat().st_size == end, "Incorrect GGUF length")
    with path.open("rb") as f:
        require(f.read(len(prefix)) == prefix, "Changed header")
        for name, (offset, nbytes) in offsets.items():
            f.seek(offset)
            h = hashlib.sha256()
            while nbytes:
                buf = f.read(min(nbytes, 2**20))
                require(buf, "Truncated GGUF")
                nbytes -= len(buf)
                h.update(buf)
            require(h.hexdigest() == received[name]["sha256"], name)
    data = dict(
        revision=REV,
        imatrix=MATRICES["unsloth"],
        bytes=end,
        sha256=digest(path),
        shared=received,
        total_bytes=total,
        header=hashlib.sha256(prefix).hexdigest(),
        source={
            name: digest(Path(__file__).with_name(name))
            for name in ("trunk.py", "metadata.py", "weights.py", "layout.py")
        },
    )
    with proof.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
    path.replace(target)
    print("Final", target.name, end, data["sha256"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--plan-only",
        action="store_true",
        help="Report exact sizes without writing any weights",
    )
    args = cli.parse_args()
    os.umask(0o077)
    if args.plan_only:
        generate(True)
        return
    with (WORK / "trunk.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate()


if __name__ == "__main__":
    main()
