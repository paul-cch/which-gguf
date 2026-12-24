"""Convert the 32.2B routed weights in four passes and checkpoint every tensor slice."""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from layout import directory, experts, file, split_fields
from weights import (
    MANIFEST,
    MATRICES,
    REV,
    WORK,
    Matrix,
    config,
    digest,
    encode,
    expert_sources,
    library,
    require,
    restore,
    role,
    tensor_name,
    tensors,
)


def signature():
    return dict(
        revision=REV,
        manifest=MANIFEST,
        matrices=MATRICES,
        kernel=digest(WORK / "expert.so"),
        library=digest(Path(os.environ["LLAMA_LIB_DIR"]) / "libggml-base.so"),
        source={
            n: digest(Path(__file__).with_name(n))
            for n in ("weights.py", "layout.py", "expert.cpp", "experts.py")
        },
    )


def save(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def section(stream, pos, size):
    data = os.pread(stream.fileno(), size, pos)
    require(len(data) == size, "Truncated output")
    return hashlib.sha256(data).hexdigest()


def write_one(pool, lib, source, name, part, shard, kind, matrices, stream, pos, size):
    width = source[-2].size
    fit, test = [s.get(name, 256, width) for s in matrices]

    def quant(i):
        _, row, rows = role(part, i)
        x = restore(lib, source, row, rows)
        code, back = encode(lib, x, kind, fit[shard * 64 + i])
        diff = np.square(x - back)
        ref = np.square(x)
        importance = test[shard * 64 + i]
        totals = [
            float(v.sum(dtype=np.float64))
            for v in (diff, ref, diff * importance, ref * importance)
        ]
        return code, totals

    total = np.zeros(4, np.float64)
    h = hashlib.sha256()
    stream.seek(pos)
    for code, stats in pool.map(quant, range(64)):
        total += stats
        h.update(code)
        require(stream.write(code) == code.nbytes, "Short write")
    stream.flush()
    os.fsync(stream.fileno())
    require(
        stream.tell() == pos + size and h.hexdigest() == section(stream, pos, size),
        "Write verification failed",
    )
    return dict(sha256=h.hexdigest(), bytes=size, sums=total.tolist())


def run(threads, resume):
    dest = file(2)
    raw = dest.with_suffix(".part")
    journal = WORK / "experts.json"
    require(not dest.exists() and not dest.is_symlink(), "Output already exists")
    model = experts()
    prefix, offsets, end = directory(split_fields(2), 3, model)
    proof = signature()
    if resume:
        state = json.loads(journal.read_bytes())
        require(
            state["inputs"] == proof
            and raw.stat().st_size == end
            and not raw.is_symlink(),
            "Changed inputs",
        )
    else:
        require(
            not journal.exists()
            and not raw.exists()
            and shutil.disk_usage(WORK).free > end + 6 * 2**30,
            "Use a clean work directory with at least 16 GiB free",
        )
        state = {"inputs": proof, "finished": {}}
        with raw.open("xb") as f:
            f.write(prefix)
            f.truncate(end)
        save(journal, state)
    completed = state["finished"]
    lib, spec = library(), config()
    matrices = Matrix("unsloth"), Matrix("bartowski")
    start = time.monotonic()
    keys = set()
    with (
        raw.open("r+b", buffering=0) as stream,
        concurrent.futures.ThreadPoolExecutor(threads) as pool,
    ):
        require(stream.read(len(prefix)) == prefix, "Changed GGUF directory")
        for shard in range(4):
            files = expert_sources(shard)
            for layer in range(40):
                for group in ("gate_up", "down"):
                    source = None
                    for part in group.split("_"):
                        name = tensor_name(layer, part)
                        key = f"{shard}/{name}"
                        keys.add(key)
                        pos, size = offsets[name]
                        size //= 4
                        pos += shard * size
                        if key in completed:
                            record = completed[key]
                            require(
                                record["bytes"] == size
                                and record["sha256"] == section(stream, pos, size),
                                "Changed checkpoint",
                            )
                            continue
                        require(
                            shutil.disk_usage(WORK).free > 4 * 2**30, "Low disk space"
                        )
                        if source is None:
                            source = tensors(files, layer, group, spec)
                        completed[key] = write_one(
                            pool,
                            lib,
                            source,
                            name,
                            part,
                            shard,
                            model[name][1],
                            matrices,
                            stream,
                            pos,
                            size,
                        )
                        save(journal, state)
                    del source
                print(
                    "Verified",
                    len(completed),
                    "of 480 slices",
                    round(time.monotonic() - start, 1),
                    "seconds",
                    flush=True,
                )
    require(
        len(keys) == 480 and keys == set(completed), "Missing or extra tensor slices"
    )
    reader = GGUFReader(str(raw))
    require(len(reader.tensors) == len(model) == 120, "Wrong number of expert tensors")
    for t in reader.tensors:
        shape, kind = model[t.name]
        require(
            t.tensor_type == kind
            and list(t.shape) == list(reversed(shape))
            and (t.data_offset, t.n_bytes) == offsets[t.name],
            t.name,
        )
    state["sha256"] = digest(raw)
    state["bytes"] = end
    save(journal, state)
    raw.replace(dest)
    print("Final", dest.name, end, state["sha256"], flush=True)


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--threads", type=int, choices=range(1, 17), default=2)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    with (WORK / "experts.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.threads, args.resume)


if __name__ == "__main__":
    main()
