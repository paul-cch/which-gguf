"""Repack the 128 ternary n-gram shards in order and compare every decoded value."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import requests
from gguf import GGUFReader
from layout import directory, file, lookup, split_fields
from weights import (
    REPO,
    REV,
    SOURCE,
    WORK,
    Q,
    config,
    digest,
    encode,
    library,
    require,
    sources,
)

NROWS, WIDTH = 1_250_028, 128
NBYTES = (NROWS * WIDTH + 4) // 5
# Each byte holds five little-endian base-three digits. Map 0,1,2 to -1,0,1.
UNPACK = (
    (np.arange(243, dtype=np.int16)[:, None] // np.array([1, 3, 9, 27, 81])) % 3 - 1
).astype(np.int8)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(index, spec, pins, download):
    name = f"lookup/{index:03d}.tern"
    key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{index}.weight"
    require(
        spec["lookup"][key] == name and spec["lookup_shape"] == [NROWS, WIDTH],
        "Unexpected table shape or order",
    )
    path = SOURCE / name
    size = NBYTES + NROWS * 2
    if path.exists():
        require(
            path.is_file() and not path.is_symlink() and path.stat().st_size == size,
            "Invalid file",
        )
        data = path.read_bytes()
    else:
        require(
            download, f"Missing {name}. Supply the original files or use --download."
        )
        url = f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"
        with requests.get(url, stream=True, timeout=(15, 100)) as response:
            require(
                response.status_code == 200, f"HTTP {response.status_code} for {name}"
            )
            data = bytearray()
            for chunk in response.iter_content(2**20):
                require(
                    len(data) + len(chunk) <= size,
                    "Download exceeds the pinned file size",
                )
                data.extend(chunk)
    require(len(data) == size and sha(data) == pins[name], f"Bad checksum for {name}")
    return data


def convert(lib, data):
    digits = np.frombuffer(data, dtype=np.uint8, count=NBYTES)
    scales = np.frombuffer(data, dtype="<f2", offset=NBYTES).astype(np.float32)
    require(
        digits.max() < 243 and np.isfinite(scales).all() and (scales >= 0).all(),
        "Bad lookup code or scale",
    )
    block = 16384
    dst = bytearray()
    for i in range(0, NROWS, block):
        j = min(NROWS, i + block)
        start = i * WIDTH
        digits5 = UNPACK[digits[start // 5 : (j * WIDTH + 4) // 5]]
        trits = digits5.reshape(-1)[start % 5 : start % 5 + (j - i) * WIDTH].reshape(
            -1, WIDTH
        )
        src = trits * scales[i:j, None]
        code, back = encode(lib, src, Q.PTQ1_0)
        require(
            code.shape == (j - i, 28) and np.array_equal(back, src),
            "Lookup values changed",
        )
        dst.extend(code.tobytes())
    require(len(dst) == NROWS * 28, "Incomplete shard")
    return dst


def run(download, resume):
    dest = file(3)
    path = dest.with_suffix(".part")
    proof = WORK / "table.json"
    prefix, offsets, end = directory(split_fields(3), 3, lookup())
    spec, pins, lib = config(), sources(), library()
    info = dict(
        revision=REV,
        header=sha(prefix),
        kernel=digest(WORK / "expert.so"),
        script=digest(Path(__file__)),
        ggml=digest(Path(os.environ["LLAMA_LIB_DIR"]) / "libggml-base.so"),
    )
    require(not dest.exists() and not dest.is_symlink(), "Final shard already exists")
    if resume:
        state = json.loads(proof.read_bytes())
        require(
            state["inputs"] == info and path.is_file() and not path.is_symlink(),
            "Input changed",
        )
    else:
        require(
            not path.exists()
            and not proof.exists()
            and shutil.disk_usage(WORK).free > end + 6 * 2**30,
            "Use a clean work directory with 11 GiB free",
        )
        state = {"inputs": info, "shards": []}
        with path.open("xb") as f:
            f.write(prefix)
        with proof.open("x") as f:
            json.dump(state, f)

    def save():
        temp = proof.with_suffix(".tmp")
        with temp.open("w") as f:
            json.dump(state, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        temp.replace(proof)

    rows = state["shards"]
    first = time.monotonic()
    size = NROWS * 28
    with path.open("r+b") as output:
        require(
            output.read(len(prefix)) == prefix and len(rows) <= 128, "Changed header"
        )
        for i, row in enumerate(rows):
            require(
                row["input"] == pins[f"lookup/{i:03d}.tern"]
                and sha(output.read(size)) == row["output"],
                "Changed shard",
            )
        # A partial, uncommitted write can only follow the verified prefix.
        output.truncate()
        for i in range(len(rows), 128):
            require(shutil.disk_usage(WORK).free > 4 * 2**30, "Low disk space")
            data = read(i, spec, pins, download)
            code = convert(lib, data)
            start = output.tell()
            require(start == len(prefix) + i * size, "Unexpected offset")
            output.write(code)
            output.flush()
            os.fsync(output.fileno())
            output.seek(start)
            require(output.read(size) == code, "Write verification failed")
            rows.append(dict(input=sha(data), output=sha(code)))
            save()
            print(
                i + 1,
                "of 128 checked",
                round(time.monotonic() - first, 1),
                "seconds",
                flush=True,
            )
            del data, code
    require(len(rows) == 128 and path.stat().st_size == end, "Incorrect GGUF size")
    (record,) = GGUFReader(str(path)).tensors
    require(
        record.tensor_type == Q.PTQ1_0
        and list(record.shape) == [WIDTH, NROWS * 128]
        and offsets[record.name] == (record.data_offset, record.n_bytes),
        "Incorrect GGUF layout",
    )
    state.update(sha256=digest(path), bytes=end, verified_values=WIDTH * NROWS * 128)
    save()
    path.replace(dest)
    print("Final", dest.name, end, state["sha256"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing original lookup shards into memory, one at a time",
    )
    args = cli.parse_args()
    os.umask(0o077)
    with (WORK / "table.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.download, args.resume)


if __name__ == "__main__":
    main()
