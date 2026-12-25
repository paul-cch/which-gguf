"""Record CPU timings and logit hashes for Neutrino-2's packed GGUF.

Use a trusted local profile binary. All controls in the example are synthetic.
Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import resource
import struct
import subprocess
import sys
import time
from pathlib import Path

MODEL = "5fcc2171c2c6ac803b92b3c230434cf41f069fe214894e3435fcc9ada38f795f"
SAMPLES = {
    "short": "e862fbbc4d9d9d122085a94b87a550156b274d5ae5643dc2ba42ac379852b1b8",
    "time": "bdb1da0cb30ad9aa617af5d08568aa8e8cc1a90f9edb17d7c03bbf868505b55f",
    "full": "9ac997a508b5d4adf38bcf5626bae28650ad052369dba467c2c1ba2efe3d7093",
}
NAMES = ["add", "city", "copy", "field", "history", "spanish", "order", "moon"]
CASES = {"short": NAMES[:1], "time": ["add", "moon"], "full": NAMES}
CREDIT = "Powered by Neutrino, Fermion Research"
INFO = struct.Struct("<6i2d")
N = 200058


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(pipe, lines, mode):
    rows = []
    for case, (key, line) in enumerate(zip(CASES[mode], lines, strict=True)):
        n, cap, *ids = map(int, line.split())
        check(len(ids) == n and 0 < n <= 512 and 0 < cap <= 128, "input bounds")
        outputs = []
        for i in range(cap):
            header = pipe.read(INFO.size)
            check(len(header) == INFO.size, "short frame header")
            idx, step, used, size, token, eog, wall, cpu = INFO.unpack(header)
            check(
                [idx, step, used, size] == [case, i, n if i == 0 else 1, N],
                "frame order",
            )
            check(eog in (0, 1) and 0 <= token < N, "token")
            check(0 < wall < 7200 and 0 < cpu < 7200, "timing")
            b = pipe.read(size * 4)
            check(len(b) == size * 4, "short logits")
            values = array.array("f", b)
            check(
                all(map(math.isfinite, values)) and values.index(max(values)) == token,
                "greedy token",
            )
            outputs.append(
                {
                    "index": i,
                    "greedy": token,
                    "logits_sha256": hashlib.sha256(b).hexdigest(),
                    "elapsed": wall,
                    "cpu": cpu,
                    "stop": bool(eog),
                }
            )
            if eog:
                break
        rows.append({"case": key, "prompt_tokens": n, "predictions": outputs})
        print(
            key,
            "prompt",
            n,
            "steps",
            len(outputs),
            "stop",
            bool(eog),
            flush=True,
            file=sys.stderr,
        )
    check(not pipe.read(1), "unexpected data")
    return rows


def run(binary, model, prompts, threads, mode):
    check(
        sys.byteorder == "little" and array.array("f").itemsize == 4,
        "requires little-endian float32",
    )
    check(model.stat().st_size == 5_230_688_960, "check GGUF size")
    check(1 <= threads <= 128, "threads")
    raw = prompts.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == SAMPLES[mode], "input digest")
    count, *lines = raw.splitlines()
    check(int(count) == len(CASES[mode]), "case count")
    engine = binary.parent / "libggml-cpu.so.1"
    result = {
        "credit": CREDIT,
        "model": "Neutrino-2 by Fermion Research",
        "format": "Trellis",
        "threads": threads,
        "mode": mode,
        "input_sha256": SAMPLES[mode],
        "binary_sha256": digest(binary),
        "engine_sha256": digest(engine),
    }
    env = {
        "PATH": "/usr/bin:/bin",
        "LC_ALL": "C",
        "LD_LIBRARY_PATH": str(binary.parent),
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": str(threads),
        "OMP_WAIT_POLICY": "PASSIVE",
    }
    print(CREDIT, flush=True, file=sys.stderr)
    start = time.monotonic()
    with subprocess.Popen(
        [binary, model, str(threads), prompts],
        env=env,
        cwd=binary.parent,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
    ) as proc:
        try:
            result["cases"] = collect(proc.stdout, lines, mode)
            check(proc.wait(timeout=45) == 0, "profile failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
    result["seconds"] = time.monotonic() - start
    result["peak_linux_child_rss_kib"] = resource.getrusage(
        resource.RUSAGE_CHILDREN
    ).ru_maxrss
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("prompts", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--mode", choices=list(SAMPLES), default="full")
    a = cli.parse_args()
    check(not a.output.exists(), "choose a new output file")
    check(digest(a.model) == MODEL, "different model")
    report = run(
        a.binary.resolve(), a.model.resolve(), a.prompts.resolve(), a.threads, a.mode
    )
    report["model_sha256"] = MODEL
    with a.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
