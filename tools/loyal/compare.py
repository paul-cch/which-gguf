"""Measure the effect of folding signs separately from switching llama.cpp builds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engram"))
from quality import (
    CORPUS,
    COUNT,
    INPUTS,
    LENGTH,
    VOCAB,
    digest,
    window_scores,
    write,
)

ORIGINAL = "loyal-6gb.gguf"
FOLDED = "Loyal-6GB-TQ1_0.gguf"
DISTRIBUTION = {
    ORIGINAL: "fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079",
    FOLDED: "a1affbb388bcb199bb728271bf091f2bc1dba11fe6da183c06ccc01dcb0a3b1f",
    CORPUS: INPUTS[CORPUS],
}
WINDOWS = 8
EXPECTED = WINDOWS * (LENGTH + COUNT * VOCAB) * 4
ARMS = {
    "original": ("patched", ORIGINAL),
    "folded": ("patched", FOLDED),
    "release": ("stock", FOLDED),
}


def capture(args, name):
    build, filename = ARMS[name]
    lib = getattr(args, build)
    score = getattr(args, build + "_score")
    root = args.private
    logits = root / (name + ".bin")
    meta = root / (name + ".json")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(lib)
    env.pop("GGML_BACKEND_PATH", None)
    if build == "stock":
        env["GGML_BACKEND_PATH"] = str(args.backend)
    signature = {
        "model": DISTRIBUTION[filename],
        "corpus": DISTRIBUTION[CORPUS],
        "runner": digest(score),
        "comparison": digest(Path(__file__)),
        "library": digest(lib / "libllama.so.1"),
        "cpu": digest(args.backend if build == "stock" else lib / "libggml-cpu.so.1"),
    }
    if meta.exists():
        record = json.loads(meta.read_bytes())
        if record["signature"] != signature or record["sha256"] != digest(logits):
            raise ValueError("Existing capture does not match the requested run")
        return logits, record

    if shutil.disk_usage(root).free < EXPECTED + 2**31 or logits.exists():
        raise OSError("Need a fresh capture path and at least 4 GiB free")
    log = root / (name + ".out")
    with log.open("xb") as out, (root / (name + ".log")).open("xb") as err:
        subprocess.run(
            [score, args.files / filename, args.files / CORPUS, logits],
            stdout=out,
            stderr=err,
            env=env,
            check=True,
            timeout=18000,
        )
    lines = log.read_text().splitlines()
    vocab, tokens, bos = map(int, lines[0].split())
    if (
        len(lines) != 1 + WINDOWS
        or vocab != VOCAB
        or tokens < WINDOWS * LENGTH
        or bos not in (0, 1)
        or logits.stat().st_size != EXPECTED
    ):
        raise ValueError("Incomplete capture")
    durations = []
    for i, line in enumerate(lines[1:]):
        window, start, duration = line.split()
        if (
            int(window) != i
            or int(start) != i * tokens // WINDOWS
            or not 0 < float(duration) < 18000
        ):
            raise ValueError("Invalid prediction window")
        durations.append(float(duration))
    record = {
        "signature": signature,
        "tokens": tokens,
        "bos": bos,
        "seconds": durations,
        "sha256": digest(logits),
    }
    write(meta, record)
    return logits, record


def compare(baseline, variant, name):
    base, ref = baseline
    path, info = variant
    if (ref["tokens"], ref["bos"]) != (info["tokens"], info["bos"]):
        raise ValueError("Different tokenization")
    with base.open("rb") as x, path.open("rb") as y:
        for i in range(WINDOWS):
            ids = np.fromfile(x, "<i4", LENGTH)
            if (
                len(ids) != LENGTH
                or ids.min() < 0
                or ids.max() >= VOCAB
                or not np.array_equal(ids, np.fromfile(y, "<i4", LENGTH))
            ):
                raise ValueError("Different input tokens")
            metrics = window_scores(x, y, ids)
            yield dict(
                condition=name,
                build=ARMS[name][0],
                model_sha256=info["signature"]["model"],
                library_sha256=info["signature"]["library"],
                window=i,
                start=i * ref["tokens"] // WINDOWS,
                input_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                input_tokens=LENGTH,
                adds_bos=bool(ref["bos"]),
                process_seconds=info["seconds"][i],
                **metrics,
            )
        if x.read(1) or y.read(1):
            raise ValueError("Unexpected trailing output")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in [
        "files",
        "private",
        "stock",
        "patched",
        "stock-score",
        "patched-score",
        "backend",
    ]:
        parser.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.private.mkdir(parents=True, exist_ok=True)
    output = args.private / "comparison.csv"
    if output.exists():
        raise FileExistsError("Use a fresh private directory")
    for filename, sha in DISTRIBUTION.items():
        if digest(args.files / filename) != sha:
            raise ValueError("Input mismatch for " + filename)
    captures = {name: capture(args, name) for name in ARMS}
    rows = []
    for name, run in captures.items():
        rows.extend(compare(captures["original"], run, name))
    if len(rows) != WINDOWS * len(ARMS) or any(
        r["sum_kl_nats"] or r["top1_changes"] for r in rows[:WINDOWS]
    ):
        raise ValueError("Baseline or row count mismatch")
    tmp = output.with_suffix(".tmp")
    with tmp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=sorted(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(output)
    print("Predictions", sum(r["predictions"] for r in rows), "SHA-256", digest(output))
    for path, meta in captures.values():
        if (
            path.is_symlink()
            or path.stat().st_nlink != 1
            or digest(path) != meta["sha256"]
        ):
            raise ValueError("Private capture changed")
        path.unlink()


if __name__ == "__main__":
    main()
