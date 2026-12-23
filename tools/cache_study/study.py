"""Run a paired GGUF cache/weight study. Only aggregate measurements leave the scratch directory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from inputs import (
    BASE,
    CORPUS,
    CORPUS_SHA,
    INDEX,
    ROOT,
    SMALL,
    STUDY,
    digest,
    pairs,
    weight,
)

WINDOW = 8192
POSITIONS = np.arange(1024, WINDOW, 8)
BANDS = ((1024, 2048), (2048, 4096), (4096, WINDOW))
# Start with widely separated windows. All eight are used in a full run.
ORDER = (0, 4, 2, 6, 1, 5, 3, 7)
SETTINGS = ((BASE, "f16"), (BASE, "q8_0"), (BASE, "q4_0"), (SMALL, "f16"))
SCORE = STUDY / "score"
MIB = 2**20


def save(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(value, out, sort_keys=True, allow_nan=False)
    Path(out.name).replace(path)


def capture(path, file, build, kv, section):
    meta = path.with_suffix(".json")
    if meta.exists() and path.exists():
        info = json.loads(meta.read_text())
        if digest(path) != info["sha256"]:
            raise ValueError("Scratch file changed")
        return info
    if shutil.disk_usage(path.parent).free < 5 * 2**30:
        raise OSError("Keep at least 5 GiB free for scratch data")
    cmd = [
        "prlimit", f"--as={4096*MIB}", "--cpu=4500", "--core=0", "--",
        SCORE, file, kv, CORPUS, str(section), path,
    ]
    reply = subprocess.run(
        cmd, text=True, capture_output=True, timeout=3600,
        env={**os.environ, "OMP_NUM_THREADS": "2"},
    )
    if reply.returncode:
        path.with_suffix(".log").write_text(reply.stderr)
        raise RuntimeError(f"Local score failed with code {reply.returncode}")
    size, count, start, bos, n, *memory = map(int, reply.stdout.split())
    expected = [build["model_bytes"], *INDEX["profiles"][build["profile"]][kv][str(WINDOW)]]
    if memory != expected:
        raise ValueError(f"Loaded buffers {memory} differ from the index {expected}")
    if n != len(POSITIONS) or start != section * count // len(ORDER):
        raise ValueError("Invalid sample positions")
    if path.stat().st_size != 4 * (WINDOW + size * n):
        raise ValueError("Incomplete logit rows")
    with path.open("rb") as stream:
        tokens = stream.read(WINDOW * 4)
    info = {
        "vocab": size, "tokens": count, "start": start, "bos": bos,
        "input_sha256": hashlib.sha256(tokens).hexdigest(),
        "sha256": digest(path), "loaded_bytes": memory,
    }
    save(meta, info)
    return info


def log_softmax(values):
    shifted = values.astype("float64") - values.max(axis=1, keepdims=True).astype("float64")
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def measure(ref, trial, vocab):
    """Compare full next-token distributions in blocks. Keep no token content in the results."""
    outputs = []
    with ref.open("rb") as a, trial.open("rb") as b:
        ids = np.fromfile(a, "<i4", WINDOW)
        if not np.array_equal(ids, np.fromfile(b, "<i4", WINDOW)):
            raise ValueError("Mismatched token IDs")
        for low, high in BANDS:
            indices = POSITIONS[(POSITIONS >= low) & (POSITIONS < high)]
            hits = flips = 0
            kl = nll = 0.0
            for pos in np.array_split(indices, len(indices) // 8):
                x = np.fromfile(a, "<f4", len(pos) * vocab).reshape(len(pos), vocab)
                y = np.fromfile(b, "<f4", len(pos) * vocab).reshape(len(pos), vocab)
                left = log_softmax(x)
                right = log_softmax(y)
                per_token = (np.exp(left) * (left - right)).sum(axis=1)
                if not np.isfinite(per_token).all() or per_token.min() < -1e-10:
                    raise ValueError("Invalid divergence")
                kl += float(np.maximum(per_token, 0).sum())
                nll -= float(right[np.arange(len(pos)), ids[pos]].sum())
                top = np.argmax(y, axis=1)
                flips += int(np.count_nonzero(np.argmax(x, axis=1) != top))
                hits += int(np.count_nonzero(ids[pos] == top))
            outputs.append({
                "prefix_from": low, "prefix_to_exclusive": high, "predictions": len(indices),
                "sum_kl_nats": kl, "top1_changes": flips, "top1_correct": hits, "sum_nll_nats": nll,
            })
        if a.read(1) or b.read(1):
            raise ValueError("Unexpected trailing data")
    return outputs


def discard(path):
    path.unlink(missing_ok=True)
    path.with_suffix(".json").unlink(missing_ok=True)


def evaluate(cache, source, builds, files, section):
    folder = cache / (source["repo"].replace("/", "--") + f"-{section}")
    folder.mkdir(exist_ok=True)
    outputs = [folder / f"result-{i}.json" for i in range(len(SETTINGS))]
    if all(t.is_file() for t in outputs):
        return
    ref = folder / "arm-0.bin"
    baseline = capture(ref, files[BASE], builds[BASE], "f16", section)
    for i, (q, kv) in enumerate(SETTINGS):
        if outputs[i].exists():
            continue
        t0 = time.monotonic()
        trial = folder / f"arm-{i}.bin"
        build = builds[q]
        info = baseline if not i else capture(trial, files[q], build, kv, section)
        comparison = ("vocab", "tokens", "start", "bos", "input_sha256")
        if any(baseline[k] != info[k] for k in comparison):
            raise ValueError("Cannot pair these builds")
        meta = {k: info[k] for k in comparison}
        rows = measure(ref, trial, info["vocab"])
        if not i and any(r["sum_kl_nats"] or r["top1_changes"] for r in rows):
            raise ValueError("Reference self-check failed")
        shared = {
            "repo_id": source["repo"], "revision": source["revision"], "quant": q,
            "kv_type": kv, "file_sha256": build["files"][0]["sha256"], "window": section,
            "context_tokens": WINDOW, "loaded_buffer_bytes": sum(info["loaded_bytes"]), **meta,
        }
        save(outputs[i], [{**shared, **row} for row in rows])
        if i:
            discard(trial)
        print(source["name"], section, q, kv, "verified", round(time.monotonic() - t0, 1), "s", flush=True)
    discard(ref)


def export(cache, output, cases):
    rows = []
    for section in sorted(ORDER):
        for source, _ in cases:
            folder = cache / (source["repo"].replace("/", "--") + f"-{section}")
            for i, setting in enumerate(SETTINGS):
                group = json.loads((folder / f"result-{i}.json").read_text())
                if (len(group) != len(BANDS) or sum(r["predictions"] for r in group) != len(POSITIONS)
                        or any((r["quant"], r["kv_type"]) != setting for r in group)):
                    raise ValueError("Unexpected result group")
                rows.extend(group)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote", len(rows), "aggregate rows,", sum(r["predictions"] for r in rows), "scored predictions.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=STUDY / "cache-study.csv")
    args = cli.parse_args()
    os.umask(0o077)
    if digest(CORPUS) != CORPUS_SHA:
        raise ValueError("Unexpected evaluation corpus")
    signature = hashlib.sha256()
    for path in (SCORE, Path(__file__), Path(__file__).with_name("inputs.py"), ROOT / "docs/catalog.json"):
        signature.update(path.read_bytes())
    signature.update(CORPUS_SHA.encode())
    cache = STUDY / "results" / signature.hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    cases = pairs()
    verified = {
        source["repo"]: {q: weight(source, b) for q, b in builds.items()}
        for source, builds in cases
    }
    print("Verified", len(cases), "pairs. Study ID", cache.name, flush=True)
    start = time.monotonic()
    for section in ORDER:
        for source, builds in cases:
            print("Starting", source["name"], section, "elapsed", round(time.monotonic() - start), flush=True)
            evaluate(cache, source, builds, verified[source["repo"]], section)
    export(cache, args.output, cases)


if __name__ == "__main__":
    main()
