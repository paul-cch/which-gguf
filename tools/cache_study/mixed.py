"""Replay all nine K/V formats per model with the official b13638 evaluator."""

from __future__ import annotations

import argparse
import csv
import fcntl
import itertools
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

from inputs import BASE, CORPUS, CORPUS_SHA, STUDY, WORK, digest, pairs, weight

PROTOCOL = "7617ac8871e01b174a5089fd3967a0047cfe3299"
LIBS = {
    "llama-perplexity": "f4f40882006859626e9b2b490dc0b23cb3f150e92a1b3e1feeb4e078669d6801",
    "libllama-perplexity-impl.so": "d48a322670d45085581fe01c1dcc37c9bca8d926dcae5a51c7e5feb84f5527a5",
    "libllama-common.so.1": "264c2e02f172d9564b8819268f168eec82e045177e8de0d8a249b58ff3452b26",
    "libllama.so.1": "416ae1dd1c3fe31d4f9860a3c5507fefd4d8127c57793b331ac6ee3b1add552b",
    "libggml-base.so.1": "f13ad3bc7c8a72c680c201ad41fd1dabf9fb5f3524dad4a3217905858bee3902",
    "libggml.so.1": "82d16a3d9bb1e29b6d909d70741651369dc0b14d9663e5c4365b2d46387a3972",
    "libggml-cpu-haswell.so": "88af35e5682bad35af8e39fbba22ac25e156f634c6a7ca848bdf27c1557689af",
}
TYPES = ("f16", "q8_0", "q4_0")
CONTEXT = 2048
CHUNKS = 8
FLAGS = [
    "--fit",
    "off",
    "-ngl",
    "0",
    "-fa",
    "on",
    "-t",
    "2",
    "-tb",
    "2",
    "-c",
    str(CONTEXT),
    "-b",
    "512",
    "-ub",
    "128",
    "--chunks",
    str(CHUNKS),
    "--verbosity",
    "4",
    "--log-colors",
    "off",
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(log, key, value):
    """Reject silent fallbacks, truncated output and mismatched PPL readings."""
    for name, expected in {
        "n_ctx": 2048,
        "n_batch": 512,
        "n_ubatch": 128,
        "n_seq_max": 1,
        "flash_attn": "enabled",
    }.items():
        found = re.findall(rf":\s*{name}\s*=\s*(\S+)", log)
        require(found == [str(expected)], f"Unexpected {name} in the server log")
    kv = re.findall(r"K \((\w+)\):\s+([\d.]+) MiB, V \((\w+)\):\s+([\d.]+) MiB", log)
    require(bool(kv), "Missing cache allocations")
    for k, kb, v, vb in kv:
        require((k, v) == (key, value), "Cache fallback or wrong format")
        require(float(kb) > 0 and float(vb) > 0, "Empty cache")
    report = "calculating perplexity over 8 chunks, n_ctx=2048, batch_size=512, n_seq=1"
    require(log.count(report) == 1, "Wrong number or size of chunks")
    progress = re.findall(r"\[(\d+)\](\d+\.\d{4}),", log)
    require(
        [int(i) for i, _ in progress] == list(range(1, CHUNKS + 1)),
        "Incomplete chunk sequence",
    )
    final = re.findall(r"Final estimate: PPL = (\d+\.\d{4}) \+/- (\d+\.\d{5})", log)
    require(len(final) == 1 and final[0][0] == progress[-1][1], "Different final PPL")
    numbers = [float(p) for _, p in progress]
    require(all(math.isfinite(x) and x >= 1 for x in numbers), "Invalid PPL")
    return {
        "key_mib": round(sum(float(t[1]) for t in kv), 2),
        "value_mib": round(sum(float(t[3]) for t in kv), 2),
        "ppl": numbers[-1],
        **{f"cumulative_ppl_{i}": x for i, x in enumerate(numbers, 1)},
    }


def setup(runtime):
    for name, sha in LIBS.items():
        require(
            digest(runtime / name) == sha, f"Use the official b13638 version of {name}"
        )
    require(digest(CORPUS) == CORPUS_SHA, "Test file changed")
    env = {
        "PATH": os.defpath,
        "LC_ALL": "C",
        "OMP_NUM_THREADS": "2",
        "LD_LIBRARY_PATH": str(runtime),
        "GGML_BACKEND_PATH": str(runtime / "libggml-cpu-haswell.so"),
        "HF_HUB_OFFLINE": "1",
    }
    version = subprocess.check_output(
        [runtime / "llama-perplexity", "--version"], env=env, stderr=subprocess.STDOUT
    )
    require(b"build 13638, commit cbe12fcef" in version, "Different CPU runtime")
    return env


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def one(folder, runtime, env, model, item, prefix, lock):
    key, value = item["key_type"], item["value_type"]
    stem = f"{prefix}-{key}-{value}"
    log = folder / (stem + ".log")
    mark = folder / (stem + ".json")
    done = folder / (stem + ".exit")
    fresh = not log.exists()
    if fresh:
        require(
            not done.exists() and not mark.exists(), "Missing log for a completed run"
        )
        cmd = [
            "prlimit",
            "--as=6442450944",
            "--cpu=7200",
            "--core=0",
            "--",
            runtime / "llama-perplexity",
            "--offline",
            "-m",
            model,
            "-f",
            CORPUS,
            *FLAGS,
            "-ctk",
            key,
            "-ctv",
            value,
        ]
        # The evaluator inherits the lock even if this Python process exits.
        with log.open("xb") as f:
            result = subprocess.run(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),),
                check=False,
            )
        save(done, {"exit": result.returncode, "sha256": digest(log)})
    require(done.exists(), f"Review unfinished log {log.name} before continuing")
    receipt = json.loads(done.read_bytes())
    require(
        receipt == {"exit": 0, "sha256": digest(log)}, f"Check failed run {log.name}"
    )
    row = {**item, **parse(log.read_text(errors="replace"), key, value)}
    if mark.exists():
        require(json.loads(mark.read_bytes()) == row, "Checkpoint changed")
    else:
        save(mark, row)
    return row, fresh


def run(args, lock):
    runtime = args.runtime.resolve()
    env = setup(runtime)
    models = pairs()
    require(len(models) == 6, "Unexpected model count")
    inputs = []
    for source, builds in models:
        b = builds[BASE]
        f = weight(source, b)
        inputs.append((source, f, b["files"][0]["sha256"]))
    plan = {
        "protocol": PROTOCOL,
        "corpus": CORPUS_SHA,
        "runtime": LIBS,
        "flags": FLAGS,
        "types": list(TYPES),
        "models": [[s["repo"], s["revision"], h] for s, _, h in inputs],
    }
    path = args.out / "protocol.json"
    if args.resume:
        require(json.loads(path.read_bytes()) == plan, "Study inputs changed")
    else:
        save(path, plan)
    rows = []
    added = 0
    for i, (src, model, sha) in enumerate(inputs):
        for k, v in itertools.product(TYPES, repeat=2):
            item = {
                "repo_id": src["repo"],
                "revision": src["revision"],
                "quant": BASE,
                "file_sha256": sha,
                "context_tokens": CONTEXT,
                "key_type": k,
                "value_type": v,
                "chunks": CHUNKS,
                "predictions": CHUNKS * (CONTEXT // 2 - 1),
            }
            start = time.monotonic()
            row, new = one(args.out, runtime, env, model, item, i, lock)
            rows.append(row)
            if new:
                print(
                    len(rows),
                    src["name"],
                    k,
                    v,
                    f"{row['ppl']:.4f}",
                    f"{time.monotonic() - start:.1f} s",
                    flush=True,
                )
                added += 1
                if added == args.max_new and len(rows) < 54:
                    print("Stopped at a completed checkpoint", flush=True)
                    return
    require(len(rows) == 54, "Incomplete grid")
    with (args.out / "mixed.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Completed 54 runs and", sum(r["predictions"] for r in rows), "predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=STUDY / "mixed")
    parser.add_argument("--runtime", type=Path, default=WORK / "official")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-new", type=int, choices=range(1, 55), metavar="N")
    args = parser.parse_args()
    os.umask(0o077)
    if not args.resume:
        args.out.mkdir()
    require(
        args.out.is_dir() and not args.out.is_symlink(), "Choose a private directory"
    )
    with (args.out / "run.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (args.out / "mixed.csv").exists(), "Already complete")
        run(args, lock)


if __name__ == "__main__":
    main()
