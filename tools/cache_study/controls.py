"""Reproduce the two exploratory controls specified in controls.md."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import time
from pathlib import Path

from inputs import BASE, CORPUS_SHA, STUDY, WORK, pairs, weight
from mixed import FLAGS, LIBS, one, require, save, setup
from mixed_results import GRID, csv_bytes, models, raw_row

PROTOCOL = "54d0d21257f4703867e06e17688fded7002d26c2"
SELECTED = (3, 2, 0)
FORMATS = (
    ("iq4_nl", "q4_0"),
    ("iq4_nl", "iq4_nl"),
    ("q4_1", "q4_0"),
    ("q5_0", "q4_0"),
    ("q5_1", "q4_0"),
)
NO_ROTATION = (
    ("f16", "f16"),
    ("q4_0", "f16"),
    ("f16", "q4_0"),
    ("q8_0", "q4_0"),
    ("q4_0", "q8_0"),
    ("q4_0", "q4_0"),
)
CASES = [
    (i, rotate, k, v)
    for i in SELECTED
    for rotate, specs in ((True, FORMATS), (False, NO_ROTATION))
    for k, v in specs
]


def plan():
    cohort = models()
    return dict(
        protocol=PROTOCOL,
        corpus=CORPUS_SHA,
        runtime=LIBS,
        flags=FLAGS,
        cases=[list(x) for x in CASES],
        files=[cohort[i][-1]["sha256"] for i in SELECTED],
    )


def run(args, lock):
    runtime = args.runtime.resolve()
    env = setup(runtime)
    cohort, source = models(), pairs()
    files = {i: weight(source[i][0], source[i][1][BASE]) for i in SELECTED}
    path = args.out / "protocol.json"
    if args.resume:
        require(json.loads(path.read_bytes()) == plan(), "Study inputs changed")
    else:
        save(path, plan())
    rows = []
    for i, rotate, k, v in CASES:
        require(
            shutil.disk_usage(args.out).free > args.reserve_gib * 2**30,
            "Low disk space",
        )
        _, name, repo, rev, file = cohort[i]
        prefix = f"{i}-" + ("default" if rotate else "disabled")
        stem = f"{prefix}-{k}-{v}"
        item = dict(
            repo_id=repo,
            revision=rev,
            file_sha256=file["sha256"],
            quant=BASE,
            context_tokens=2048,
            key_type=k,
            value_type=v,
            predictions=8184,
            chunks=8,
        )
        require(
            (k, v) not in GRID if rotate else (k, v) in GRID, "Unexpected comparison"
        )
        require(source[i][1][BASE]["files"][0] == file, "Wrong weight file")
        run_env = env if rotate else dict(env, LLAMA_ATTN_ROT_DISABLE="1")
        start = time.monotonic()
        try:
            _, new = one(args.out, runtime, run_env, files[i], item, prefix, lock)
        except ValueError:
            # Only a recorded nonzero process exit counts as a failed comparison.
            failed = args.out / (stem + ".exit")
            if not failed.is_file() or json.loads(failed.read_bytes())["exit"] == 0:
                raise
            print("Failed", stem, flush=True)
            continue
        log = (args.out / (stem + ".log")).read_text(errors="replace")
        marker = "attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)"
        require(log.count(marker) == int(not rotate), "Rotation setting mismatch")
        row = raw_row(args.out, stem, cohort[i], k, v, rotate=rotate)
        rows.append(dict(**row, rotation_enabled=rotate))
        if new:
            print(
                len(rows),
                name,
                stem,
                f"{row['ppl']:.4f}",
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )
    require(len(rows) == 33, "Record failed settings separately before analysis")
    with (args.out / "controls.csv").open("xb") as f:
        f.write(csv_bytes(rows))
    print("Completed", len(rows), "controls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=STUDY / "controls")
    parser.add_argument("--runtime", type=Path, default=WORK / "official")
    parser.add_argument("--reserve-gib", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    require(args.reserve_gib >= 1, "Reserve at least 1 GiB")
    if not args.resume:
        args.out.mkdir()
    require(
        args.out.is_dir() and not args.out.is_symlink(), "Choose a private directory"
    )
    with (args.out / "run.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (args.out / "controls.csv").exists(), "Already complete")
        run(args, lock)


if __name__ == "__main__":
    main()
