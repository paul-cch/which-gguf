"""Continue a cleanly stopped paired conversion at a complete chunk boundary.

Use only after the original process has exited. Verify the full existing prefix
before appending any new data. An HTTP resume re-reads the source prefix to
rebuild its SHA-256 state. The original journal and output bytes are preserved.
"""

from __future__ import annotations

import argparse
import bisect
import fcntl
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import convert as c


def matching(data, result, start, selected):
    records = bytearray()
    for pos in selected:
        j = pos - start
        records.extend(struct.pack("<I", pos))
        records.extend(data[j * c.SOURCE : (j + 1) * c.SOURCE])
        records.extend(result[j * c.OUTPUT : (j + 1) * c.OUTPUT])
    return records


def resume(program, folder, positions, local):
    file = folder / c.TARGET
    temp = folder / (c.TARGET + ".partial")
    sample = folder / "sample.bin"
    log = folder / "progress.jsonl"
    record = folder / "conversion.json"
    journal = folder / "recovery.jsonl"
    for p in (file, record, journal):
        c.require(
            not p.exists() and not p.is_symlink(),
            "Recovery has already started or completed",
        )
    for p in (temp, sample, log):
        c.require(
            p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1,
            "Unexpected input file",
        )
    ids = c.sample_indices(positions)
    size = temp.stat().st_size
    initial, tail = divmod(size - c.HEADER, c.OUTPUT)
    c.require(
        0 < initial < c.ROWS and not tail and initial % c.STEP == 0,
        "Need a complete chunk boundary",
    )
    total_picked = bisect.bisect_left(ids, initial)
    c.require(
        sample.stat().st_size == total_picked * (4 + c.SOURCE + c.OUTPUT),
        "Incomplete sample",
    )
    saved = [json.loads(s) for s in log.read_text().splitlines()]
    c.require(
        [s["rows"] for s in saved] == list(range(c.STEP, initial + 1, 32 * c.STEP)),
        "Missing checkpoint",
    )
    states = {s["rows"]: s for s in saved}
    last = saved[-1]
    totals = {
        k: last[k] for k in ("empty_blocks", "nonzero", "squares", "error", "decoded")
    }
    room = len(ids) * (c.SOURCE + c.OUTPUT + 4) + 3 * 2**30
    c.require(
        shutil.disk_usage(folder).free > c.FINAL - size + room,
        "Insufficient space to reserve output",
    )
    start = time.monotonic()
    binary = c.digest(program)
    sh = hashlib.sha256()
    oh = hashlib.sha256()
    stream = c.blocks(local)
    first = next(stream)
    sh.update(first)
    seen = picked = 0
    with temp.open("rb") as old, sample.open("rb") as paired:
        preamble = old.read(c.HEADER)
        c.require(preamble == c.header(first), "Header mismatch")
        oh.update(preamble)
        while seen < initial:
            data = next(stream)
            c.require(len(data) == c.STEP * c.SOURCE, "Short source chunk")
            sh.update(data)
            result = old.read(c.STEP * c.OUTPUT)
            oh.update(result)
            if seen >= last["rows"]:
                expected, stats = c.convert(data, program)
                c.require(result == expected, "Unverified tail differs from encoder")
                for key in totals:
                    totals[key] += stats[key]
            stop = bisect.bisect_left(ids, seen + c.STEP, picked)
            keep = matching(data, result, seen, ids[picked:stop])
            c.require(keep == paired.read(len(keep)), "Prefix sample mismatch")
            seen += c.STEP
            picked = stop
            if seen in states:
                item = states[seen]
                c.require(
                    item["samples"] == picked
                    and item["input"] == sh.hexdigest()
                    and item["output"] == oh.hexdigest(),
                    "Checkpoint digest mismatch",
                )
                if seen == c.STEP or seen % (32 * c.STEP * 8) == c.STEP:
                    print("Verified", seen, "of", initial, "existing rows", flush=True)
        c.require(
            picked == total_picked and not old.read(1) and not paired.read(1),
            "Existing prefix changed",
        )
    c.require(
        temp.stat().st_size == size and c.digest(program) == binary, "Inputs changed"
    )
    prefix_hash = oh.hexdigest()
    print(
        "All existing data verified",
        seen,
        "rows",
        picked,
        "samples",
        prefix_hash,
        flush=True,
    )
    # Reserve the remainder once, without changing the visible file length.
    # This avoids sudden filesystem preallocation during later chunk writes.
    subprocess.run(
        [
            "fallocate",
            "--keep-size",
            "--offset",
            str(size),
            "--length",
            str(c.FINAL - size),
            temp,
        ],
        check=True,
    )
    c.require(
        temp.stat().st_blocks * 512 >= c.FINAL
        and temp.stat().st_size == size
        and shutil.disk_usage(folder).free > room,
        "Incomplete disk reservation",
    )
    with (
        temp.open("ab") as dst,
        sample.open("ab") as extra,
        journal.open("x", encoding="utf-8") as out,
    ):

        def checkpoint():
            for f in (dst, extra):
                f.flush()
                os.fsync(f.fileno())
            s = {
                "rows": seen,
                "samples": picked,
                "input": sh.hexdigest(),
                "output": oh.hexdigest(),
                "elapsed": round(time.monotonic() - start, 2),
                **totals,
            }
            out.write(json.dumps(s, allow_nan=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            print(
                seen,
                "of",
                c.ROWS,
                "rows",
                picked,
                "samples",
                s["elapsed"],
                "s",
                flush=True,
            )

        checkpoint()
        for data in stream:
            n = min(c.STEP, c.ROWS - seen)
            c.require(
                n > 0 and len(data) == n * c.SOURCE, "Unexpected continuation chunk"
            )
            c.require(
                shutil.disk_usage(folder).free > room, "Free-space reserve too low"
            )
            sh.update(data)
            result, stats = c.convert(data, program)
            oh.update(result)
            for key in totals:
                totals[key] += stats[key]
            stop = bisect.bisect_left(ids, seen + n, picked)
            extra.write(matching(data, result, seen, ids[picked:stop]))
            picked = stop
            dst.write(result)
            seen += n
            c.require(dst.tell() == c.HEADER + seen * c.OUTPUT, "Write error")
            if seen % (32 * c.STEP) == 0 or seen == c.ROWS:
                checkpoint()
            del data, result
    c.require(
        seen == c.ROWS and temp.stat().st_size == c.FINAL and picked == len(ids),
        "Incomplete output",
    )
    c.require(
        sample.stat().st_size == len(ids) * (4 + c.SOURCE + c.OUTPUT),
        "Incomplete paired sample",
    )
    c.require(
        sh.hexdigest() == c.INPUT_SHA and c.digest(program) == binary, "Inputs changed"
    )
    c.require(c.digest(temp) == oh.hexdigest(), "Output readback mismatch")
    info = {
        "repo": c.REPO,
        "revision": c.REVISION,
        "input_sha256": sh.hexdigest(),
        "input_bytes": c.LENGTH,
        "rows": seen,
        "elements": seen * 256,
        "output_sha256": oh.hexdigest(),
        "output_bytes": c.FINAL,
        "relative_rmse": math.sqrt(totals["error"] / totals["squares"]),
        "totals": totals,
        "encoder_sha256": binary,
        "source_sha256": c.digest(Path(c.__file__)),
        "positions_sha256": c.LOOKUP_SHA,
        "sampled_rows": picked,
        "sample_sha256": c.digest(sample),
        "recovery": {
            "source_sha256": c.digest(Path(__file__)),
            "verified_prefix_rows": initial,
            "checkpoint_rows": last["rows"],
            "verified_prefix_sha256": prefix_hash,
        },
    }
    os.link(temp, file)
    temp.unlink()
    with record.open("x", encoding="utf-8") as f:
        json.dump(info, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("program", "folder", "positions"):
        cli.add_argument(name, type=Path)
    src = cli.add_mutually_exclusive_group(required=True)
    src.add_argument("--local", type=Path)
    src.add_argument("--download", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    with (args.folder / "recovery.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resume(args.program.resolve(), args.folder, args.positions, args.local)
