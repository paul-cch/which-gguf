"""Read tensor shapes in the published GGUF templates. Never fetch full models."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mtp"))
from snapshot import WORK, device, require, snapshot


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_headers(paths, executable):
    cmd = [
        "prlimit",
        "--as=1073741824",
        "--cpu=60",
        "--core=0",
        "--",
        executable,
        "--layout",
        *paths,
    ]
    child = subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        env={"PATH": os.defpath},
        timeout=180,
    )
    lines = iter(child.stdout.splitlines(keepends=True))
    for _ in paths:
        head = next(lines)
        fields = head.split()
        require(len(fields) == 7, "Unexpected layout header.")
        n = int(fields[0])
        require(0 <= n <= 100000, "Invalid tensor count.")
        yield head + b"".join(next(lines) for _ in range(n))
    require(next(lines, None) is None, "Extra tensor records.")


def original(directory, part, output):
    """Match the original collector's five fields and byte offsets exactly."""
    lines = output.decode().splitlines()
    n, _, a, *_ = lines[0].split("\t")
    length = part["bytes"] - part["payload_bytes"]
    head = f"{n}\t{length}\t{a}\n"
    body = "".join("\t".join(line.split("\t")[:5]) + "\n" for line in lines[1:])
    require(
        (directory / part["sha256"]).read_text() == head + body,
        "Template differs from the original directory.",
    )


def run(args):
    os.umask(0o077)
    builds, data = snapshot()
    files = {}
    for b in builds:
        for f in b["parts"]:
            files.setdefault(f["template"], {})[f["sha256"]] = f
    require(set(data) == files.keys(), "Unpaired templates.")
    params = {
        "schema": 1,
        "executable_sha256": sha(args.binary),
        "templates_sha256": device.SHA256,
        "reader_sha256": sha(Path(__file__)),
    }
    args.out.mkdir(mode=0o700)
    docs = args.out / "directories"
    docs.mkdir(mode=0o700)
    count = 0
    originals = 0
    rows = 0
    issues = []
    digests = {}
    keys = sorted(data)
    for start in range(0, len(keys), 24):
        require(
            shutil.disk_usage(args.out).free > args.reserve_gib * 2**30,
            "Disk reserve reached.",
        )
        batch = keys[start : start + 24]
        with tempfile.TemporaryDirectory(dir=args.out) as folder:
            inputs = []
            for key in batch:
                f = Path(folder) / key
                f.write_bytes(data[key])
                inputs.append(f)
            for key, output in zip(
                batch, read_headers(inputs, args.binary), strict=True
            ):
                count += 1
                rows += int(output.split(b"\t", 1)[0])
                with (docs / (key + ".gz")).open("xb") as stream:
                    stream.write(gzip.compress(output, compresslevel=2, mtime=0))
                digests[key] = hashlib.sha256(output).hexdigest()
                if args.original_dirs:
                    for part in files[key].values():
                        try:
                            original(args.original_dirs, part, output)
                        except (OSError, ValueError):
                            issues.append(part["sha256"])
                        else:
                            originals += 1
        if start % 480 == 0:
            print(count, "of", len(keys), "templates checked", flush=True)
    require(count == len(data), "Incomplete scan")
    record = {
        **params,
        "digests": digests,
        "unique_templates": count,
        "unique_files": sum(len(x) for x in files.values()),
        "matched_originals": originals,
        "differences": issues,
        "template_rows": rows,
    }
    with (args.out / "summary.json").open("x") as f:
        json.dump(record, f, sort_keys=True)
    print(
        {
            k: v if k != "differences" else len(v)
            for k, v in record.items()
            if k != "digests"
        }
    )
    require(not issues, "Review original directory mismatches.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, help="New scratch directory")
    cli.add_argument("--binary", type=Path, default=WORK / "tensor-layout")
    cli.add_argument(
        "--original-dirs",
        type=Path,
        help="Optional tensor-directories folder from tools/tensors.py",
    )
    cli.add_argument("--reserve-gib", type=int, default=1)
    run(cli.parse_args())
