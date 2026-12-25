"""Reproduce the CPU plans for Loyal Puli 1.5 TQ1_G using its 13 MB GGUF header."""

import argparse
import csv
import hashlib
import itertools
import os
import subprocess as sp
import tempfile
import urllib.request
from pathlib import Path

CREDIT = "Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)"
REV = "1942c4667ec1ac4ba2c64513739f3b99390ab983"
NAME = "Loyal-Puli-1.5-30B-TQ1_G.gguf"
URL = f"https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF/resolve/{REV}/{NAME}"
SIZE = 7603581504
END = 13175360
DIGEST = "1d2c851b5f1d35abd1af273ceeb04cd67fc143396a4519434f0ac6f82a919f5f"
CONTEXTS = tuple(2**i for i in range(11, 18))
CACHES = ("f16", "q8_0", "q4_0")
MIB = 2**20


def read_header(local):
    if local:
        with local.open("rb") as f:
            blob = f.read(END)
    else:
        hdrs = {"Range": f"bytes=0-{END - 1}", "Accept-Encoding": "identity"}
        with urllib.request.urlopen(
            urllib.request.Request(URL, headers=hdrs), timeout=70
        ) as r:
            if (
                r.status != 206
                or r.headers.get("Content-Range") != f"bytes 0-{END - 1}/{SIZE}"
            ):
                raise ValueError(
                    "Expected a bounded range. Stopped before reading the body."
                )
            blob = r.read(END + 1)
    if len(blob) != END or hashlib.sha256(blob).hexdigest() != DIGEST:
        raise ValueError("Use Loyal’s pinned TQ1_G file.")
    return blob


def run(binary, *flags):
    p = sp.run(
        [binary, *flags],
        capture_output=True,
        check=True,
        text=True,
        timeout=160,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2"},
    )
    return p.stdout


def plan(exe, model, chat):
    flags = "--chat-contexts-kv" if chat else "--contexts-kv"
    meta, *lines = run(exe, flags, ",".join(map(str, CONTEXTS)), model).splitlines()
    if meta != "muse-glimmer 131072 27875486208 52 0":
        raise ValueError("Unexpected model architecture")
    rows = {}
    for line in lines:
        pair, *values = line.split()
        k, v = pair.split(":") if ":" in pair else (pair, pair)
        n, w, c, tmp, repack = map(int, values)
        if min(w, c, tmp) <= 0 or repack or (k, v, n) in rows:
            raise ValueError(line)
        rows[k, v, n] = (w, c, tmp)
    if set(rows) != set(itertools.product(CACHES, CACHES, CONTEXTS)):
        raise ValueError("Expected all 63 allocations")
    return rows


def compare(binary, model, planner):
    chat = plan(planner, model, True)
    fit = plan(planner, model, False)
    rows = []
    for (k, v, n), (w, c, scratch) in chat.items():
        cmd = (
            "--offline",
            "--fit-print",
            "on",
            "--device",
            "none",
            "-ngl",
            "0",
            "--no-repack",
            "-m",
            model,
            "-c",
            str(n),
            "-ctk",
            k,
            "-ctv",
            v,
            "-b",
            "512",
            "-ub",
            "128",
            "-fa",
            "on",
            "-np",
            "1",
            "-t",
            "2",
        )
        fit_values = fit[k, v, n]
        expected = ["Host", *[str(x // MIB) for x in fit_values]]
        got = run(binary, *cmd).split()
        if got != expected or (w, c) != fit_values[:2]:
            raise ValueError((k, v, n, got, expected))
        rows.append(
            (k, v, n, w, c, scratch, w + c + scratch, fit_values[2], sum(fit_values))
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--planner", required=True, type=Path)
    parser.add_argument("--fit", required=True, type=Path)
    parser.add_argument(
        "--local", type=Path, help="A local TQ1_G GGUF or its complete header"
    )
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    print(CREDIT, flush=True)
    if opt.out.exists():
        parser.error("Choose a new CSV path")
    data = read_header(opt.local)
    with tempfile.TemporaryDirectory(dir=opt.out.parent) as temp:
        path = Path(temp) / NAME
        with path.open("xb") as f:
            f.write(data)
            f.truncate(SIZE)
        if path.stat().st_blocks * 512 > END + MIB:
            raise OSError("Use a filesystem supporting sparse files")
        rows = compare(opt.fit.resolve(), path, opt.planner.resolve())
    with opt.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "key",
                "value",
                "positions",
                "model_bytes",
                "context_bytes",
                "chat_compute_bytes",
                "chat_total_bytes",
                "fit_compute_bytes",
                "fit_total_bytes",
            ]
        )
        writer.writerows(rows)
    print(f"Checked {len(rows)} CPU plans against llama-fit-params. No weights loaded.")


if __name__ == "__main__":
    main()
