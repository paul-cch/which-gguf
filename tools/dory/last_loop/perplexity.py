"""Compare two Dory quantizations on identical WikiText-2 positions.

The evaluator writes one log and exit record per invocation. Resuming only
accepts finished, unchanged cases. It never replaces an incomplete run.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

REVISION = "c7a2009584dce855eb7dece379010e89f1ceb521"
CORPUS = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"
MODELS = {
    "lastloop": "e9533e79a3727f673c7e452b5b863fcf1f883fcb2d72fec8023ce05534cb8d29",
    "maternion": "a782d2bdb37387081cf9e2b94df92892eb7fcb6bcf78dc44162465c58e90b490",
}
TOKENIZER = "e95e6a436c986d969ca7d7f6063282f583a544265e1b38587facb10c39ab078b"
CASES = (("per_loop", "f16"), ("last_loop", "f16"), ("last_loop", "q8_0"))
FIXED = [
    "--offline",
    "--fit",
    "off",
    "--load-mode",
    "mmap",
    "--no-repack",
    "-ngl",
    "0",
    "-fa",
    "on",
    "-t",
    "2",
    "-tb",
    "2",
    "-c",
    "512",
    "-b",
    "256",
    "-ub",
    "128",
    "--chunks",
    "2",
    "--verbosity",
    "4",
    "--log-colors",
    "off",
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_tokenizer(path):
    import gguf

    r = gguf.GGUFReader(path)
    with path.open("rb") as f:
        header = f.read(int(r.data_offset))
    fields = {}
    for k, v in r.fields.items():
        if k.startswith("tokenizer."):
            start = int(v.offset)
            end = start + sum(part.nbytes for part in v.parts)
            fields[k] = hashlib.sha256(header[start:end]).hexdigest()
    actual = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    require(len(fields) == 13 and actual == TOKENIZER, "Different tokenizer metadata")


def parse(log, mode, kind):
    """Verify effective settings, physical cache layout and both cumulative scores."""
    require((mode, kind) in CASES, "Unknown comparison")
    for name, value in {
        "n_ctx": 512,
        "n_batch": 256,
        "n_ubatch": 128,
        "n_seq_max": 1,
        "flash_attn": "enabled",
    }.items():
        matches = re.findall(rf"llama_context:\s*{name}\s*=\s*(\S+)", log)
        require(matches == [str(value)], "Unexpected " + name)
    for key, value in (("num_loops", "4"), ("recurrent_kv_cache_mode", mode)):
        lines = [
            s
            for s in log.splitlines()
            if "Using metadata override" in s and f"'dory2.{key}'" in s
        ]
        require(len(lines) == 1 and lines[0].split()[-1] == value, "Override " + key)
    cache = re.findall(
        r"llama_kv_cache: size =\s+[\d.]+ MiB \(\s*512 cells,\s*(\d+) layers,"
        r"\s*1/1 seqs\), K \((\w+)\):\s*([\d.]+) MiB, V \((\w+)\):\s*([\d.]+) MiB",
        log,
    )
    expected = 15 if mode == "per_loop" else 6
    require(len(cache) == 1, "Missing or ambiguous attention cache")
    layers, k, kb, v, vb = cache[0]
    require(int(layers) == expected and k == v == kind, "Cache mode or format changed")
    mib = expected * (1 if kind == "f16" else 17 / 32)
    require(all(abs(float(x) - mib) < 0.006 for x in (kb, vb)), "Unexpected KV size")
    report = "calculating perplexity over 2 chunks, n_ctx=512, batch_size=256, n_seq=1"
    require(log.count(report) == 1, "Wrong evaluation window")
    progress = re.findall(r"\[(\d+)\](\d+\.\d{4}),", log)
    require([i for i, _ in progress] == ["1", "2"], "Incomplete chunks")
    end = re.findall(r"Final estimate: PPL = (\d+\.\d{4}) \+/- (\d+\.\d{5})", log)
    require(len(end) == 1 and end[0][0] == progress[-1][1], "Different final score")
    scores = [float(v) for _, v in progress]
    require(all(math.isfinite(x) and x >= 1 for x in scores), "Invalid score")
    return {
        "mode": mode,
        "cache": kind,
        "attention_layers": expected,
        "first_chunk_ppl": scores[0],
        "ppl": scores[1],
    }


def save(path, doc):
    with path.open("x") as f:
        json.dump(doc, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def measure(args, lock):
    exe = args.evaluator.resolve()
    env = {
        "PATH": os.defpath,
        "LC_ALL": "C.UTF-8",
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "NO_COLOR": "1",
        "LD_LIBRARY_PATH": str(exe.parent),
        "GGML_BACKEND_PATH": str(exe.parent),
    }
    version = subprocess.check_output(
        [exe, "--version"], env=env, stderr=subprocess.STDOUT, text=True
    )
    require(REVISION[:7] in version, "Use the specified Dory fork")
    require(sha(args.corpus) == CORPUS, "Different corpus")
    for name, checksum in MODELS.items():
        path = getattr(args, name)
        require(sha(path) == checksum, "Different " + name + " model")
        check_tokenizer(path)
    settings = {
        "revision": REVISION,
        "evaluator_sha256": sha(exe),
        "corpus_sha256": CORPUS,
        "model_sha256": MODELS,
        "tokenizer_sha256": TOKENIZER,
        "loops": 4,
        "positions_per_case": 510,
        "flags": FIXED,
        "cases": [list(x) for x in CASES],
    }
    protocol = args.out / "protocol.json"
    if not protocol.exists():
        require(not args.resume, "No existing protocol")
        save(protocol, settings)
    else:
        require(
            args.resume and json.loads(protocol.read_bytes()) == settings,
            "Changed protocol",
        )
    results = []
    for name in MODELS:
        for mode, kv in CASES:
            stem = f"{name}-{mode}-{kv}"
            log = args.out / (stem + ".log")
            receipt = args.out / (stem + ".exit")
            override = f"dory2.num_loops=int:4,dory2.recurrent_kv_cache_mode=str:{mode}"
            flags = [*FIXED, "-ctk", kv, "-ctv", kv, "--override-kv", override]
            if not receipt.exists():
                require(not log.exists(), "Incomplete case, inspect before continuing")
                print("Starting", stem, flush=True)
                cmd = [exe, "-m", getattr(args, name), "-f", args.corpus, *flags]
                with log.open("xb") as f:
                    run = subprocess.run(
                        cmd,
                        check=False,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        pass_fds=(lock.fileno(),),
                    )
                save(
                    receipt,
                    {"code": run.returncode, "sha256": sha(log), "flags": flags},
                )
            else:
                require(args.resume, "Use --resume for a completed case")
            require(
                json.loads(receipt.read_bytes())
                == {"code": 0, "sha256": sha(log), "flags": flags},
                "Unsuccessful or modified case " + stem,
            )
            row = parse(log.read_text(errors="replace"), mode, kv)
            results.append({"model": name, **row})
            print(stem, row["ppl"], flush=True)
    result = {**settings, "results": results}
    out = args.out / "perplexity.json"
    if not out.exists():
        save(out, result)
    require(json.loads(out.read_bytes()) == result, "Result changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("evaluator", "corpus", *MODELS, "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(exist_ok=args.resume)
    with (args.out / "run.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        measure(args, lock)


if __name__ == "__main__":
    main()
