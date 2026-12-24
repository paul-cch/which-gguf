"""Replay the exploratory Glimmer and compact Qwen4 KV grids on Linux, offline."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from . import kv_check
else:
    import kv_check

require = kv_check.require
MANIFEST = Path(__file__).with_name("large_inputs.json")
SPEC = json.loads(MANIFEST.read_bytes())
FIRST = (*kv_check.SWAP, ("q4_0", "f16"), ("f16", "q4_0"))
LAST = (("q8_0", "q8_0"), ("q4_0", "q4_0"), ("q8_0", "f16"), ("f16", "q8_0"))
TESTS = [
    (m, k, v) for group in (FIRST, LAST) for m in ("glimmer", "qwen4") for k, v in group
]
CTX, CHUNKS, THREADS = 2048, 4, 4
PREDICTIONS = (CTX // 2 - 1) * CHUNKS


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, doc):
    with path.open("x") as f:
        json.dump(doc, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def confirm(path, doc):
    if path.exists():
        require(json.loads(path.read_bytes()) == doc, f"Changed record {path.name}")
    else:
        write(path, doc)


def identity():
    return {
        "protocol": SPEC["protocol"],
        "manifest_sha256": digest(MANIFEST),
        "runner_sha256": digest(Path(__file__)),
        "checker_sha256": digest(Path(kv_check.__file__)),
        "context_tokens": CTX,
        "threads": THREADS,
        "chunks": CHUNKS,
        "no_repack": True,
        "tests": [list(case) for case in TESTS],
    }


def verify_files(args):
    groups = {
        name: kv_check.inputs(getattr(args, name), args.text)[:-1]
        for name in SPEC["models"]
    }
    checked = [(args.text, SPEC["corpus"])]
    for name, paths in groups.items():
        checked.extend(zip(paths, SPEC["models"][name]["files"], strict=True))
    files = [p for p, _ in checked] + [args.runtime / p for p in SPEC["runtime"]]
    original = kv_check.stamp(files)
    for path, ref in checked:
        require(
            path.stat().st_size == ref["bytes"] and digest(path) == ref["sha256"],
            "Unexpected input. Check large_inputs.json.",
        )
    for name, expected in SPEC["runtime"].items():
        require(
            digest(args.runtime / name) == expected, f"Use the official b13638 {name}."
        )
    require(original == kv_check.stamp(files), "Input changed during verification.")
    return files, original


def environment(runtime):
    env = {
        "PATH": os.defpath,
        "LC_ALL": "C",
        "OMP_NUM_THREADS": str(THREADS),
        "LD_LIBRARY_PATH": str(runtime),
        "GGML_BACKEND_PATH": str(runtime / "libggml-cpu-haswell.so"),
        "HF_HUB_OFFLINE": "1",
    }
    version = subprocess.check_output(
        [runtime / "llama-perplexity", "--version"],
        env=env,
        stderr=subprocess.STDOUT,
        timeout=30,
    )
    require(b"build 13638, commit cbe12fcef" in version, "Different CPU runtime")
    return env


def reading(log, name, k, v):
    result = kv_check.parse(log, k, v, CTX, CHUNKS, THREADS)
    require("CPU_REPACK model buffer" not in log, "Repacked weights")
    require("LLAMA_ATTN_ROT_DISABLE" not in log, "Rotation disabled")
    require(
        re.findall(r"prompt eval time\s*=\s*[\d.]+ ms /\s*(\d+) tokens", log)
        == [str(CTX * CHUNKS)],
        "Unexpected token count",
    )
    rounded = {}
    for kind in ("KV", "rotation", "RS"):
        values = re.findall(rf"CPU\s+{kind} buffer size\s*=\s*([\d.]+) MiB", log)
        rounded[kind] = [float(t) for t in values]
    require(
        rounded["KV"] and abs(sum(rounded["KV"]) - result["kv_mib"]) < 0.011,
        "Different KV buffer totals",
    )
    planned = SPEC["models"][name]["context_bytes"][k if k == v else f"{k}:{v}"]
    values = [x for group in rounded.values() for x in group]
    require(
        abs(sum(values) - planned / 2**20) <= len(values) * 0.005001,
        "Context allocation differs from plan",
    )
    return {
        **result,
        "predictions": PREDICTIONS,
        "buffers_mib": rounded,
        "context_bytes": planned,
    }


def space_problem(args):
    if shutil.disk_usage(args.out).free < args.min_free_gib * 2**30:
        return "disk"
    if args.min_ram_mib:
        kb = int(
            next(
                line.split()[1]
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
        )
        if kb < args.min_ram_mib * 1024:
            return "memory"
    if args.stop_at and time.time() >= args.stop_at:
        return "time"
    return None


def measure(args, cmd, env, log, locks):
    require(
        space_problem(args) is None, "Insufficient resources to start the evaluator."
    )
    start = time.monotonic()
    stop = None
    with log.open("xb") as f:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            pass_fds=locks,
            start_new_session=True,
        )
        try:
            while True:
                pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
                if pid:
                    proc.returncode = os.waitstatus_to_exitcode(status)
                    break
                stop = space_problem(args)
                if stop:
                    os.killpg(proc.pid, signal.SIGKILL)
                    _, status, usage = os.wait4(proc.pid, 0)
                    proc.returncode = os.waitstatus_to_exitcode(status)
                    break
                time.sleep(2)
        finally:
            if proc.returncode is None:
                proc.kill()
                proc.wait()
        f.flush()
        os.fsync(f.fileno())
    return {
        "exit": proc.returncode,
        "log_sha256": digest(log),
        "seconds": round(time.monotonic() - start, 2),
        "peak_kib": usage.ru_maxrss,
        "stop": stop,
    }


def one(args, env, index, case, locks):
    name, k, v = case
    stem = args.out / f"{index:02d}-{name}-{k}-{v}"
    log = stem.with_suffix(".log")
    receipt = stem.with_suffix(".exit")
    record = stem.with_suffix(".json")
    if not log.exists():
        require(
            not args.check and not receipt.exists() and not record.exists(),
            "Missing evaluation log",
        )
        cmd = [
            args.runtime / "llama-perplexity",
            *kv_check.arguments(
                getattr(args, name), args.text, CTX, CHUNKS, THREADS, True
            ),
            "-ctk",
            k,
            "-ctv",
            v,
        ]
        write(receipt, measure(args, cmd, env, log, locks))
    require(receipt.is_file(), f"Review unfinished log {log.name}.")
    meta = json.loads(receipt.read_bytes())
    require(meta["log_sha256"] == digest(log), "Log changed")
    result = dict(model=name, key_type=k, value_type=v, **meta)
    if meta["exit"]:
        result["status"] = meta["stop"] or "evaluator_error"
    else:
        try:
            parsed = reading(log.read_text(errors="replace"), name, k, v)
        except ValueError as exc:
            result.update(status="unverified", reason=str(exc))
        else:
            result.update(status="ok", **parsed)
    require(not args.check or record.exists(), "Missing checkpoint.")
    confirm(record, result)
    return result


def run(args, locks=()):
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if not args.check and not args.resume:
        args.out.mkdir(mode=0o700)
    require(
        args.out.is_dir()
        and not args.out.is_symlink()
        and args.out.stat().st_mode & 0o077 == 0,
        "Use a private working directory",
    )
    protocol = args.out / "protocol.json"
    final = args.out / "report.json"
    with (args.out / "run.lock").open("rb" if args.check else "ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(final.exists() == args.check, "Use --check only for a completed run.")
        require(
            protocol.exists() == (args.check or args.resume),
            "Unexpected protocol file.",
        )
        spec = identity()
        confirm(protocol, spec)
        if args.check:
            env = {}
        else:
            require(
                space_problem(args) is None, "Insufficient resources for the study."
            )
            files, original = verify_files(args)
            env = environment(args.runtime)
        results = []
        for i, case in enumerate(TESTS, 1):
            if not args.check:
                require(kv_check.stamp(files) == original, "Inputs changed")
            row = one(args, env, i, case, (*locks, lock.fileno()))
            if not args.check:
                require(kv_check.stamp(files) == original, "Inputs changed")
                print(
                    i, *case, row["status"], row.get("ppl"), flush=True, file=sys.stderr
                )
            results.append(row)
            if row["stop"] or row["exit"] < 0:
                break
        report = dict(
            **spec, results=results, omitted=[list(x) for x in TESTS[len(results) :]]
        )
        confirm(final, report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("glimmer", "qwen4", "text", "runtime"):
        parser.add_argument(
            "--" + name,
            type=Path,
            help="Local path. Use the first shard of a split model.",
        )
    parser.add_argument(
        "--out", type=Path, required=True, help="New private output directory"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--check",
        action="store_true",
        help="Reparse a completed run without loading weights",
    )
    modes.add_argument(
        "--resume", action="store_true", help="Continue at a completed checkpoint"
    )
    parser.add_argument("--min-free-gib", type=int, default=5)
    parser.add_argument("--min-ram-mib", type=int, default=1400)
    parser.add_argument(
        "--stop-at", type=int, default=0, help="Optional Unix timestamp for a hard stop"
    )
    args = parser.parse_args()
    if min(args.min_free_gib, args.min_ram_mib, args.stop_at) < 0:
        parser.error("Use nonnegative resource limits.")
    if not args.check:
        for name in ("glimmer", "qwen4", "text", "runtime"):
            if not getattr(args, name):
                parser.error(f"--{name} is required")
            setattr(args, name, getattr(args, name).absolute())
    report = run(args)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
