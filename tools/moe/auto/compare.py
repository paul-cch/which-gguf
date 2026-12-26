"""Reproduce the b13638 comparison with a synthetic MoE on software Vulkan.

This test starts a real llama-server on a temporary private Unix socket. It
never serves a language model. Only the exact zero-weight fixture is accepted.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

FIXTURE = "8bb92b10d6a094843ac61bdbf6f7c3b9615f2782e033eaa408e3d607f5f0b05c"
RELEASE = {
    "llama-server": "70ed81e32ded506c82d4a8681719333684382f4cc65d6d5c8a459663d8871357",
    "libllama-server-impl.so": "76ce7ab3023013ea814bff3f34faefb1f9fc3ffdb9deb6c70134c1f81ef0744a",
    "llama-fit-params": "1d5db73cc64324b95fe58cbf09a8d4d7c33996ebe0b121179dd3004bbef6ffa0",
    "libllama-fit-params-impl.so": "bee63e0375dc92617cba3685b3a9f102d8be5f4b60549750ff9546570fc428fe",
}
CASES = (
    (8192, "q8_0", 256, True),
    (2048, "f16", 256, True),
    (1024, "q4_0", 256, True),
    (512, "q8_0/q4_0", 256, True),
    (4096, "q4_0/q8_0", 512, True),
    (8192, "q8_0", 256, False),
    (8192, "q8_0", 16384, True),
    (8192, "q8_0", 16384, False),
)


class LocalAPI(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(15)
        self.sock.connect(self.host)


def must(ok, what):
    if not ok:
        raise ValueError(what)


def server(binary, flags, work, env):
    path = work / "check.sock"
    command = [
        binary,
        *flags,
        "--host",
        str(path),
        "--no-webui",
        "--no-warmup",
        "--cache-ram",
        "0",
        "--alias",
        "fixture",
    ]
    ready = threading.Event()
    lines = []
    proc = subprocess.Popen(
        command,
        cwd=work,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    def capture():
        try:
            for line in proc.stdout:
                lines.append(line)
                if b"listening on" in line:
                    ready.set()
        finally:
            ready.set()

    reader = threading.Thread(target=capture, daemon=True)
    reader.start()
    try:
        must(
            ready.wait(90) and proc.poll() is None and path.is_socket(),
            "Server did not start",
        )
        client = LocalAPI(str(path))
        try:
            client.request("GET", "/health", headers={"Host": "localhost"})
            reply = client.getresponse()
            must(
                reply.status == 200
                and json.loads(reply.read(8192)).get("status") == "ok",
                "Server was not healthy",
            )
        finally:
            client.close()
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=15)
        reader.join(20)
        proc.stdout.close()
        if path.is_socket():
            path.unlink()
    must(proc.returncode == 0 and not reader.is_alive(), "Unexpected server exit")
    return b"".join(lines)


def events(raw):
    plans = []
    messages = []
    for line in raw.splitlines():
        if not line.startswith(b"{"):
            continue
        event = json.loads(line)
        if event["type"] == "fit_memory_breakdown":
            must(event["data"]["unit"] == "MiB", "Unexpected unit")
            rows = event["data"]["rows"]
            must(
                [x["kind"] for x in rows] == ["device", "host"],
                "Expected one device and host",
            )
            plans.append(
                [
                    [row[k] for k in ("model", "context", "compute", "self")]
                    for row in rows
                ]
            )
        elif event["type"] == "log" and event["msg"].startswith(
            "common_moe_cache_fit:"
        ):
            messages.append(event["msg"].partition(":")[2].strip())
    return plans, messages


def measure(binary, args, env, tmp):
    result = subprocess.run(
        [binary, *args],
        env=env,
        cwd=tmp,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=90,
        check=True,
    )
    return result.stdout


def printed(binary, args, env, tmp):
    # The final JSONL event can race program exit in llama-fit-params. Its
    # synchronous three-column table is enough to check the component sizes.
    out = measure(binary, ["--fit-print", "on", *args], env, tmp)
    rows = []
    for line in out.decode().splitlines():
        cols = line.split()
        if len(cols) == 4 and cols[0] in ("Vulkan0", "Host"):
            rows.append([int(x) for x in cols[1:]])
    must(len(rows) == 2, "Missing llama-fit-params output")
    return rows


def breakdown(plan):
    result = []
    for row in plan["rows"]:
        parts = [row[x] for x in ("model", "context", "compute")]
        result.append([n // 2**20 for n in [*parts, sum(parts)]])
    return result


def compare(kit, binary, tmp, case, auto):
    tokens, kv, margin, cpu = case
    k, _, v = kv.partition("/")
    base = [
        "--offline",
        "--log-jsonl",
        "-dev",
        "Vulkan0",
        "-m",
        "sizing.gguf",
        "-ngl",
        "all",
        "-np",
        "1",
        "-c",
        str(tokens),
        "--fit",
        "off",
        "--fit-target",
        str(margin),
        "-fa",
        "on",
        "--no-repack",
        "-ctk",
        k,
        "-ctv",
        v or k,
        "-t",
        "2",
        "-tb",
        "2",
    ]
    if cpu:
        base.append("--cpu-moe")
    flags = [*base, "--moe-cache-fit"]
    env = auto.environment(tmp, 2)
    raw = measure(
        kit / "expert-plan",
        [
            "sizing.gguf",
            "Vulkan0",
            str(tokens),
            k,
            v or k,
            str(margin),
            "2",
            str(int(cpu)),
        ],
        env,
        tmp,
    )
    report = auto.parse(raw, tokens, cpu)
    must(report["software"], "Select only Mesa lavapipe with VK_ICD_FILENAMES")
    trials, logs = events(raw)
    before = breakdown(report["before"])
    after = breakdown(report["after"])
    must(trials and trials[0] == before, "Baseline differed")
    expected = [r[:3] for r in before]
    for args in (base, flags):
        must(
            printed(binary / "llama-fit-params", args, env, tmp) == expected,
            "Unexpected standalone plan",
        )
    live, observed = events(server(binary / "llama-server", flags, tmp, env))
    must(
        len(live) == len(trials) + 1 and live[:-1] == trials,
        "Different internal planner rows",
    )
    status = auto.status(observed, report["after"]["cache_bytes"])
    must(status == report["status"], "Different automatic result")
    equivalent = [x for x in logs if x.startswith("same as:")]
    must(
        equivalent == [x for x in observed if x.startswith("same as:")],
        "Different automatic settings",
    )
    if status == "picked":
        must(after == trials[-1], "Selected plan differed")
    else:
        must(after == before, "Settings changed without an automatic cache")
    return {
        "tokens": tokens,
        "kv": kv,
        "reserve_mib": margin,
        "cpu_moe": cpu,
        "status": status,
        "health": 200,
        "exit": 0,
        "trials_match": True,
        "standalone_matches_before_with_and_without_flag": True,
        "cache_bytes": report["after"]["cache_bytes"],
        "ubatch": report["after"]["ubatch"],
        "trial_rows_mib": trials,
        "after_mib": after,
        "server_final_mib": live[-1],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kit", type=Path)
    cli.add_argument("bin", type=Path)
    cli.add_argument("fixture", type=Path)
    args = cli.parse_args()
    kit = args.kit.resolve(strict=True)
    binary = args.bin.resolve(strict=True)
    sys.path.insert(0, str(kit))
    import auto

    must(auto.digest(args.fixture) == FIXTURE, "Wrong synthetic fixture")
    must(
        all(auto.digest(binary / n) == sha for n, sha in RELEASE.items()),
        "Use the official b13638 Vulkan x64 archive",
    )
    rows = []
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="expert-qa-") as root:
        work = Path(root)
        auto.prepare_runtime(binary, "Vulkan0", work)
        (work / "sizing.gguf").symlink_to(args.fixture.resolve())
        for case in CASES:
            rows.append(compare(kit, binary, work, case, auto))
            print(case, rows[-1]["status"], file=sys.stderr, flush=True)
    print(
        json.dumps(
            {
                "engine": "b13638",
                "fixture_sha256": FIXTURE,
                "native_sha256": auto.digest(kit / "expert-plan"),
                "driver": "Mesa lavapipe on CPU",
                "columns": ["model", "context", "compute", "self"],
                "row_order": ["device", "host"],
                "cases": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
