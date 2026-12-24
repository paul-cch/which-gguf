"""Load six complete Q4_K_M files and check both output limits at 6,400 tokens."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from inputs import BASE, WORK, pairs, weight
from loaded_cache import SETTINGS
from mixed_results import MIB, REV, csv_bytes, one, require

N = 6400


def read_cli(log, pair):
    k, _, v = pair.partition(":")
    v = v or k
    for field, want in (
        ("n_seq_max", 1),
        ("n_ctx", N),
        ("n_ctx_seq", N),
        ("n_batch", 512),
        ("n_ubatch", 128),
        ("flash_attn", "enabled"),
        ("n_outputs_max", 1),
        ("n_outputs_max_per_seq", 1),
    ):
        require(
            one(rf"llama_context: {field}\s+= (\S+)", log) == str(want),
            f"Different {field}",
        )
    require(
        "n_threads = 2 (n_threads_batch = 2)" in log
        and "CPU_REPACK model buffer size" in log,
        "Unexpected backend",
    )
    kv = re.findall(
        r"llama_kv_cache: size =[^\n]+?K \((\w+)\):[^\n]+?V \((\w+)\):", log
    )
    require(
        kv
        and all(row == (k, v) for row in kv)
        and len(kv) == log.count("llama_kv_cache: size ="),
        "Different cache format",
    )
    state = [
        float(s)
        for s in re.findall(
            r"CPU\s+(?:KV|rotation|RS) buffer size\s*=\s*([\d.]+) MiB", log
        )
    ]
    compute = float(one(r"CPU compute buffer size =\s+([\d.]+) MiB", log))
    require(
        "prompt eval time =" in log
        and re.search(r"\|\s+eval time =[^\n]+/\s+[1-9]\d* tokens", log),
        "No decoded tokens reported",
    )
    require("Exiting..." in log, "Incomplete generation")
    return state, compute


def launch(binary, model, pair, folder, tmp):
    k, _, v = pair.partition(":")
    cli = Path(binary).resolve()
    # Use an empty home for each launch and discard the response with the scratch directory.
    with tempfile.TemporaryDirectory(dir=tmp) as path:
        env = {
            "PATH": os.defpath,
            "HOME": path,
            "HF_HUB_OFFLINE": "1",
            "LC_ALL": "C",
            "OMP_NUM_THREADS": "2",
            "LD_LIBRARY_PATH": str(cli.parent),
            "GGML_BACKEND_PATH": str(cli.parent / "libggml-cpu-haswell.so"),
        }
        version = subprocess.run(
            [cli, "--version"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
            timeout=30,
        )
        require(
            f"build 13638, commit {REV[:9]}" in version.stdout, "Different CLI revision"
        )
        flags = [
            "--offline",
            "-m",
            model,
            "-ngl",
            "0",
            "-fa",
            "on",
            "-t",
            "2",
            "-tb",
            "2",
            "-c",
            str(N),
            "-b",
            "512",
            "-ub",
            "128",
            "-ctk",
            k,
            "-ctv",
            v or k,
            "--fit",
            "off",
            "-np",
            "1",
            "-st",
            "--simple-io",
            "-n",
            "2",
            "-p",
            "Reply yes.",
            "--verbosity",
            "4",
            "--log-colors",
            "off",
        ]
        with (folder / "cli.log").open("xb") as log:
            proc = subprocess.run(
                [
                    "/usr/bin/time",
                    "-o",
                    folder / "rss",
                    "-f",
                    "%M",
                    "prlimit",
                    "--as=4294967296",
                    "--cpu=240",
                    "--core=0",
                    "--",
                    cli,
                    *flags,
                ],
                env=env,
                cwd=path,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=600,
            )
        raw = (folder / "cli.log").read_bytes()
        (folder / "exit.json").write_text(
            json.dumps(
                dict(exit=proc.returncode, log_sha256=hashlib.sha256(raw).hexdigest())
            )
        )
        proc.check_returncode()


def plan(binary, model, pair, chat):
    output = subprocess.run(
        [
            "prlimit",
            "--as=4294967296",
            "--cpu=240",
            "--core=0",
            "--",
            binary,
            "--chat-load" if chat else "--load",
            model,
            str(N),
            pair,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env={"PATH": os.defpath, "OMP_NUM_THREADS": "1"},
        timeout=600,
        check=True,
    )
    require(not output.stderr, "Unexpected planner error")
    return output.stdout


def record(folder, source, build, pair):
    raw = (folder / "cli.log").read_bytes()
    require(
        json.loads((folder / "exit.json").read_bytes())
        == dict(exit=0, log_sha256=hashlib.sha256(raw).hexdigest()),
        "CLI log changed",
    )
    state, compute = read_cli(raw.decode(errors="replace"), pair)
    rss = int((folder / "rss").read_text())
    require(rss > 0, "Invalid RSS")
    numbers = []
    info = " ".join(
        str(build[k])
        for k in ("architecture", "context_limit", "parameters", "layers", "lazy_bytes")
    )
    for mode in ("batch", "chat"):
        head, line = (folder / (mode + ".txt")).read_text().splitlines()
        key, n, *values = line.split()
        require(
            head == info and key == pair and int(n) == N and len(values) == 4,
            "Unexpected planner result",
        )
        model, context, workspace, repack = map(int, values)
        require(
            model == build["model_bytes"]
            and repack == build["repacked_bytes"]
            and workspace > 0,
            "Model mismatch",
        )
        if numbers:
            require(numbers[0] == context, "Output limit changed the context state")
        numbers.extend((context, workspace))
    context, batch, _, chat = numbers
    k, _, v = pair.partition(":")
    return dict(
        repo_id=source["repo"],
        revision=source["revision"],
        quant=BASE,
        file_sha256=build["files"][0]["sha256"],
        context_tokens=N,
        key_type=k,
        value_type=v or k,
        model_bytes=build["model_bytes"],
        repacked_bytes=build["repacked_bytes"],
        context_bytes=context,
        compute_bytes=batch,
        chat_compute_bytes=chat,
        cli_revision=REV,
        cli_context_mib=round(sum(state), 2),
        cli_compute_mib=compute,
        cli_peak_kib=rss,
        context_match=int(abs(sum(state) - context / MIB) <= len(state) * 0.005001),
        compute_match=int(abs(compute - chat / MIB) <= 0.005001),
    )


def run(args):
    args.out = args.out.resolve()
    groups = pairs()
    require(len(groups) == 6, "Unexpected model count")
    results = []
    for i, (source, variants) in enumerate(groups):
        build = variants[BASE]
        if not args.verify:
            model = weight(source, build).absolute()
        for pair in SETTINGS:
            folder = args.out / (str(i) + "-" + pair.replace(":", "-"))
            if not args.verify:
                require(
                    shutil.disk_usage(args.out).free
                    > args.reserve_gib * 2**30 + 10 * MIB,
                    "Low disk space",
                )
                kb = int(
                    one(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())
                )
                require(
                    kb * 1024 > build["model_bytes"] + 768 * MIB, "Low available RAM"
                )
                folder.mkdir()
                for chat in (False, True):
                    text = plan(args.binary, model, pair, chat)
                    (folder / ("chat.txt" if chat else "batch.txt")).write_text(text)
                launch(args.cli, model, pair, folder, args.tmp)
            row = record(folder, source, build, pair)
            print(
                source["name"],
                pair,
                row["context_match"],
                row["compute_match"],
                row["cli_peak_kib"],
                flush=True,
            )
            results.append(row)
    path = args.out / "loaded.csv"
    if not args.verify:
        with path.open("xb") as stream:
            stream.write(csv_bytes(results))
    require(path.read_bytes() == csv_bytes(results), "Changed CSV")
    print(
        "Runs",
        len(results),
        "context matches",
        sum(r["context_match"] for r in results),
        "compute matches",
        sum(r["compute_match"] for r in results),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--binary", type=Path, default=WORK / "planner")
    cli.add_argument("--cli", type=Path, default=WORK / "official" / "llama-cli")
    cli.add_argument("--tmp", type=Path, default=Path(tempfile.gettempdir()))
    cli.add_argument("--reserve-gib", type=int, default=1)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    require(args.reserve_gib >= 1, "Invalid disk reserve")
    os.umask(0o077)
    if not args.verify:
        args.out.mkdir()
    run(args)
