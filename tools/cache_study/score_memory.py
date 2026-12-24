"""Compare process peaks for two builds of llama-perplexity and a proposed streaming change."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import inputs
import kv_check
from mixed_results import MIB, REV, csv_bytes, one, require

CASES = (
    ("unsloth/SmolLM2-135M-Instruct-GGUF", (2048, 4096, 6400, 8192)),
    ("unsloth/Qwen3-0.6B-GGUF", (2048,)),
)
RUNTIME = json.loads((Path(__file__).with_name("large_inputs.json")).read_bytes())[
    "runtime"
]


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True)
        f.write("\n")


def launch(cli, runtime, model, n, folder, tmp):
    folder.mkdir()
    with tempfile.TemporaryDirectory(dir=tmp) as path:
        env = {
            "PATH": os.defpath,
            "HOME": path,
            "HF_HUB_OFFLINE": "1",
            "LC_ALL": "C",
            "OMP_NUM_THREADS": "2",
            "LD_LIBRARY_PATH": str(runtime),
            "GGML_BACKEND_PATH": str(runtime / "libggml-cpu-haswell.so"),
        }
        args = kv_check.arguments(model, inputs.CORPUS, n, 1, 2) + [
            "-ctk",
            "f16",
            "-ctv",
            "f16",
        ]
        with (folder / "score.log").open("xb") as log:
            proc = subprocess.run(
                [
                    "/usr/bin/time",
                    "-o",
                    folder / "peak-kib",
                    "-f",
                    "%M",
                    "prlimit",
                    "--as=5368709120",
                    "--cpu=600",
                    "--core=0",
                    "--",
                    cli,
                    *args,
                ],
                cwd=path,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=1500,
            )
        save(
            folder / "exit.json",
            dict(exit=proc.returncode, log_sha256=inputs.digest(folder / "score.log")),
        )
        proc.check_returncode()


def record(src, build, n, folder):
    raw = (folder / "score.log").read_bytes()
    receipt = json.loads((folder / "exit.json").read_bytes())
    require(
        receipt == dict(exit=0, log_sha256=hashlib.sha256(raw).hexdigest()),
        "Missing complete evaluator log",
    )
    log = raw.decode(errors="replace")
    check = kv_check.parse(log, "f16", "f16", n, 1, 2)
    require(
        one(r"llama_context: n_outputs_max\s*= (\d+)", log) == "512",
        "Unexpected output limit",
    )
    require("CPU_REPACK model buffer" in log, "Expected the repacking backend")
    vocab = int(one(r"print_info: n_vocab\s*= (\d+)", log))
    rss = int((folder / "peak-kib").read_text())
    require(rss > 0 and vocab > 0, "Invalid runtime sizes")
    require("saving all logits" not in log, "Use default scoring without a logits file")
    return dict(
        repo_id=src["repo"],
        revision=src["revision"],
        quant=build["quant"],
        file_sha256=build["files"][0]["sha256"],
        input_sha256=inputs.CORPUS_SHA,
        runtime_revision=REV,
        context_tokens=n,
        vocab=vocab,
        stock_copy_bytes=vocab * 4 * (n // 2),
        batch_output_bytes=vocab * 4 * 512,
        stock_capacity_bytes=vocab * 4 * n,
        kv_mib=check["kv_mib"],
        compute_mib=float(
            one(r"sched_reserve:\s+CPU compute buffer size =\s+([0-9.]+) MiB", log)
        ),
        score_peak_kib=rss,
        ppl=f"{check['ppl']:.4f}",
        predictions=n // 2 - 1,
    )


TOOLS = ("official", "original", "streaming")
ORDERS = {
    1: ("official", "streaming", "original"),
    2: ("original", "official", "streaming"),
    3: ("streaming", "original", "official"),
}
PROPOSAL = "ef35ec7d8e1d345a0e12b6d273c05fc4806d25bb"


def select_models():
    for name, windows in CASES:
        (src,) = [s for s in inputs.INDEX["sources"] if s["repo"] == name]
        (build,) = [b for b in src["variants"] if b["quant"] == inputs.BASE]
        yield src, build, windows


def fetch_inputs():
    """Fetch only the two Q4_K_M files and the WikiText-2 test split."""
    (inputs.STUDY / "models").mkdir(parents=True, exist_ok=True)
    if not inputs.CORPUS.exists():
        archive = inputs.fetch(
            inputs.TEST_URL,
            inputs.STUDY / "wikitext-2-raw-v1.zip",
            4721645,
            inputs.ZIP_SHA,
        )
        with zipfile.ZipFile(io.BytesIO(archive.read_bytes())) as files:
            text = files.read("wikitext-2-raw/wiki.test.raw")
        require(
            hashlib.sha256(text).hexdigest() == inputs.CORPUS_SHA, "Test file mismatch"
        )
        with inputs.CORPUS.open("xb") as f:
            f.write(text)
    require(inputs.digest(inputs.CORPUS) == inputs.CORPUS_SHA, "Unexpected corpus")
    for src, build, _ in select_models():
        model = inputs.weight(src, build, download=True)
        print(src["repo"], model.stat().st_size, "bytes verified")


def executables(runtime, build):
    for filename, digest in RUNTIME.items():
        require(
            inputs.digest(runtime / filename) == digest,
            "Use the b13638 Linux CPU release",
        )
    choices = {
        "official": runtime / "llama-perplexity",
        "original": build / "original",
        "streaming": build / "streaming",
    }
    digests = {name: inputs.digest(tool) for name, tool in choices.items()}
    require(len(set(digests.values())) == 3, "Expected three different programs")
    return choices, digests


def run(args):
    out = args.out.resolve()
    runtime = args.runtime.resolve()
    tools, digests = executables(runtime, args.build.resolve())
    require(inputs.digest(inputs.CORPUS) == inputs.CORPUS_SHA, "Unexpected corpus")
    if not args.check and not args.resume:
        out.mkdir()
        save(out / "programs.json", dict(round=args.round, binaries=digests))
    else:
        require(
            json.loads((out / "programs.json").read_bytes())
            == dict(round=args.round, binaries=digests),
            "Round or executable changed",
        )
    if not args.check:
        require(not (out / "comparison.csv").exists(), "Already complete, use --check")
    for tool in ORDERS[args.round]:
        run_dir = out / tool
        if not args.check and not run_dir.exists():
            run_dir.mkdir()
        for i, (src, build, windows) in enumerate(select_models()):
            model = inputs.weight(src, build, download=False)
            for n in windows:
                folder = run_dir / f"{i}-{n}"
                if folder.exists() and not args.check:
                    require(
                        args.resume, "Use --resume only after the previous run stops"
                    )
                if not args.check and not folder.exists():
                    require(
                        shutil.disk_usage(out).free
                        > args.reserve_gib * 2**30 + 64 * MIB,
                        "Insufficient disk space",
                    )
                    avail = int(
                        one(
                            r"MemAvailable:\s*(\d+) kB",
                            Path("/proc/meminfo").read_text(),
                        )
                    )
                    require(avail > 2300 * 1024, "Allow 2.3 GiB of available RAM")
                    launch(tools[tool], runtime, model, n, folder, args.tmp)
                row = record(src, build, n, folder)
                print(
                    tool,
                    src["repo"],
                    n,
                    "peak KiB",
                    row["score_peak_kib"],
                    "PPL",
                    row["ppl"],
                    flush=True,
                )
    rows = compare({name: out / name for name in TOOLS}, digests)
    data = csv_bytes(label_round(rows, args.round))
    if args.check:
        require(
            (out / "comparison.csv").read_bytes() == data, "Unexpected measurements"
        )
    else:
        with (out / "comparison.csv").open("xb") as f:
            f.write(data)
    print("Verified five three-way comparisons")


def label_round(rows, number):
    order = ORDERS[number]
    return [
        dict(repetition=number, program_order="/".join(order), **row) for row in rows
    ]


def compare(folders, digests):
    results = []
    for i, (src, build, windows) in enumerate(select_models()):
        for n in windows:
            peaks = {}
            rows = []
            for name in TOOLS:
                row = record(src, build, n, folders[name] / f"{i}-{n}")
                peaks[name + "_peak_kib"] = row.pop("score_peak_kib")
                rows.append(row)
            require(
                rows[0] == rows[1] == rows[2],
                "Different model, displayed PPL, cache or compute allocation",
            )
            results.append(
                dict(
                    **rows[0],
                    **peaks,
                    streaming_evaluator_revision=PROPOSAL,
                    **{name + "_sha256": digests[name] for name in TOOLS},
                )
            )
    return results


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--out", type=Path, help="New run directory, or completed directory for --check"
    )
    cli.add_argument("--build", type=Path, help="Directory from build-score-pair.sh")
    cli.add_argument("--runtime", type=Path, default=inputs.WORK / "official")
    cli.add_argument("--tmp", type=Path, default=Path("/dev/shm"))
    cli.add_argument("--reserve-gib", type=int, default=2)
    cli.add_argument(
        "--round",
        type=int,
        choices=tuple(ORDERS),
        default=1,
        help="Order of the three programs (default 1)",
    )
    action = cli.add_mutually_exclusive_group()
    action.add_argument(
        "--resume",
        action="store_true",
        help="Continue a stopped run between completed measurements",
    )
    action.add_argument(
        "--check",
        action="store_true",
        help="Verify prior logs and the comparison without inference",
    )
    action.add_argument(
        "--download",
        action="store_true",
        help="Download the test text and both missing GGUFs, then exit",
    )
    args = cli.parse_args()
    if args.download:
        if args.out or args.build or args.round != 1:
            cli.error("Use --download alone")
        if args.reserve_gib < 1:
            cli.error("Reserve at least 1 GiB")
        inputs.WORK.mkdir(exist_ok=True, parents=True)
        if shutil.disk_usage(inputs.WORK).free < (args.reserve_gib + 1) * 2**30:
            cli.error("Allow another GiB for these downloads")
        fetch_inputs()
        return
    if not args.out or not args.build or args.reserve_gib < 1:
        cli.error("Provide --out and --build and reserve at least 1 GiB")
    run(args)


if __name__ == "__main__":
    main()
