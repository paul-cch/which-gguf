"""Check and run the packed Neutrino-2 GGUF on a local Linux Vulkan device.

Powered by Neutrino, Fermion Research. Uses the programs in this package.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import lzma
import os
import platform
import re
import resource
import subprocess as sp
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIN = HERE / "bin"
sys.path.insert(0, str(HERE))
import which_gguf_device as planner

CREDIT = "Powered by Neutrino, Fermion Research"
MODEL = "Neutrino-2-Trellis.gguf"
MODEL_SHA = "5fcc2171c2c6ac803b92b3c230434cf41f069fe214894e3435fcc9ada38f795f"
SHAPE_SHA = "6a616b7c3a958fa580ca735bb668611283486e5c917369ea488c96d92bbe25fc"
SIZE = 5_230_688_960
PAYLOAD = SIZE - 12_023_168
# Test cases from the pinned test-backend-ops.cpp with Daniel Oliveira's patches.
EXPECTED = {
    "MUL_MAT_ID_TB": 32,
    "INKLING2_nf": 54,
    "INKLING2_nf_centroids": 54,
    "INKLING2_mix": 96,
    "INKLING2_situ": 12,
    "INKLING2_conv": 18,
    "INKLING2_gate": 12,
    "INKLING2_bias": 12,
    "INKLING2_ctrl_down": 24,
    "INKLING2_ctrl_gate": 24,
    "INKLING2_clip": 48,
    "INKLING2_unsort": 6,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(model):
    require(
        model.is_file() and model.stat().st_size == SIZE,
        f"Expected the {SIZE:,}-byte {MODEL}.",
    )
    digest = hashlib.sha256()
    with model.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
    require(
        digest.hexdigest() == MODEL_SHA,
        "GGUF checksum failed. Check the original file.",
    )


def report(raw, device):
    """The test binary can exit successfully with skipped cases, or even zero cases."""
    rows = csv.DictReader(io.StringIO(raw, newline=""), strict=True)
    require(
        rows.fieldnames
        == [
            "backend_name",
            "op_name",
            "op_params",
            "test_mode",
            "supported",
            "error_message",
            "backend_reg_name",
        ],
        "Could not read the Vulkan tests. Check the driver and device name.",
    )
    counts = collections.Counter()
    seen = set()
    groups = {op: {"passed": 0, "unsupported": 0, "failed": 0} for op in EXPECTED}
    for row in rows:
        op = row["op_name"]
        key = (op, row["op_params"])
        require(
            None not in row
            and None not in row.values()
            and (
                row["backend_name"] == device
                or (
                    row["supported"] == "0"
                    and set(row["backend_name"].split(", ")) == {device}
                )
            )
            and op in groups
            and row["op_params"]
            and key not in seen
            and row["test_mode"] == "test"
            and row["supported"] in ("0", "1"),
            "Unexpected or repeated backend case. Check the extracted package.",
        )
        seen.add(key)
        counts[op] += 1
        if row["supported"] == "0":
            # The pinned tester names each unsupported tensor, including duplicate device names.
            require(
                row["error_message"] == "not supported", "Malformed unsupported case."
            )
            status = "unsupported"
        elif row["error_message"]:
            status = "failed"
        else:
            status = "passed"
        groups[op][status] += 1
    require(
        counts == EXPECTED,
        "Missing tests. Use --list-devices and check the Vulkan driver.",
    )
    return groups


def compare(device):
    test = sp.run(
        [
            BIN / "test-backend-ops",
            "test",
            "-b",
            device,
            "-o",
            "MUL_MAT_ID_TB,INKLING2_.*",
            "--output",
            "csv",
            "-j",
            "1",
        ],
        stdin=sp.DEVNULL,
        capture_output=True,
        check=False,
        timeout=600,
        cwd=BIN,
    )
    if test.returncode and not test.stdout:
        raise ValueError(
            "The Vulkan test stopped. Check --list-devices and your driver."
        )
    rows = report(test.stdout.decode(), device)
    totals = {
        k: sum(t[k] for t in rows.values()) for k in ("passed", "unsupported", "failed")
    }
    ok = not test.returncode and totals["passed"] == sum(EXPECTED.values())
    return dict(credit=CREDIT, device=device, all_passed=ok, cases=rows, **totals)


def display(result):
    print("Neutrino-2 backend tests on", result["device"])
    for op, row in result["cases"].items():
        print(
            f"{op:<22} {row['passed']:3d} passed  {row['unsupported']:3d} unsupported  {row['failed']:3d} failed"
        )
    if result["all_passed"]:
        print("All synthetic comparisons with the CPU passed. Check memory with --fit.")
    else:
        print(
            "Incomplete Vulkan support or failed tests. Check the driver before downloading."
        )
        if result["cases"]["MUL_MAT_ID_TB"]["unsupported"]:
            print(
                "Packed experts need accelerated integer dot products. They may fall back to the CPU."
            )


def fit(args):
    with tempfile.TemporaryDirectory(prefix="neutrino-plan-") as work:
        path = Path(work) / "sizing.gguf"
        header = lzma.decompress((HERE / "shape.xz").read_bytes(), memlimit=32 * 2**20)
        require(
            len(header) == 2_979_008
            and hashlib.sha256(header).hexdigest() == SHAPE_SHA,
            "Check the sizing template.",
        )
        planner.sparse(path, header, PAYLOAD)
        runs = []
        for layers in args.gpu_layers:
            try:
                run = planner.probe(
                    BIN / "llama-fit-params", path, args, layers, no_repack=True
                )
            except ValueError as exc:
                hint = "Try a smaller context."
                if args.device != "none":
                    hint = "Check --list-devices and try a smaller context."
                    if not args.no_kv_offload:
                        hint += " To keep the cache on CPU, add --no-kv-offload."
                raise ValueError(
                    f"No usable plan at -ngl {layers} and {args.context:,} positions. {hint}"
                ) from exc
            if args.device != "none" and layers != "0":
                require(
                    any(
                        row["kind"] == "device"
                        and row["name"] == args.device
                        and row["model"]
                        for row in run["rows"]
                    ),
                    f"No model allocation on {args.device} at -ngl {layers}. Check --list-devices.",
                )
            runs.append(run)
    return {
        "schema": "which-gguf-device/1",
        "credit": CREDIT,
        "model_sha256": MODEL_SHA,
        "device": args.device,
        "context_tokens": args.context,
        "kv_type": args.kv,
        "cpu_moe": False,
        "no_repack": True,
        "kv_offload": not args.no_kv_offload,
        "unit": "MiB",
        "source": "template",
        "runs": runs,
    }


def show_plan(plan):
    print(
        f"Planned MiB for {plan['context_tokens']:,} positions, {plan['kv_type'].upper()} cache"
    )
    print(
        f"{'-ngl':>4}  {'Buffer':<18} {'Weights':>8} {'Context':>8} {'Compute':>8} {'Total':>8}"
    )
    for run in plan["runs"]:
        for row in run["rows"]:
            print(
                f"{run['gpu_layers']:>4}  {row['name']:<18} {row['model']:>8} {row['context']:>8} {row['compute']:>8} {row['self']:>8}"
            )
    if plan["device"] != "none":
        for run in plan["runs"]:
            if run["gpu_layers"] == "all":
                host = sum(
                    row["model"] for row in run["rows"] if row["kind"] != "device"
                )
                print(
                    f"With all layers requested, {host:,} MiB of weights remain outside the device."
                )
    print(
        "Include all rows for shared memory. Leave room for the driver, other apps and the OS."
    )
    print(
        "These are estimates. Check actual operation support separately with --check."
    )


def command(args):
    tool = "llama-server" if args.server else "llama-cli"
    key, _, value = args.kv.partition("/")
    cmd = [
        BIN / tool,
        "--offline",
        "-m",
        args.model.resolve(),
        "--fit",
        "off",
        "-ngl",
        args.gpu_layers[0],
        "--device",
        args.device,
        "--no-warmup",
        "--no-repack",
        "--load-mode",
        "mmap",
        "-np",
        "1",
        "-c",
        str(args.context),
        "-b",
        "512",
        "-ub",
        "128",
        "-fa",
        "on",
        "-ctk",
        key,
        "-ctv",
        value or key,
        "-t",
        str(args.threads),
        "-tb",
        str(args.threads),
        "--reasoning",
        "off",
        "--chat-template-kwargs",
        '{"add_generation_prompt":false}',
    ]
    if args.no_kv_offload:
        cmd.append("--no-kv-offload")
    if args.server:
        return [
            *cmd,
            "--host",
            "127.0.0.1",
            "--port",
            "8080",
            "--cache-ram",
            "0",
            "--no-webui",
        ]
    cmd.extend(["-n", str(args.limit)])
    if args.question:
        cmd.extend(
            [
                "--simple-io",
                "--single-turn",
                "--temp",
                "0",
                "--seed",
                "42",
                "-p",
                args.question,
            ]
        )
    return cmd


def parse(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--list-devices", action="store_true", help="show local devices")
    mode.add_argument(
        "--check",
        action="store_true",
        help=f"compare {sum(EXPECTED.values())} Vulkan cases with CPU, no weights",
    )
    mode.add_argument(
        "--fit", action="store_true", help="plan RAM and VRAM, no weights"
    )
    mode.add_argument(
        "--verify", action="store_true", help="check the model digest only"
    )
    mode.add_argument(
        "--server", action="store_true", help="serve the API on loopback port 8080"
    )
    mode.add_argument("--version", action="store_true")
    cli.add_argument(
        "question", nargs="?", help="single prompt, or omit for interactive chat"
    )
    cli.add_argument(
        "--device",
        default="Vulkan0",
        help="Vulkan number, e.g. Vulkan1, or none for CPU",
    )
    cli.add_argument(
        "-c",
        "--context",
        type=planner.context,
        default=8192,
        help="512 to 128K positions",
    )
    cli.add_argument(
        "-ngl",
        "--gpu-layers",
        type=planner.layers,
        help="0 to 48 or all, default all on Vulkan. With --fit, compare 0,32,40,all",
    )
    cli.add_argument("--model", default=os.environ.get("MODEL", MODEL), type=Path)
    cli.add_argument(
        "--json", action="store_true", help="print a local summary for --check or --fit"
    )
    cli.add_argument(
        "--limit", type=int, default=128, help="chat reply cap, default 128"
    )
    cli.add_argument("--threads", type=int, default=2, help="CPU threads, default 2")
    types = ("f16", "q8_0", "q4_0")
    cli.add_argument(
        "--kv",
        default="f16",
        choices=[*types, *(f"{k}/{v}" for k in types for v in types if k != v)],
        help="cache precision for both, or key/value. Default f16",
    )
    cli.add_argument(
        "--no-kv-offload", action="store_true", help="keep the KV cache in system RAM"
    )
    cli.set_defaults(cpu_moe=False)
    a = cli.parse_args(argv)
    if a.question is not None and (
        not a.question.strip()
        or any((a.list_devices, a.check, a.fit, a.verify, a.server, a.version))
    ):
        cli.error("Pass either a question or a mode.")
    if a.json and not (a.check or a.fit):
        cli.error("Use --json with --check or --fit.")
    if not re.fullmatch(r"Vulkan(?:0|[1-9][0-9]?)|none", a.device):
        cli.error("Use a device from --list-devices, for example Vulkan0.")
    if a.check and a.device == "none":
        cli.error("--check compares a Vulkan device with CPU. Select a Vulkan device.")
    if a.gpu_layers is None:
        a.gpu_layers = ["0" if a.device == "none" else "all"]
    if any(n != "all" and int(n) > 48 for n in a.gpu_layers) or (
        a.device == "none" and a.gpu_layers != ["0"]
    ):
        cli.error("Use 0 to 48 or all. CPU-only runs use 0.")
    if not a.fit and len(a.gpu_layers) != 1:
        cli.error("Use a single layer setting for chat. Compare several with --fit.")
    if not 1 <= a.threads <= 128 or a.context > 131072 or not 1 <= a.limit < a.context:
        cli.error(
            "Use 1 to 128 threads, at most 128K positions and a reply limit below context."
        )
    return a


def main():
    args = parse()
    print(CREDIT, file=sys.stderr)
    require(
        platform.system() == "Linux" and platform.machine() == "x86_64",
        "Use Linux x86-64.",
    )
    flags = next(
        (
            line.split()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("flags")
        ),
        [],
    )
    require(
        all(x in flags for x in ("sse4_2", "avx", "avx2", "fma", "f16c")),
        "This build needs AVX2, FMA, F16C and SSE4.2.",
    )
    for name in list(os.environ):
        if name.startswith(
            ("LLAMA_ARG_", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GGML_BACKEND_PATH")
        ):
            del os.environ[name]
    # Prefer the verified llama.cpp libraries even inside a virtual environment.
    # Retain external search paths for Vulkan loaders and vendor drivers.
    search = os.environ.get("LD_LIBRARY_PATH")
    os.environ["LD_LIBRARY_PATH"] = str(BIN) + (os.pathsep + search if search else "")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS=str(args.threads),
        OMP_WAIT_POLICY="PASSIVE",
    )
    # A rejected allocation on some drivers aborts the planner. Avoid large core files.
    resource.setrlimit(
        resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1])
    )
    if args.check:
        result = compare(args.device)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            display(result)
        return 0 if result["all_passed"] else 1
    if args.fit:
        plan = fit(args)
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            show_plan(plan)
        return 0
    if args.list_devices or args.version:
        cmd = [
            BIN / "llama-cli",
            "--list-devices" if args.list_devices else "--version",
        ]
    else:
        verify(args.model)
        if args.verify:
            print("Verified", MODEL_SHA, MODEL)
            return 0
        if args.device != "none":
            plan = fit(args)
            rows = plan["runs"][0]["rows"]
            host = sum(r["model"] for r in rows if r["kind"] != "device")
            device = sum(r["model"] for r in rows if r["kind"] == "device")
            print(
                f"The plan places {device:,} MiB of weights on {args.device} and {host:,} MiB on the host.",
                file=sys.stderr,
            )
            if args.gpu_layers == ["all"] and host > device:
                print(
                    "Most weights stayed on CPU. Run --check to see unsupported operations.",
                    file=sys.stderr,
                )
        cmd = command(args)
    os.chdir(BIN)
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, csv.Error, lzma.LZMAError, sp.SubprocessError) as exc:
        print("Neutrino-2:", exc, file=sys.stderr)
        sys.exit(2)
