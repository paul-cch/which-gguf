"""Estimate Qwen4 UD-IQ2_XXS with four lookup tables using local llama-fit-params."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess as sp
import sys
import tempfile
import zipfile
from pathlib import Path

TEMPLATE_SHA = "8a47123e3494a1e5f4fb9cb017978e6ee2f3c9b6f4fc1d4b043c91cbf5578ff0"
TABLES = ("IQ4_NL", "PTQ1_0", "Q2_0-opt", "Q1_0")
MAX_CONTEXT = 1048576


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_bundle():
    # The source version uses the same files as the single-file release.
    here = Path(__file__).parent

    def resource(name):
        if here.is_dir():
            return (here / name).read_bytes()
        with zipfile.ZipFile(here) as archive:
            require(archive.getinfo(name).file_size <= 100_000, "Oversize resource")
            return archive.read(name)

    refs = json.loads(resource("ple-files.json"))
    blob = resource("ple-first.template")
    require(
        refs["schema"] == 1 and set(refs["tables"]) == set(TABLES), "Wrong manifest"
    )
    require(len(blob) == 76864 and sha(blob) == TEMPLATE_SHA, "Wrong sizing template")
    tables = {}
    for key in TABLES:
        header = resource(key + ".header")
        row = refs["tables"][key]
        require(
            len(header) == 192
            and sha(header) == row["header_sha256"]
            and row["bytes"] == 192 + row["row_bytes"] * 160003584,
            "Wrong table header",
        )
        tables[key] = header
    return refs, blob, tables


def sparse(path, header, size):
    """Refuse a filesystem that fills holes. Only call this for a fit estimate."""
    require(path.parent.is_dir() and len(header) < size <= 12_000_000_000, "Bad size")
    with path.open("xb") as out:
        out.write(header)
        out.flush()
        out.truncate(32 * 2**20)
        require(
            os.fstat(out.fileno()).st_blocks * 512 < len(header) + 2**20,
            "This filesystem does not support sparse files",
        )
        out.truncate(size)
    require(
        path.stat().st_blocks * 512 < len(header) + 2**20, "Unexpected disk allocation"
    )


def version(exe):
    exe = shutil.which(os.fspath(exe))
    require(
        exe and Path(exe).name == "llama-fit-params",
        "Install llama-fit-params or pass --fit PATH",
    )
    exe = Path(exe).absolute()
    result = sp.run([exe, "--version"], capture_output=True, timeout=30, check=True)
    found = re.search(
        rb"build (\d+), commit ([a-f0-9]+)", result.stdout + result.stderr
    )
    require(found, "Unrecognized llama.cpp version")
    return exe, int(found[1]), found[2].decode("ascii")


def arguments(device, context, kv, lazy, layers, cpu_moe=False, host_kv=False):
    require(
        256 <= context <= MAX_CONTEXT and context % 256 == 0,
        "Context must be a multiple of 256 from 256 to 1048576",
    )
    require(
        kv in ("f16", "q8_0", "q4_0") and lazy in ("auto", "on", "off"),
        "Unsupported cache or lazy mode",
    )
    require(
        layers == "all" or (layers.isdecimal() and 0 <= int(layers) <= 42),
        "Use 0–42 or all for GPU layers",
    )
    cpu = device == "cpu"
    require(
        cpu or re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_.-]*\d+", device),
        "Use cpu or an ID from llama-fit-params --list-devices",
    )
    require(not (cpu and cpu_moe), "Use --cpu-moe with a GPU")
    require(not (cpu and layers not in ("0", "all")), "Select a GPU to move layers")
    return [
        "--offline",
        "--fit-print",
        "on",
        "--fit",
        "off",
        "--no-repack",
        "--device",
        "none" if cpu else device,
        "-ngl",
        "0" if cpu else layers,
        "-fa",
        "on",
        "-b",
        "512",
        "-ub",
        "128",
        "-t",
        "4",
        "-tb",
        "4",
        "--lazy-mode",
        lazy,
        "-c",
        str(context),
        "-ctk",
        kv,
        "-ctv",
        kv,
        *(["--cpu-moe"] if cpu_moe else []),
        *(["--no-kv-offload"] if host_kv else []),
    ]


def parse(text, device):
    rows = {}
    for line in text.splitlines():
        bits = line.split()
        require(
            len(bits) == 4
            and bits[0] not in rows
            and all(re.fullmatch(r"[0-9]{1,9}", n) for n in bits[1:]),
            "Unexpected plan",
        )
        rows[bits[0]] = dict(
            zip(("weights", "context", "compute"), map(int, bits[1:]), strict=True)
        )
    require(
        set(rows) == ({"Host"} if device == "cpu" else {device, "Host"}),
        "Unexpected devices. Check --list-devices and your llama.cpp build.",
    )
    require(
        sum(v["weights"] for v in rows.values()) > 10000
        and sum(v["context"] for v in rows.values()) > 0
        and sum(v["compute"] for v in rows.values()) > 0,
        "Empty estimate",
    )
    return rows


def estimate(
    exe, first, table, device, context, kv, lazy, layers, cpu_moe=False, host_kv=False
):
    flags = arguments(device, context, kv, lazy, layers, cpu_moe, host_kv)
    result = sp.run(
        [exe, *flags, "-m", first, "--ple", table],
        capture_output=True,
        text=True,
        timeout=75,
        check=False,
        stdin=sp.DEVNULL,
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "LC_ALL": "C",
            "GGML_NO_BACKTRACE": "1",
        },
    )
    if result.returncode:
        if (
            "cannot run the operation (SET_ROWS)" in result.stderr
            and "cache_" in result.stderr
            and not host_kv
        ):
            raise ValueError(
                f"{device} rejected the cache at {context} tokens. Try --no-kv-offload or a shorter context."
            )
        lines = result.stderr.strip().splitlines()
        reason = next(
            (
                line
                for line in lines
                if re.search(
                    r"error|failed|cannot |not supported|invalid ", line, re.IGNORECASE
                )
            ),
            " ".join(lines[-2:]),
        )[:350]
        raise ValueError(f"llama-fit-params failed ({result.returncode}) {reason}")
    return parse(result.stdout, device)


def plan(args):
    refs, header, tables = read_bundle()
    exe, build, commit = version(args.fit)
    flags = arguments(
        args.device,
        args.context,
        args.kv,
        args.lazy,
        args.layers,
        args.cpu_moe,
        args.no_kv_offload,
    )
    first = refs["first"]
    rows = []
    with tempfile.TemporaryDirectory(prefix="qwen4-ple-") as tmp:
        folder = Path(tmp)
        model = folder / Path(first["path"]).name
        sparse(model, header, len(header) + first["bytes"] - first["header_bytes"])
        for name in TABLES:
            item = refs["tables"][name]
            table = folder / Path(item["path"]).name
            sparse(table, tables[name], item["bytes"])
            sizes = estimate(
                exe,
                model,
                table,
                args.device,
                args.context,
                args.kv,
                args.lazy,
                args.layers,
                args.cpu_moe,
                args.no_kv_offload,
            )
            rows.append(
                {
                    "table": name,
                    "file_bytes": first["bytes"] + item["bytes"],
                    "mib": sizes,
                }
            )
            table.unlink()
    return {
        "schema": 1,
        "model": "Qwen4-35B-A3B UD-IQ2_XXS",
        "device": args.device,
        "template_sha256": sha(header),
        "build": build,
        "commit": commit,
        "args": flags,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fit", default="llama-fit-params", help="Path to llama-fit-params"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu or device ID such as MTL0, CUDA0 or Vulkan0",
    )
    parser.add_argument("--layers", default="all", help="GPU layers, 0 to 42 or all")
    parser.add_argument(
        "--cpu-moe", action="store_true", help="Keep expert matrices in system RAM"
    )
    parser.add_argument(
        "--no-kv-offload", action="store_true", help="Keep the KV cache in system RAM"
    )
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--kv", default="q8_0", choices=("f16", "q8_0", "q4_0"))
    parser.add_argument("--lazy", default="auto", choices=("auto", "on", "off"))
    parser.add_argument(
        "--json", action="store_true", help="Print all three memory columns per device"
    )
    args = parser.parse_args()
    if os.name != "posix" or sys.version_info < (3, 10):
        parser.error("Use Python 3.10+ on Linux or macOS with a sparse filesystem.")
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        result = plan(args)
    except (
        OSError,
        ValueError,
        sp.SubprocessError,
        KeyError,
        zipfile.BadZipFile,
    ) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(
        f"{result['model']}   b{result['build']}   {args.context} tokens   {args.kv} KV   lazy {args.lazy}"
    )
    print(
        f"{'Table':<11} {'Disk GiB':>10} {'Host MiB':>10}"
        + (f" {args.device + ' MiB':>12}" if args.device != "cpu" else "")
    )
    for entry in result["rows"]:
        mib = entry["mib"]
        print(
            f"{entry['table']:<11} {entry['file_bytes'] / 2**30:>10.2f} {sum(mib['Host'].values()):>10,}"
            + (
                f" {sum(mib[args.device].values()):>12,}"
                if args.device != "cpu"
                else ""
            )
        )
    if args.device.startswith("MTL"):
        print("On Apple silicon the Host and Metal allocations share one memory pool.")
    if args.no_kv_offload or args.cpu_moe:
        print(
            "Host options selected",
            " ".join(
                k for k in result["args"] if k in {"--no-kv-offload", "--cpu-moe"}
            ),
        )
    print(
        "Estimates include weights, cache and compute. File-backed pages may stay on disk."
    )
    print("Leave room for the OS and apps. Use --json to see separate allocations.")


if __name__ == "__main__":
    main()
