#!/usr/bin/env python3
"""Plan RAM and VRAM on your llama.cpp backend before downloading a full model."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen

PACK = "gguf-templates.tar.xz"
SHA256 = "7eb29190219f2be2aa27cfb6976ec1dc8e5278cc007bda00060ea804d9fe1799"
URL = f"https://huggingface.co/datasets/paulccg/which-gguf/resolve/v1.3.0/geometry/{PACK}"
MIB = 1024**2
BINARY = "llama-fit-params"
USAGE = "Install a recent llama.cpp with llama-fit-params and --log-jsonl support (tested with b13638)."


def verify(raw):
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Template archive checksum mismatch. Use a matching release.")
    return raw


def bundle(offline):
    here = Path(__file__).resolve().parent
    if here.suffix == ".pyz" and here.is_file():
        with zipfile.ZipFile(here) as app:
            return verify(app.read(PACK))
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "which-gguf"
    cached = cache / f"{SHA256}.tar.xz"
    for path in (here / "data" / PACK, here / PACK, cached):
        if path.is_file():
            return verify(path.read_bytes())
    if offline:
        raise ValueError("Templates are missing. Use the offline .pyz or run once online.")
    print("Downloading the public sizing templates from Hugging Face…", file=sys.stderr)
    with urlopen(URL, timeout=40) as response:
        raw = verify(response.read(32 * MIB))
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as out:
        out.write(raw)
    Path(out.name).replace(cached)
    return raw


def select(raw, repo, quant):
    # Read individual members into memory. Archive paths are never used as local filenames.
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as pack:
        first = pack.next()
        if first is None or first.name != "manifest.json" or not first.isfile():
            raise ValueError("Missing template index")
        index = json.load(pack.extractfile(first))
        options = [b for b in index["builds"] if b["repo"].casefold() == repo.casefold()]
        if not options:
            raise ValueError("Repository missing from the snapshot. Use the exact owner/repo or --file.")
        item = next((b for b in options if b["quant"] == quant.upper()), None)
        if item is None:
            raise ValueError("Choose --quant from " + ", ".join(b["quant"] for b in options))
        wanted = {p["template"] for p in item["parts"]}
        data = {}
        for member in pack:
            key = member.name.removeprefix("templates/")
            if key not in wanted:
                continue
            if not member.isfile() or not 24 <= member.size <= 4 * MIB:
                raise ValueError("Invalid sizing template")
            prefix = pack.extractfile(member).read()
            if hashlib.sha256(prefix).hexdigest() != key or prefix[:4] != b"GGUF":
                raise ValueError("Invalid sizing template digest")
            data[key] = prefix
            if len(data) == len(wanted):
                return item, data
    raise ValueError("Incomplete set of sizing templates")


def sparse(path, prefix, payload):
    if not 0 <= payload < 2**40:
        raise ValueError("Unexpected tensor size")
    # Check the actual temporary filesystem before requesting a large logical length.
    path.touch(exist_ok=False)
    if os.name == "nt":
        fsutil = Path(os.environ["SystemRoot"]) / "System32/fsutil.exe"
        subprocess.run(
            [fsutil, "sparse", "setflag", path], timeout=15, check=True, capture_output=True,
        )
        if not path.stat().st_file_attributes & stat.FILE_ATTRIBUTE_SPARSE_FILE:
            raise ValueError("This drive does not support sparse files.")
    else:
        with path.open("r+b") as f:
            f.truncate(8 * MIB)
        if getattr(path.stat(), "st_blocks", 2**20) * 512 >= MIB:
            raise ValueError("Choose a sparse temporary filesystem (TMPDIR) or use --file.")
    with path.open("r+b") as f:
        f.write(prefix)
        f.truncate(len(prefix) + payload)


def prepare(directory, build, data):
    parts = build["parts"]
    files = []
    for i, part in enumerate(parts, 1):
        suffix = f"-{i:05d}-of-{len(parts):05d}" if len(parts) > 1 else ""
        path = directory / ("sizing" + suffix + ".gguf")
        sparse(path, data[part["template"]], part["payload_bytes"])
        files.append(path)
    return files[0]


def layers(text):
    if ".." in text:
        if re.fullmatch(r"(?:0|[1-9][0-9]{0,2})\.\.(?:0|[1-9][0-9]{0,2})", text):
            first, last = map(int, text.split(".."))
            if 0 <= last - first <= 128:
                return [str(n) for n in range(first, last + 1)]
        raise argparse.ArgumentTypeError("Use an inclusive range of up to 129 settings, e.g. 0..45.")
    parts = text.lower().split(",")
    if len(parts) > 32 or any(not re.fullmatch(r"all|0|[1-9][0-9]{0,2}", n) for n in parts):
        raise argparse.ArgumentTypeError("Give up to 32 layer counts, for example 0,8,16,all")
    return list(dict.fromkeys(parts))


def cache_sizes(text):
    parts = text.split(",")
    if len(parts) > 32 or any(
        not re.fullmatch(r"0|[1-9][0-9]{0,5}", n) or int(n) > 131072 for n in parts
    ):
        raise argparse.ArgumentTypeError("Give up to 32 cache sizes in MiB from 0 to 131072, e.g. 0,2048,4096")
    return list(dict.fromkeys(map(int, parts)))


def expert_counts(text):
    """Bound the number of local planner invocations, including a full Qwen4 sweep."""
    integer = r"(?:0|[1-9][0-9]{0,2})"
    if re.fullmatch(integer + r"\.\." + integer, text):
        first, last = map(int, text.split(".."))
        if 0 <= first <= last <= 128:
            return list(range(first, last + 1))
    else:
        parts = text.split(",")
        if len(parts) <= 129 and all(re.fullmatch(integer, x) and int(x) <= 128 for x in parts):
            return list(dict.fromkeys(map(int, parts)))
    raise argparse.ArgumentTypeError("Use expert layer counts from 0 to 128, e.g. 0,14,16,18 or 0..40.")


def expert_end(data):
    # -ncmoe operates on tensor numbers, not on the number of logical passes
    # through a loop. The checksummed templates exclude the tokenizer text.
    pattern = re.compile(rb"blk\.(\d{1,3})\.ffn_(?:up|down|gate|gate_up)_(?:ch|)exps")
    return max((int(i) + 1 for prefix in data.values() for i in pattern.findall(prefix)), default=0)


def has_experts(data):
    return expert_end(data) > 0


def context(text):
    suffix = text[-1:].lower()
    scale = {"k": 1024, "m": 1024**2}.get(suffix, 1)
    n = int(text[:-1] if scale > 1 else text) * scale
    if n < 512 or n > 1048576 or n % 256:
        raise argparse.ArgumentTypeError("Use 512 to 1M tokens in multiples of 256.")
    return n


def buffer_label(kind, name, number):
    if kind == "host":
        return "Host"
    if kind == "device":
        pattern = r"(?:CUDA|Vulkan|ROCm|Metal|MTL|OpenCL|CANN|HIP|SYCL|MUSA|BLAS|WebGPU)[0-9]{0,3}"
        return name if re.fullmatch(pattern, name, re.IGNORECASE) else f"Device {number}"
    known = {"CPU_REPACK", "CPU_AMX", "AMX", "CPU_Mapped", "CPU_HBM", "CPU", "Vulkan_Host", "CUDA_Host"}
    return name if name in known else f"Extra {number}"


def parse_report(stdout):
    # On Linux b13638 we also saw the logger repeat the final event.
    # Only collapse adjacent identical copies with a complete matching print.
    lines = stdout.splitlines()
    repeated = (len(lines) >= 3 and lines[-1] == lines[-2]
                and lines[-1].startswith(b'{"type":"fit_memory_breakdown",'))
    if repeated:
        lines.pop()
    events = []
    for line in lines:
        if b"fit_memory_breakdown" not in line:
            continue
        # The logger writes JSON in one call. The main thread prints each
        # column separately, so a valid event can follow a partial device row.
        line = re.sub(rb'^[a-zA-Z0-9_.-]+ (?:\d+ ){0,3}(?=\{"type":"fit_memory_breakdown",)', b"", line)
        if line.startswith(b"{"):
            event = json.loads(line)
            if event.get("type") == "fit_memory_breakdown":
                events.append(event["data"])
    if len(events) != 1 or events[0].get("unit") != "MiB":
        raise ValueError("No unambiguous fit_memory_breakdown event. " + USAGE)
    result = []
    for source in events[0]["rows"]:
        kind = source["kind"]
        if kind not in {"device", "host", "buffer_type"}:
            raise ValueError("Unsupported memory row")
        # No model path, free-memory reading, device description or raw diagnostic leaves this function.
        name = buffer_label(kind, source["name"], len(result) + 1)
        row = {k: source[k] for k in ("model", "context", "compute", "self")}
        if any(type(n) is not int or not 0 <= n < 2**30 for n in row.values()):
            raise ValueError("Invalid MiB count")
        diff = row["self"] - sum(row[k] for k in ("model", "context", "compute"))
        if not 0 <= diff <= 2:
            raise ValueError("Inconsistent memory totals")
        result.append({"kind": kind, "name": name, **row})
    if len(result) > 64 or sum(r["kind"] == "host" for r in result) != 1:
        raise ValueError("Expected one host row")
    if repeated:
        check_printed(stdout, result)
    return result


def check_flushed(summary, complete, rows, context_tokens, ngl):
    """Only accept a flushed fit if no layer, context or printed allocation changed."""
    expected = -2 if ngl == "all" else int(ngl)
    fitted = re.findall(rb"(?m)^-c (\d+) -ngl (-?\d+)(?: |$)", complete)
    if len(fitted) != 1 or tuple(map(int, fitted[0])) != (context_tokens, expected):
        raise ValueError("The fitter changed the requested settings. Cannot verify this memory plan.")
    check_printed(summary, rows)


def check_printed(summary, rows):
    """Match every plain device and Host row while retaining the extra JSON buffers."""
    printed = re.findall(rb"(?m)^(\S+) (\d+) (\d+) (\d+) *$", summary)
    reported = [r for r in rows if r["kind"] != "buffer_type"]
    if not printed or len(printed) != len(reported):
        raise ValueError("The fitter returned a different set of buffers.")
    for i, ((name, *values), row) in enumerate(zip(printed, reported, strict=True), 1):
        category = "host" if name == b"Host" else "device"
        if (category != row["kind"] or buffer_label(category, name.decode("ascii"), i) != row["name"]
                or list(map(int, values)) != [row[k] for k in ("model", "context", "compute")]):
            raise ValueError("The fitted and requested memory plans disagree.")


def probe(binary, model, args, ngl, expert_cache=None, *, n_cpu_moe=None, no_repack=False):
    key, _, value = args.kv.partition("/")
    cmd = [
        binary, "--offline", "--fit-print", "on", "--log-jsonl", "-m", str(model),
        "-ngl", ngl, "-c", str(args.context), "-ctk", key, "-ctv", value or key,
        "-fa", "on", "-b", "512", "-ub", "128", "-t", "2",
    ]
    if args.device:
        cmd.extend(["-dev", args.device])
    if n_cpu_moe is not None:
        if ngl != "all" or expert_cache is not None or args.cpu_moe:
            raise ValueError("Compare -ncmoe separately with -ngl all and the expert cache off.")
        cmd.extend(["--no-repack", "-ncmoe", str(n_cpu_moe)])
    elif expert_cache is not None:
        # Keep the host layout constant for the uncached reference too.
        # The expert cache cannot read back repacked CPU weights in b13638.
        cmd.extend(["--cpu-moe", "--no-repack", "--moe-cache-mib", str(expert_cache)])
    else:
        if args.cpu_moe:
            cmd.append("--cpu-moe")
        if no_repack:
            cmd.append("--no-repack")
    if args.no_kv_offload:
        cmd.append("--no-kv-offload")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LLAMA_ARG_", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))}
    env["HF_HUB_OFFLINE"] = "1"
    # b13638 queues its JSON event on a logging thread. A successful process
    # can exit after the final Host line but before that event reaches stdout.
    # Host alone can omit CPU_REPACK. Allow extra attempts only for the known
    # JSONL race on fast local plans and fail closed on missing or broken data.
    # The fitting path can reject a perfectly valid measurement when the
    # requested context exceeds available RAM. Give fast, successful local
    # measurements more chances to deliver JSON before falling back to fit.
    summary = None
    result = None
    retry_until = time.monotonic() + 2
    for attempt in range(33):
        if attempt >= 5 and (attempt == 32 or time.monotonic() >= retry_until):
            # The normal fitting path flushes the logger before printing its
            # arguments. Keep -c and -ngl fixed and verify every printed row.
            summary = result.stdout
            cmd = [*cmd, "--fit-target", "0"]
            cmd[cmd.index("--fit-print") + 1] = "off"
        result = subprocess.run(
            cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=False,
        )
        if result.returncode:
            flag = "" if n_cpu_moe is None else f" -ncmoe {n_cpu_moe}"
            message = f"{BINARY} failed for -ngl {ngl}{flag} (exit {result.returncode}). "
            # Keep raw paths and device descriptions out of the user's error.
            if re.search(rb"pre-allocated tensor \(cache_[kv]_l[0-9]+[^\n]{0,200}"
                         rb"cannot run the operation \(SET_ROWS\)", result.stderr):
                hint = "Try a shorter context or smaller KV cache."
                if not args.no_kv_offload and ngl != "0":
                    hint += " To keep the cache in system RAM, pass --no-kv-offload."
                raise ValueError(message + "The backend rejected a KV cache write. " + hint)
            raise ValueError(message + "Check device and cache support. " + USAGE)
        if (summary is not None or b"fit_memory_breakdown" in result.stdout
                or not re.search(rb"(?m)^Host \d+ \d+ \d+ *$", result.stdout)):
            break
        if attempt and not re.search(rb'(?m)^\{"type":"log",', result.stdout):
            break
    rows = parse_report(result.stdout)
    if summary is not None:
        check_flushed(summary, result.stdout, rows, args.context, ngl)
    run = {"gpu_layers": ngl, "rows": rows}
    if n_cpu_moe is not None:
        if not any(row["kind"] == "device" and row["self"] for row in rows):
            raise ValueError("An expert layer comparison needs an offload device. No device allocation was reported.")
        run["n_cpu_moe"] = n_cpu_moe
    if expert_cache is not None:
        if not any(row["kind"] == "device" and row["self"] for row in rows):
            raise ValueError("An expert cache needs an offload device. No device allocation was reported.")
        run["moe_cache_mib"] = expert_cache
    return run


def run(args):
    binary = shutil.which(args.binary)
    if not binary:
        raise ValueError(USAGE + " Put it on PATH or pass --binary.")
    if getattr(args, "pick", False):
        import which_gguf_pick as picker
        args.budget = picker.prepare(binary, args)
        args.device = args.budget.device
    else:
        args.budget = None
    scan = args.budget is not None and args.gpu_layers is None
    if args.gpu_layers is None:
        args.gpu_layers = ["all"]
    sizes = getattr(args, "moe_cache_mib", None)
    counts = getattr(args, "n_cpu_moe", None)
    if counts is not None:
        if sizes is not None or args.cpu_moe:
            raise ValueError("Use --n-cpu-moe without --cpu-moe or --moe-cache-mib.")
        if args.gpu_layers != ["all"] or (args.device or "").lower() == "none":
            raise ValueError("Use --n-cpu-moe with --gpu-layers all and an offload device.")
    if sizes is not None and (args.gpu_layers != ["all"] or (args.device or "").lower() == "none"):
        raise ValueError("Use --moe-cache-mib with --gpu-layers all and an offload device.")
    hub = getattr(args, "hub", None)
    if hub and args.offline:
        raise ValueError("A live --hub check needs network access. Remove --offline or use an indexed build.")
    out = {
        "schema": "which-gguf-device/1", "unit": "MiB", "context_tokens": args.context,
        "kv_type": args.kv, "cpu_moe": args.cpu_moe, "kv_offload": not args.no_kv_offload,
        "source": "local" if args.file else "template",
    }
    build = None
    experts = sizes is not None or counts is not None or bool(args.budget and args.cpu_moe)
    with tempfile.TemporaryDirectory(prefix="which-gguf-") as tmp:
        if args.file:
            model = args.file.absolute()
            if model.suffix.lower() != ".gguf" or not model.is_file():
                raise ValueError("Choose a local .gguf file or the first shard of a complete set.")
            if args.budget:
                n, limit = picker.slots(model)
                if args.context > limit:
                    raise ValueError("Context exceeds this model’s declared limit.")
            if experts:
                try:
                    from which_gguf_pick import local_experts
                except ImportError:
                    raise ValueError("Use the device .pyz or installed package to check local experts.") from None
                last = local_experts(model, expert_end)
        else:
            if hub:
                try:
                    from which_gguf_hub import load
                except ImportError:
                    raise ValueError("Use the device .pyz or installed package for live Hub checks.") from None
                build, data = load(hub)
                out.update(source="hub", files=build["parts"], architecture=build["architecture"])
            else:
                build, data = select(bundle(args.offline), args.repo, args.quant)
            if args.context > build["limit"]:
                raise ValueError("Context exceeds this model’s declared limit.")
            if experts:
                last = min(expert_end(data), build["layers"])
            out.update({k: build[k] for k in ("repo", "revision", "quant")})
            model = prepare(Path(tmp), build, data)
        if experts:
            if not last:
                raise ValueError("This build has no routed expert weights. Try --gpu-layers instead.")
            if counts is not None and max(counts) > last:
                raise ValueError(f"Choose at most {last} main layers for this build.")
        if counts is not None:
            out["no_repack"] = True
            out["runs"] = [probe(binary, model, args, "all", n_cpu_moe=n) for n in counts]
        elif sizes is None:
            no_repack = getattr(args, "no_repack", False)
            if no_repack:
                out["no_repack"] = True
            settings = args.gpu_layers
            if scan:
                if args.device == "none":
                    settings = ["0"]
                else:
                    if build:
                        n, _ = picker.slots(model)
                    if n > 127:
                        raise ValueError("For more than 127 slots, give the settings to test with --gpu-layers.")
                    # Check in descending order. Allocations can plateau or even
                    # shrink when more layers are requested. Never interpolate.
                    settings = ["all", *map(str, range(n, -1, -1))]
            out["runs"] = []
            for n in settings:
                item = probe(binary, model, args, n, no_repack=no_repack)
                out["runs"].append(item)
                if scan and not any(picker.allocation(item, args.budget)[1:]):
                    break
            if scan:
                out["runs"].reverse()
        else:
            out.update(cpu_moe=True, no_repack=True)
            out["runs"] = [probe(binary, model, args, "all", size) for size in sizes]
        if args.budget:
            out["selection"] = picker.select(out, args.budget, build)
    return out


def render(result):
    if result["source"] == "hub":
        files = result["files"]
        print(result["repo"] + "@" + result["revision"])
        print(files[0]["path"], "·", len(files), "file(s)")
        print(f"Read {sum(p['prefix_bytes'] for p in files):,} bytes of GGUF prefixes. "
              f"The full download is {sum(p['bytes'] for p in files):,} bytes.")
    print("llama.cpp planned buffers · MiB ·", result["context_tokens"], "tokens ·", result["kv_type"])
    sweep = "moe_cache_mib" in result["runs"][0]
    split = "n_cpu_moe" in result["runs"][0]
    if sweep:
        print("Expert cache requested in MiB · --cpu-moe --no-repack -ngl all")
        print("The context column includes expert cache allocations. Check for an increase over zero.")
    if split:
        print("First N layers with CPU experts · --no-repack -ngl all · expert cache off")
    elif result.get("no_repack") and not sweep:
        print("CPU weight repacking off · --no-repack")
    label = "Cache" if sweep else "-ncmoe" if split else "-ngl"
    print(f"{label:>6}  {'Buffer':<18} {'Weights':>9} {'Context':>9} {'Compute':>9} {'Total':>9}")
    for run in result["runs"]:
        setting = run["moe_cache_mib"] if sweep else run["n_cpu_moe"] if split else run["gpu_layers"]
        for r in run["rows"]:
            print(f"{setting:>6}  {r['name']:<18} {r['model']:9} {r['context']:9} "
                  f"{r['compute']:9} {r['self']:9}")
    if split and len(result["runs"]) > 1:
        totals = {sum(r["model"] for r in run["rows"] if r["kind"] == "device") for run in result["runs"]}
        if len(totals) == 1:
            print("Device model MiB stayed the same. Some experts may already be on the CPU.")
    if any(r["name"] == "CPU_REPACK" for run in result["runs"] for r in run["rows"]):
        print("Include CPU_REPACK alongside Host when budgeting system RAM.")
    if not any(r["kind"] == "device" for run in result["runs"] for r in run["rows"]):
        print("CPU only. No offload device was reported.")
    print("Rows use whole MiB. Allow for runtime overhead and shared memory. No inference ran.")


def main(argv=None, *, prog=None):
    cli = argparse.ArgumentParser(prog=prog, description=__doc__, allow_abbrev=False)
    cli.add_argument("repo", nargs="?", help="Snapshot publisher/repository, or a public Hub file URL for a live check")
    cli.add_argument("--quant", help="Exact file label for a snapshot build (default Q4_K_M)")
    cli.add_argument("--hub", metavar="FILE", help="Check a trusted public HF file URL or OWNER/REPO:QUANT. "
                     "Reads bounded prefixes online. Use an up-to-date local llama-fit-params.")
    cli.add_argument("--file", type=Path, help="Local model or first shard instead of an indexed build")
    cli.add_argument("-c", "--context", type=context, default=8192, help="Tokens, e.g. 32K or 1M (default 8K)")
    formats = ["f16", "q8_0", "q5_1", "q4_0"]
    mixed = [f"{k}/{v}" for k in formats for v in formats if k != v]
    cli.add_argument("--kv", choices=formats + mixed, default="f16",
                     help="Cache type or KEY/VALUE, e.g. q8_0/q4_0 for Q8 keys and Q4 values")
    cli.add_argument("--gpu-layers", type=layers,
                     help="Compare -ngl values, e.g. 0,8,16,all or every count from 0..45 (one plan per count)")
    cli.add_argument("--no-repack", action="store_true", help="Disable CPU weight repacking in the plan")
    cli.add_argument("--cpu-moe", action="store_true", help="Keep expert weights on CPU")
    cli.add_argument("-ncmoe", "--n-cpu-moe", type=expert_counts, metavar="COUNTS",
                     help="Keep experts in the first N layers on CPU. Compare 0,14,16,18 or a range like 0..40. "
                          "Uses --no-repack and -ngl all. Each setting runs the local planner.")
    cli.add_argument("--moe-cache-mib", type=cache_sizes, metavar="SIZES",
                     help="Compare GPU expert cache sizes in MiB, e.g. 0,2048,4096. "
                          "Uses --cpu-moe --no-repack with all layers offloaded.")
    cli.add_argument("--no-kv-offload", action="store_true", help="Keep KV cache on CPU")
    cli.add_argument("--device", help="An installed device name from llama-fit-params --list-devices or none")
    cli.add_argument("--binary", default=BINARY, help="Path to llama-fit-params")
    cli.add_argument("--offline", action="store_true", help="Use only local or cached templates")
    cli.add_argument("--json", action="store_true", help="Export results without local paths or hardware IDs")
    cli.add_argument("--save", type=Path, metavar="FILE.json", help="Save a new device report without overwriting a file")
    try:
        import which_gguf_pick as picker
    except ModuleNotFoundError as e:
        if e.name != "which_gguf_pick":
            raise
        picker = None  # Standalone tools can bundle just the low-level planner.
    if picker is not None:
        picker.options(cli)
    args = cli.parse_args(argv)
    args.pick = picker is not None and (args.pick or any((args.ram, args.vram, args.unified)))
    if args.save and (args.save.suffix.lower() != ".json" or os.path.lexists(args.save)):
        cli.error("Choose a new .json filename. Existing reports will not be overwritten.")
    if args.repo and not args.hub and ("://" in args.repo or ":" in args.repo):
        args.hub, args.repo = args.repo, None
    if sum(bool(item) for item in (args.repo, args.file, args.hub)) != 1:
        cli.error("Give one of publisher/repository, --file PATH or --hub FILE.")
    if args.hub and args.quant:
        cli.error("Include the label in --hub OWNER/REPO:QUANT or choose a file link.")
    if args.quant is None:
        args.quant = "Q4_K_M"
    if args.device and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*(?:,[a-zA-Z0-9][a-zA-Z0-9_.-]*)*", args.device):
        cli.error("Choose device names from llama-fit-params --list-devices.")
    try:
        result = run(args)
    except (OSError, ValueError, tarfile.TarError, subprocess.SubprocessError, KeyError) as err:
        message = str(err) if isinstance(err, ValueError) else (
            "Unable to load the templates or run the local planner. Check connectivity, sparse "
            "file support, the binary and the temporary directory."
        )
        cli.exit(1, message + "\n")
    if args.save:
        try:
            with args.save.open("x", encoding="utf-8") as output:
                output.write(json.dumps(result, indent=2) + "\n")
        except OSError:
            cli.exit(1, "Could not write the report. Choose a new .json file in a writable folder.\n")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        if args.pick:
            picker.render(result, args.budget)
        else:
            render(result)
        if args.save:
            print("Open the saved JSON locally at https://paul-cch.github.io/which-gguf/device/")
    return 3 if args.pick and result["selection"]["state"] == "over" else 0


if __name__ == "__main__":
    sys.exit(main())
