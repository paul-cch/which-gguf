"""Preview llama-server's automatic expert cache without fetching any weights."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import which_gguf_device as planner

MIB = 1024**2
KV = ("f16", "q8_0", "q4_0")
LIMIT = 2**50
ERRORS = {
    "no_room": "No room for an expert cache. Check the baseline against your available memory.",
    "no_offload": "Even the plan with host experts left too little device memory.",
    "no_layer": "No layer kept all its experts on the CPU.",
    "fits": "The initial device plan fit. Check the host weights before assuming full offload.",
    "failed": "llama.cpp could not measure a trial. No automatic choice was verified.",
    "unchanged": "The fitter did not choose a cache. Check the backend and available memory.",
}


def check(condition, message="Unexpected result from the b13638 companion."):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_runtime(folder, device, tmp):
    """Expose just the checked b13638 libraries in a private working directory."""
    files = json.loads((HERE / "libraries.json").read_bytes())
    folder = folder.resolve(strict=True)
    check(folder.is_dir(), "Use --bin with the extracted llama.cpp directory.")
    backend = "cuda" if device.startswith("CUDA") else "vulkan"
    gpu = "libggml-" + backend + ".so"
    check(
        (folder / gpu).is_file(),
        f"Missing {gpu}. Choose the matching Linux b13638 archive.",
    )
    backend_sha = digest(folder / gpu)
    selected = [
        k
        for k, item in files.items()
        if item["files"].get(gpu, {}).get("sha256") == backend_sha
    ]
    check(
        len(selected) == 1,
        "Use the official b13638 Linux x64 build for the selected device.",
    )
    package = selected[0]
    for name, spec in files[package]["files"].items():
        src = folder / name
        check(
            src.is_file()
            and src.resolve() == src
            and src.stat().st_size == spec["bytes"]
            and (backend_sha if name == gpu else digest(src)) == spec["sha256"],
            f"Missing or different b13638 library: {name}",
        )
        # The core libraries have a major-version SONAME. Plugins are unversioned.
        link = re.sub(r"\.so\.1\.\d+\.\d+$", ".so.1", name)
        (tmp / link).symlink_to(src)
    return package


def environment(tmp, threads):
    # Keep driver selection and driver libraries. Drop options that can change
    # llama.cpp's model, add plugins, start RPC, or write logs in another path.
    allowed = {
        "HOME",
        "PATH",
        "XDG_CACHE_HOME",
        "XDG_RUNTIME_DIR",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "VK_ICD_FILENAMES",
        "VK_DRIVER_FILES",
        "DRI_PRIME",
        "GGML_VK_VISIBLE_DEVICES",
        "GGML_VK_DISABLE_COOPMAT",
        "GGML_VK_DISABLE_COOPMAT2",
        "LP_NUM_THREADS",
        "MESA_SHADER_CACHE_MAX_SIZE",
    }
    env = {k: v for k, v in os.environ.items() if k in allowed}
    check(
        ":" not in str(tmp) and ";" not in str(tmp),
        "Use TMPDIR without library path separators.",
    )
    paths = [str(tmp)] + [
        p
        for p in os.environ.get("LD_LIBRARY_PATH", "").split(":")
        if p.startswith("/") and ";" not in p
    ]
    env.update(
        LD_LIBRARY_PATH=":".join(paths),
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        LC_ALL="C",
        OMP_NUM_THREADS=str(threads),
        OMP_WAIT_POLICY="PASSIVE",
    )
    return env


def integer(value, maximum=LIMIT):
    check(re.fullmatch(r"[0-9]{1,16}", value) and int(value) <= maximum)
    return int(value)


def boolean(value):
    return bool(integer(value, 1))


def status(messages, cache):
    picked = [
        int(m.group(1))
        for text in messages
        if (m := re.match(r"same as: (?:-cmoe )?--moe-cache-mib (\d+) ", text))
    ]
    if cache:
        check(picked == [cache // MIB])
        return "picked"
    check(not picked)
    clues = (
        ("failed to measure", "failed"),
        ("model fits in the device memory", "fits"),
        ("no layer keeps all", "no_layer"),
        ("model does not fit", "no_offload"),
        ("no room for a MoE cache", "no_room"),
    )
    return next(
        (code for prefix, code in clues if any(prefix in t for t in messages)),
        "unchanged",
    )


def parse(raw, ctx, cpu):
    messages = []
    data = {"context_tokens": ctx}
    phase = None
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if line.startswith("{"):
            event = json.loads(line)
            if event.get("type") == "log":
                msg = event["msg"]
                if msg.startswith("common_moe_cache_fit:"):
                    messages.append(msg.partition(":")[2].strip())
            continue
        parts = line.split("\t")
        if parts[0] == "backend":
            _, soft, shared = parts
            check("software" not in data and phase is None)
            data.update(software=boolean(soft), integrated=boolean(shared))
        elif parts[0] == "plan":
            _, label, limit, used, batch, ubatch, size, mode, placed = parts
            check(
                label == ("before" if phase is None else "after") and label not in data
            )
            check(integer(used) == ctx and mode in {"auto", "none", "dio"})
            check(0 < integer(ubatch) <= integer(batch) <= 8192)
            phase = {
                "batch": integer(batch),
                "ubatch": integer(ubatch),
                "cache_bytes": integer(size),
                "load_mode": mode,
                "cpu_moe": boolean(placed),
                "rows": [],
            }
            data[label] = phase
            check(data.setdefault("train_tokens", integer(limit)) == integer(limit))
        elif parts[0] == "row":
            _, kind, model, context, compute, total, free = parts
            check(
                phase is not None
                and kind in ("device", "host", "buffer")
                and len(phase["rows"]) < 64
            )
            row = {
                "kind": kind,
                "model": integer(model),
                "context": integer(context),
                "compute": integer(compute),
            }
            if kind == "device":
                check(0 < integer(total) and integer(free) <= integer(total))
                row.update(
                    total_mib=integer(total) // MIB, free_mib=integer(free) // MIB
                )
            phase["rows"].append(row)
    check(all(k in data for k in ("before", "after", "software")))
    for plan in (data["before"], data["after"]):
        kinds = [r["kind"] for r in plan["rows"]]
        check(kinds.count("device") == kinds.count("host") == 1)
    check(data["before"]["cpu_moe"] == cpu and data["before"]["cache_bytes"] == 0)
    check(not cpu or data["after"]["cpu_moe"])
    data["status"] = status(messages, data["after"]["cache_bytes"])
    check(data["status"] != "picked" or data["after"]["cpu_moe"])
    return data


def fixed_ubatch(architecture, device, requested):
    # Automatic ubatch trials on b13638 can abort on a recurrent tensor
    # copy for NemoChonk on lavapipe. Keep the known working initial size.
    if architecture == "nemochonk" and device.startswith("Vulkan") and not requested:
        return 512
    return requested


def run(tmp, model, args, ctx, ubatch=None):
    key, _, val = args.kv.partition("/")
    cmd = [
        HERE / "expert-plan",
        model.name,
        args.device,
        str(ctx),
        key,
        val or key,
        str(args.reserve),
        str(args.threads),
        str(int(args.cpu_moe)),
    ]
    if ubatch:
        cmd.append(str(ubatch))
    result = subprocess.run(
        cmd,
        cwd=tmp,
        env=environment(tmp, args.threads),
        stdin=subprocess.DEVNULL,
        check=False,
        capture_output=True,
        timeout=180,
    )
    if result.returncode == 3:
        raise ValueError(
            "Selected device unavailable. Check your driver and llama-server --list-devices."
        )
    if result.returncode == 127:
        raise ValueError("Check glibc, libstdc++ and runtime libraries for this build.")
    check(
        not result.returncode,
        f"Could not plan {ctx} tokens (exit {result.returncode}). "
        "Check the driver. Try --ubatch 128, a shorter context or an F16 cache.",
    )
    record = parse(result.stdout, ctx, args.cpu_moe)
    if ubatch:
        check(record["after"]["ubatch"] == record["before"]["ubatch"] == ubatch)
    return record


def builds():
    with (HERE / "moe-builds.csv").open(newline="", encoding="utf-8") as file:
        return {
            f"{x['repo']}:{x['quant']}".casefold(): (x["repo"], x["quant"])
            for x in csv.DictReader(file)
        }


def preview(args):
    check(
        sys.platform == "linux" and platform.machine() == "x86_64",
        "Use an x86-64 Linux system.",
    )
    options = builds()
    check(
        args.build.casefold() in options,
        "Unknown build. Use --list and copy a repo:quant entry.",
    )
    repo, quant = options[args.build.casefold()]
    pack = planner.verify((HERE / planner.PACK).read_bytes())
    build, parts = planner.select(pack, repo, quant)
    check(planner.has_experts(parts), "No routed experts found.")
    check(
        all(c <= build["limit"] for c in args.context),
        f"Template context limit is {build['limit']} tokens.",
    )
    with tempfile.TemporaryDirectory(prefix="expert-cache-") as work:
        tmp = Path(work).resolve()
        package = prepare_runtime(args.bin, args.device, tmp)
        model = planner.prepare(tmp, build, parts)
        ubatch = fixed_ubatch(build["architecture"], args.device, args.ubatch)
        probes = [run(tmp, model, args, n, ubatch) for n in args.context]
    return {
        "schema": "which-gguf-moe-fit/1",
        "engine": "b13638",
        "package": package,
        "build": repo + ":" + quant,
        "revision": build["revision"],
        "device": args.device,
        "kv_type": args.kv,
        "reserve_mib": args.reserve,
        "threads": args.threads,
        "cpu_moe": args.cpu_moe,
        "fixed_ubatch": ubatch,
        "probes": probes,
    }


def totals(plan):
    device = host = 0
    for row in plan["rows"]:
        size = row["model"] + row["context"] + row["compute"]
        if row["kind"] == "device":
            device += size
        else:
            host += size
    return device // MIB, host // MIB


def flags(data, ctx):
    k, _, v = data["kv_type"].partition("/")
    t = data["threads"]
    cpu = " --cpu-moe" if data["cpu_moe"] else ""
    ub = f" -ub {data['fixed_ubatch']}" if data["fixed_ubatch"] else ""
    return (
        f"-dev {data['device']} -ngl all -np 1 --fit off --fit-target {data['reserve_mib']} "
        f"-c {ctx} -fa on -ctk {k} -ctv {v or k} --no-repack -t {t} -tb {t}{cpu}{ub} --moe-cache-fit"
    )


def display(data):
    print(f"{data['build']}   {data['device']}   {data['kv_type']} KV   b13638")
    if data["fixed_ubatch"]:
        print(
            f"Microbatch fixed at {data['fixed_ubatch']} tokens. Larger trials can abort with NemoChonk on Vulkan."
        )
    for test in data["probes"]:
        tokens = test["context_tokens"]
        print(f"\n{tokens:,} tokens")
        if test["software"]:
            print(
                "Software Vulkan uses your CPU. These numbers do not describe a graphics card."
            )
        if test["integrated"]:
            print(
                "Integrated GPU detected. Allow for both device and host buffers in shared memory."
            )
        print("Plan          Cache MiB   Microbatch   Device MiB   Host + other MiB")
        for label in ("before", "after"):
            plan = test[label]
            device, host = totals(plan)
            print(
                f"{label:<12}{plan['cache_bytes'] // MIB:>10,}{plan['ubatch']:>13,}{device:>13,}{host:>19,}"
            )
        if test["status"] != "picked":
            print(ERRORS[test["status"]])
        else:
            print("Automatic settings for your own llama-server command")
            print(flags(data, tokens))
        final = test["after"]
        free = next(r["free_mib"] for r in final["rows"] if r["kind"] == "device")
        if free < totals(final)[0] + data["reserve_mib"]:
            print(
                "Warning: the final device estimate plus your reserve exceeds the last free-memory reading."
            )
    print(
        "\nEstimates only. Check both memory budgets. Free space can change between runs."
    )
    print(
        "The expert cache is included in the device total. The microbatch and placement can also change."
    )


def contexts(raw):
    parts = raw.split(",")
    if len(parts) > 8 or any(not re.fullmatch(r"[0-9]{1,7}[kKmM]?", p) for p in parts):
        raise argparse.ArgumentTypeError("Use up to eight contexts, e.g. 8K,32K,64K.")
    return list(dict.fromkeys(planner.context(p) for p in parts))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument(
        "build",
        nargs="?",
        help="a listed build, e.g. unsloth/Inkling-2-Mini-GGUF:UD-IQ4_XS",
    )
    cli.add_argument(
        "--list",
        action="store_true",
        help="list the available sizing templates and exit",
    )
    cli.add_argument(
        "--bin",
        type=Path,
        help="extracted official llama.cpp b13638 Linux x64 directory",
    )
    cli.add_argument("--device", help="one device such as CUDA0 or Vulkan0")
    cli.add_argument(
        "--cpu-moe",
        action="store_true",
        help="keep experts in RAM even if the device plan fits",
    )
    cli.add_argument(
        "-c",
        "--context",
        type=contexts,
        default=[8192],
        help="one or more contexts, e.g. 8K,32K",
    )
    cli.add_argument(
        "--reserve", type=int, default=1024, help="--fit-target in MiB (default 1024)"
    )
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument(
        "--ubatch",
        type=int,
        choices=[128, 256, 512],
        help="hold the microbatch fixed (automatic by default, 512 for NemoChonk on Vulkan)",
    )
    cli.add_argument(
        "--kv",
        choices=list(KV) + [k + "/" + v for k in KV for v in KV if k != v],
        default="f16",
    )
    cli.add_argument(
        "--json",
        action="store_true",
        help="include plan bytes and total and free device MiB",
    )
    args = cli.parse_args(argv)
    if args.list:
        for repo, quant in builds().values():
            print(repo + ":" + quant)
        return
    if (
        not args.build
        or not args.bin
        or not re.fullmatch(r"(?:CUDA|Vulkan)(?:0|[1-9][0-9]?)", args.device or "")
    ):
        cli.error(
            "Supply a listed repo:quant, --bin and one --device (CUDA0 or Vulkan0, for example)."
        )
    if not (0 <= args.reserve <= 1048576 and 1 <= args.threads <= 512):
        cli.error("Use a reserve between 0 and 1048576 MiB and 1 to 512 threads.")
    report = preview(args)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        display(report)


if __name__ == "__main__":
    try:
        main()
    except subprocess.TimeoutExpired:
        sys.exit("The local planner exceeded three minutes on one context.")
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Could not check the automatic cache. {error}")
