"""Choose a measured llama.cpp placement. Never load a model or execute the suggestion."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

MIB = 1024**2
DEVICE = re.compile(
    r"(?:CUDA|Vulkan|ROCm|Metal|MTL|OpenCL|CANN|HIP|SYCL|MUSA|WebGPU)[0-9]{0,3}",
    re.IGNORECASE,
)
UNKNOWN = "Could not read available RAM. Give usable GiB with --ram or --unified."
BAD_GPU = "Could not identify one offload device. Check llama-fit-params --list-devices and pass --device NAME or none."


def gib(text):
    if re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,6})?", text):
        whole, _, frac = text.partition(".")
        amount = int(whole) * 1_000_000 + int(frac.ljust(6, "0"))
        if 0 < amount <= 4096 * 1_000_000 and amount * 1024 >= 1_000_000:
            return amount * 1024 // 1_000_000
    raise argparse.ArgumentTypeError(
        "Give a usable budget in GiB, from 1 MiB to 4096 GiB."
    )


def options(cli):
    group = cli.add_argument_group(
        "pick a placement",
        "Give usable budgets after leaving space for the OS, other apps and runtime. A budget enables --pick.",
    )
    group.add_argument(
        "--pick",
        action="store_true",
        help="Print a matching llama-server command. Without budgets, use available memory with headroom and treat device and host as sharing RAM.",
    )
    group.add_argument(
        "--ram",
        metavar="GiB",
        type=gib,
        help="Available system RAM. For a discrete GPU also pass --vram.",
    )
    group.add_argument(
        "--vram",
        metavar="GiB",
        type=gib,
        help="Available VRAM on a separate GPU. Omit --ram to use available host RAM minus headroom.",
    )
    group.add_argument(
        "--unified",
        metavar="GiB",
        type=gib,
        help="One usable budget for both host and device, e.g. on Apple silicon.",
    )


def linux_limit(available, membership, root):
    """Bound Linux's host-wide MemAvailable by visible cgroup limits, including parents."""
    for entry in membership.splitlines():
        bits = entry.split(":", 2)
        if len(bits) != 3 or not (bits[1] == "" or "memory" in bits[1].split(",")):
            continue
        if not bits[2].startswith("/") or ".." in bits[2].split("/"):
            raise ValueError(UNKNOWN)
        v2 = not bits[1]
        mount = root if v2 else root / "memory"
        here = mount / bits[2].lstrip("/")
        current, limits = (
            ("memory.current", ("memory.max", "memory.high"))
            if v2
            else ("memory.usage_in_bytes", ("memory.limit_in_bytes",))
        )
        if not here.is_dir():
            raise ValueError(UNKNOWN)
        while True:
            for name in limits:
                path = here / name
                if here == mount and not path.is_file():
                    continue
                cap = path.read_text().strip()
                if cap != "max":
                    left = int(cap) - int((here / current).read_text())
                    available = min(available, max(0, left))
            if here == mount:
                break
            here = here.parent
    return available


def host_memory():
    try:
        if sys.platform.startswith("linux"):
            match = re.search(
                r"^MemAvailable:\s+([0-9]+) kB$",
                Path("/proc/meminfo").read_text(),
                re.MULTILINE,
            )
            if not match:
                raise ValueError(UNKNOWN)
            return (
                linux_limit(
                    int(match[1]) * 1024,
                    Path("/proc/self/cgroup").read_text(),
                    Path("/sys/fs/cgroup"),
                )
                // MIB
            )
        # The hf extension already depends on psutil. The standalone runner also
        # works without it on Linux or on any system with explicit budgets.
        import psutil

        return psutil.virtual_memory().available // MIB
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        raise ValueError(UNKNOWN) from exc


def usable(free, kind):
    left = free - max(1024, (free + 9) // 10)
    if left <= 0:
        raise ValueError(
            f"Too little available {kind} for the automatic margin. Close other apps or enter a usable budget."
        )
    return left


def devices(binary, requested):
    if requested == "none":
        return "none", 0
    if requested and not DEVICE.fullmatch(requested):
        raise ValueError(BAD_GPU)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LLAMA_ARG_", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))
    }
    env["HF_HUB_OFFLINE"] = "1"
    result = subprocess.run(
        [binary, "--offline", "--list-devices"],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=30,
        check=False,
    )
    lines = result.stdout.decode("utf-8", "replace").splitlines()
    if result.returncode or lines.count("Available devices:") != 1:
        raise ValueError(BAD_GPU)
    names = {}
    lines = lines[lines.index("Available devices:") + 1 :]
    if lines == ["  (none)"] and not requested:
        return "none", 0
    for line in lines:
        match = re.fullmatch(r"  (\w+): .* \((\d+) MiB, (\d+) MiB free\)", line)
        if not match or match[1] in names:
            raise ValueError(BAD_GPU)
        name, total, free = match.groups()
        if int(free) > int(total):
            raise ValueError(BAD_GPU)
        names[name] = int(free)
    if requested is None and len(names) == 1:
        requested = next(iter(names))
    if requested not in names or not DEVICE.fullmatch(requested):
        raise ValueError(BAD_GPU)
    return requested, names[requested]


@dataclass(frozen=True)
class Budget:
    device: str
    ram: int
    vram: int | None
    shared: bool
    automatic: bool


def prepare(binary, args):
    if args.unified is not None and (args.ram is not None or args.vram is not None):
        raise ValueError("Choose --unified or separate --ram and --vram.")
    name, free = devices(binary, args.device)
    if name == "none":
        if (
            args.vram
            or args.moe_cache_mib is not None
            or args.n_cpu_moe is not None
            or args.gpu_layers not in (None, ["0"])
        ):
            raise ValueError(
                "No matching GPU. Use a GPU build, or omit GPU settings and check CPU RAM alone."
            )
    elif args.ram and not args.vram:
        raise ValueError(
            "Add --vram for a separate GPU, use --unified for shared memory, or pass --device none."
        )
    elif args.vram and name.lower().startswith(("metal", "mtl")):
        raise ValueError("Use --unified for Metal so host and device share one budget.")
    ram = args.unified or args.ram or usable(host_memory(), "RAM")
    gpu = args.vram
    if name != "none" and not args.unified and not gpu:
        # Without a declaration of separate VRAM, require room for both
        # allocations together AND enough memory on the device.
        gpu = usable(free, "device memory")
    return Budget(
        name, ram, gpu, name != "none" and not args.vram, not (args.ram or args.unified)
    )


def header(stream, limit, deadline):
    import which_gguf_hub as hub

    p = hub.Prefix(stream, limit, deadline)
    hub.require(p.number("I") == 0x46554747 and p.number("I") in (2, 3))
    tensors, keys = p.number("Q"), p.number("Q")
    hub.require(tensors <= 65536 and 0 < keys <= 4096)
    return p, tensors, hub.metadata(p, keys)


def local_experts(path, expert_end):
    """Count actual expert blocks. Some models end with dense layers."""
    import which_gguf_hub as hub

    names = hub.group(path.name)
    hub.require(path.name == names[0], "Give the first GGUF shard.")
    paths = [path.with_name(name) for name in names]
    hub.require(all(x.is_file() for x in paths), "Place all numbered shards together.")
    deadline = time.monotonic() + 30
    seen = set()
    for i, part in enumerate(paths):
        with part.open("rb") as stream:
            p, tensors, fields = header(stream, (32 if not i else 4) * MIB, deadline)
            if i == 0:
                layers = hub.dimensions(p, fields)["layers"]
                total = hub.scalar(fields, "split.tensors.count", 5, tensors)
                hub.require(0 < total <= 65536)
            if len(paths) > 1 or "split.count" in fields:
                count = hub.scalar(fields, "split.count", 2)
                hub.require(
                    hub.scalar(fields, "split.no", 2) == i
                    and max(1, count) == len(paths)
                )
                hub.require(hub.scalar(fields, "split.tensors.count", 5) == total)
            hub.require(len(seen) + tensors <= total)
            for _ in range(tensors):
                name = p.word().encode("ascii")
                hub.require(name not in seen)
                seen.add(name)
                rank = p.number("I")
                hub.require(1 <= rank <= 4)
                p.advance(8 * rank + 12)  # dimensions, type and offset
    hub.require(len(seen) == total, "The parts have missing tensors.")
    # Tokenizers and chat templates can also contain tensor names. Only search
    # the actual directory and exclude any separate draft blocks at the end.
    return min(layers, expert_end({"names": b"\\0".join(seen)}))


def slots(path):
    """Count b13638 offload slots, including looped and draft layers."""
    import which_gguf_hub as hub

    with path.open("rb") as stream:
        p, _, fields = header(stream, 32 * MIB, time.monotonic() + 15)
        dims = hub.dimensions(p, fields)
    arch = dims["architecture"]
    n = dims["layers"] + hub.scalar(fields, arch + ".nextn_predict_layers", default=0)
    if arch == "nanbeige":
        n *= hub.scalar(fields, arch + ".num_loops", default=1)
    if arch == "graniteswitch":
        n += 1
    hub.require(n >= 1)
    return n, dims["limit"]


def allocation(run, budget):
    host = gpu = nh = ng = 0
    for row in run["rows"]:
        kind, name = row["kind"], row["name"]
        if kind == "device":
            if name != budget.device or ng:
                raise ValueError("The plan did not use the single requested device.")
            gpu = row["self"]
            ng += 1
        elif kind == "host" or (
            kind == "buffer_type"
            and name
            in {
                "CPU_REPACK",
                "CPU_AMX",
                "AMX",
                "CPU_Mapped",
                "CPU_HBM",
                "CPU",
                "Vulkan_Host",
                "CUDA_Host",
            }
        ):
            host += row["self"]
            nh += 1
        else:
            raise ValueError(
                "A buffer has no known memory pool. Inspect the report without --pick."
            )
    if not ng and run["gpu_layers"] != "0":
        raise ValueError(
            "The planner returned no offload device. Check the build or use --device none."
        )
    # Each row has been rounded down to whole MiB. Keep an extra MiB per row.
    need = host + nh + (gpu + ng if budget.shared else 0)
    missing = max(need - budget.ram, 0)
    gap = max(gpu + ng - budget.vram, 0) if budget.vram is not None else 0
    return (
        {"host_mib": host, "device_mib": gpu, "host_rows": nh, "device_rows": ng},
        missing,
        gap,
    )


def rank(run):
    if "moe_cache_mib" in run:
        return run["moe_cache_mib"]
    if "n_cpu_moe" in run:
        return -run["n_cpu_moe"]
    return 1000 if run["gpu_layers"] == "all" else int(run["gpu_layers"])


def flags(report, run, device):
    key, _, value = report["kv_type"].partition("/")
    result = [
        "--offline",
        "--no-mmproj",
        "--fit",
        "off",
        "-dev",
        device,
        "-ngl",
        run["gpu_layers"],
        "-c",
        str(report["context_tokens"]),
        "-np",
        "1",
        "-ctk",
        key,
        "-ctv",
        value or key,
        "-fa",
        "on",
        "-b",
        "512",
        "-ub",
        "128",
        "-t",
        "2",
    ]
    if report["cpu_moe"]:
        result.append("--cpu-moe")
    if report.get("no_repack"):
        result.append("--no-repack")
    if not report["kv_offload"]:
        result.append("--no-kv-offload")
    for field, flag in (("n_cpu_moe", "-ncmoe"), ("moe_cache_mib", "--moe-cache-mib")):
        if field in run:
            result.extend([flag, str(run[field])])
    return result


def commands(build, settings):
    if not build:
        return {"server": ["llama-server", "-m", "./model.gguf", *settings]}
    repo, rev = build["repo"], build["revision"]
    parts = [part["path"] for part in build["parts"]]
    if (
        not re.fullmatch("[a-f0-9]{40}", rev)
        or repo.count("/") != 1
        or not parts
        or not all(
            re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", item)
            for name in [repo, *parts]
            for item in name.split("/")
        )
    ):
        raise ValueError("Unexpected repository, revision or filename.")
    if len(parts) > 1:
        stem = re.fullmatch(r"(.+)-00001-of-(\d{5})(\.gguf)", parts[0], re.IGNORECASE)
        if not stem or parts != [
            f"{stem[1]}-{i:05d}-of-{len(parts):05d}{stem[3]}"
            for i in range(1, len(parts) + 1)
        ]:
            raise ValueError(
                "Cannot write an automatic command for this shard layout. Check without --pick."
            )
    folder = "gguf-" + rev[:8]
    return {
        "download": [
            "hf",
            "download",
            repo,
            *parts,
            "--revision",
            rev,
            "--local-dir",
            folder,
        ],
        "server": ["llama-server", "-m", folder + "/" + parts[0], *settings],
        "download_bytes": sum(part["bytes"] for part in build["parts"]),
    }


def select(report, budget, build=None):
    """Keep local paths, available memory and device descriptions out of saved reports."""
    choices = []
    for i, run in enumerate(report["runs"]):
        usage, host, card = allocation(run, budget)
        choices.append((host + card, -rank(run), i, usage))
    over, _, index, usage = min(choices)
    pick = {"state": "over" if over else "fit", "index": index, **usage}
    if not over:
        settings = flags(report, report["runs"][index], budget.device)
        pick.update(commands(build, settings))
    return pick


def render(report, budget):
    pick = report["selection"]
    run = report["runs"][pick["index"]]
    n = len(report["runs"])
    demo = "-ngl " + run["gpu_layers"]
    if "n_cpu_moe" in run:
        demo += " -ncmoe " + str(run["n_cpu_moe"])
    if "moe_cache_mib" in run:
        demo += " --moe-cache-mib " + str(run["moe_cache_mib"])
    over = pick["state"] != "fit"
    label = "No match · closest tested setting" if over else "Within budget"
    print(f"{label} · {demo} · {n} plan{'s' if n != 1 else ''} checked")
    if budget.automatic:
        print(
            "Each automatic budget reserves 10% of available memory or 1 GiB, whichever is larger."
        )
    host, gpu = pick["host_mib"], pick["device_mib"]
    if budget.shared:
        print(
            f"Shared · {host + gpu:,} / {budget.ram:,} MiB ({host:,} host + {gpu:,} device)"
        )
    else:
        print(f"RAM · {host:,} / {budget.ram:,} MiB including extra CPU buffers")
    if budget.vram is not None:
        print(f"{budget.device} · {gpu:,} / {budget.vram:,} MiB")
        if budget.shared:
            print(
                "Assumed shared RAM. Use --ram and --vram for separate budgets on a discrete GPU."
            )
    _, h, g = allocation(run, budget)
    print(
        f"Allowed {pick['host_rows'] + pick['device_rows']} MiB for rounding. Server buffers can differ. Leave room for peak use."
    )
    if over:
        if h:
            print(
                f"Short by {h:,} MiB of {'shared memory' if budget.shared else 'RAM'}."
            )
        if g:
            print(f"Short by {g:,} MiB on the device.")
        print("Try a shorter context or smaller cache.")
        return
    if "download" in pick:
        print(
            f"\nTo get the pinned files later ({pick['download_bytes'] / 1e9:.2f} GB), use a fresh folder."
        )
        print(" ".join(pick["download"]))
    else:
        print("\nReplace ./model.gguf with your file or first shard.")
    print(" ".join(pick["server"]))
    print("The planner ran no download command and started no server.")
