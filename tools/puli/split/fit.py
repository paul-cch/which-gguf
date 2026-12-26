"""Compare six Loyal Puli GGUF layouts with the local llama.cpp memory planner."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not HERE.is_file():
    sys.path.insert(0, str(HERE.parents[2]))

import which_gguf_device as planner
import which_gguf_pick as choice

SOURCE = "018a43b4b40fcccbb49978e97aa273eb16850b03c2be67e23c01148b3da95bb8"
PACK = "492a812fd8ca9a236c91b59baf34290b7f48ad2a20a3cfbd74451577f847cd92"
FILES = ("loyal-q4", "which-15", "which-10", "loyal-q5", "loyal-q6", "loyal-q8")
CONTEXTS = tuple(2**i for i in range(11, 18))
CACHES = ("f16", "q8_0", "q4_0")
SCHEMA = "puli-split/1"


def checked(data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Check the download against the release checksums.")
    return data


def asset(name):
    if HERE.is_file():
        with zipfile.ZipFile(HERE) as archive:
            return archive.read(name)
    return (HERE / name).read_bytes()


def catalog():
    models = json.loads(checked(asset("models.json"), SOURCE))
    templates = {}
    data = checked(asset("sizing.zip"), PACK)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for key in FILES:
            entry = models[key]
            raw = archive.read(key + ".bin")
            templates[key] = checked(raw, entry["template"])
    return models, templates


def model_file(folder, info, raw):
    model = folder / "sizing.gguf"
    planner.sparse(model, raw, info["bytes"] - info["header_bytes"])
    return model


def measure(binary, args, key, info, template):
    layers = range(1 if args.device == "none" else 54)
    runs = []
    with tempfile.TemporaryDirectory(prefix="puli-fit-") as directory:
        path = model_file(Path(directory), info, template)
        for layer in layers:
            run = planner.probe(binary, path, args, str(layer), no_repack=True)
            # Refuse ambiguous buffers, missing rows or a second device.
            choice.allocation(run, choice.Budget(args.device, 0, None, False, False))
            runs.append(run)
    return {
        "schema": "which-gguf-device/1",
        "unit": "MiB",
        "source": "template",
        "id": key,
        "credit": info["credit"],
        "repo": info["repo"],
        "revision": info["revision"],
        "quant": info["quant"],
        "model_sha256": info["sha256"],
        "template_sha256": info["template"],
        "context_tokens": args.context,
        "kv_type": args.kv,
        "cpu_moe": False,
        "kv_offload": True,
        "no_repack": True,
        "runs": runs,
    }


def run(args):
    binary = shutil.which(args.binary)
    if not binary:
        raise ValueError("Put llama-fit-params on your PATH or pass --binary PATH.")
    args.cpu_moe = args.no_kv_offload = False
    args.gpu_layers = args.moe_cache_mib = args.n_cpu_moe = None
    budget = None
    if args.pick or args.ram or args.vram or args.unified:
        budget = choice.prepare(binary, args)
        args.device = budget.device
    else:
        args.device, _ = choice.devices(binary, args.device)
    if args.device == "none" and not args.explicit_cpu:
        raise ValueError(
            "No GPU found. Use a GPU build of llama.cpp or pass --device none for CPU only."
        )
    models, templates = catalog()
    keys = (
        FILES
        if args.models == "all"
        else FILES[:2]
        if args.models == "pair"
        else (args.models,)
    )
    output = {"schema": SCHEMA, "catalog_sha256": SOURCE, "reports": []}
    for key in keys:
        model = models[key]
        print(model["credit"], file=sys.stderr, flush=True)
        print(
            f"Checking {model['repo']} · {model['quant']}", file=sys.stderr, flush=True
        )
        result = measure(binary, args, key, model, templates[key])
        output["reports"].append(result)
    return output, budget


def summary(output, budget):
    matches = 0
    if budget:
        kind = "shared" if budget.shared else "RAM"
        limits = f"{budget.ram:,} MiB {kind}"
        if budget.vram is not None:
            limits += f", {budget.vram:,} MiB device"
        print(f"Usable limits · {limits}")
    for report in output["reports"]:
        n = len(report["runs"])
        key = report["id"]
        if not budget:
            print(f"{key} · {n} plan{'s' if n > 1 else ''} checked")
            continue
        best = choice.select(report, budget)
        run = report["runs"][best["index"]]
        fits = best["state"] == "fit"
        matches += fits
        label = "Within budget" if fits else "No fit · closest request"
        print(
            f"{key} · {label} · -ngl {run['gpu_layers']} · "
            f"{best['device_mib']:,} MiB device + {best['host_mib']:,} MiB RAM"
        )
        if not fits:
            _, ram, vram = choice.allocation(run, budget)
            if ram:
                pool = "shared memory" if budget.shared else "RAM"
                print(f"  Short by {ram:,} MiB of {pool}.")
            if vram:
                print(f"  Short by {vram:,} MiB on the device.")
    if budget:
        if budget.automatic:
            print(
                "Each automatic limit reserves 1 GiB or 10% of available memory, whichever is larger."
            )
            if budget.shared:
                print("Shared RAM assumed. Use --ram and --vram for a discrete GPU.")
        print(
            "Each allocation row gets 1 MiB for rounding. Allow extra room for peak use."
        )
    print("Check both columns. Even at -ngl 53, some weights can stay in RAM.")
    return 3 if budget and not matches else 0


def main(argv=None):
    cli = argparse.ArgumentParser(
        prog="puli-fit.pyz",
        description=__doc__,
        epilog="The pair is Loyal and Which GGUF? Q4_K_M for Puli 1.5. No weight download, upload or inference.",
    )
    cli.add_argument("--models", choices=("pair", "all", *FILES), default="pair")
    cli.add_argument(
        "-c", "--context", type=planner.context, choices=CONTEXTS, default=32768
    )
    cli.add_argument("--kv", choices=CACHES, default="f16")
    cli.add_argument(
        "--device",
        help="One device from llama-fit-params --list-devices. Use none for CPU.",
    )
    cli.add_argument(
        "--binary", default="llama-fit-params", help="Path to the local planner"
    )
    cli.add_argument(
        "--pick",
        action="store_true",
        help="Choose a split with automatic conservative limits",
    )
    cli.add_argument(
        "--ram", type=choice.gib, metavar="GiB", help="Usable system RAM after reserves"
    )
    cli.add_argument(
        "--vram", type=choice.gib, metavar="GiB", help="Usable VRAM after reserves"
    )
    cli.add_argument(
        "--unified", type=choice.gib, metavar="GiB", help="Usable shared memory"
    )
    cli.add_argument(
        "--save",
        type=Path,
        required=True,
        metavar="FILE.json",
        help="Write a new local report",
    )
    args = cli.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
    args.explicit_cpu = args.device == "none"
    if args.save.suffix.lower() != ".json" or os.path.lexists(args.save):
        cli.error(
            "Choose a new .json filename. Existing reports will not be overwritten."
        )
    try:
        output, budget = run(args)
        with args.save.open("x", encoding="utf-8") as file:
            json.dump(output, file, indent=2, allow_nan=False)
            file.write("\n")
        status = summary(output, budget)
    except ValueError as exc:
        cli.exit(1, str(exc) + "\n")
    except (OSError, KeyError, subprocess.SubprocessError, zipfile.BadZipFile):
        cli.exit(
            1,
            "Check the download, llama-fit-params, sparse file support and report folder.\n",
        )
    print(
        "Open the JSON at https://paul-cch.github.io/which-gguf/loyal-puli-1-5/split/#local"
    )
    return status


if __name__ == "__main__":
    sys.exit(main())
