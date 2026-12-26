"""Compare a trusted local GGUF with a temporary sizing file. No model downloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import which_gguf_device as planner  # noqa: E402
import which_gguf_hub as hub  # noqa: E402


def fingerprint(file):
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        while chunk := stream.read(1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def compare(file, binary, device):
    table = json.loads((Path(__file__).parent / "plans.json").read_bytes())
    digest = fingerprint(file)
    match = next(
        (v for v in table["models"] if v["build"]["parts"][0]["hub_sha256"] == digest),
        None,
    )
    if not match:
        raise ValueError("This file is not one of the twelve published revisions.")
    original = match["build"]
    source = {k: original["parts"][0][k] for k in ("bytes", "path", "hub_sha256")}
    build = {k: original[k] for k in ("repo", "revision", "quant")}
    build["parts"] = [source]
    with file.open("rb") as stream:
        header = hub.read_part(stream, 32 * hub.MIB, time.monotonic() + 60, build, 0, set())
    if build != original:
        raise ValueError("The reconstructed template differs from the published build.")

    backend = "cpu" if device == "none" else "lavapipe"
    checked = []
    with tempfile.TemporaryDirectory() as work:
        ref = planner.prepare(Path(work), build, {source["template"]: header})
        for row in match["runs"]:
            if row["backend"] != backend:
                continue
            args = argparse.Namespace(
                kv=row["kv"],
                context=row["context"],
                device=device,
                cpu_moe=False,
                no_kv_offload=False,
            )
            layers = row["gpu_layers"]
            full = planner.probe(binary, file, args, layers)
            sparse = planner.probe(binary, ref, args, layers)
            if device != "none" and not any(r["kind"] == "device" for r in full["rows"]):
                raise ValueError("The requested device was absent from the report.")
            checked.append(
                {
                    "kv": args.kv,
                    "gpu_layers": layers,
                    "equal": full == sparse,
                    "same_as_reference": full["rows"] == row["rows"],
                    "whole": full["rows"],
                    "sizing": sparse["rows"],
                }
            )
    if len(checked) != (9 if device == "none" else 27):
        raise ValueError("Incomplete set of comparisons.")
    return {"sha256": digest, "checks": checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--binary", default="llama-fit-params")
    parser.add_argument("--device", default="none", help="none for CPU or a device such as Vulkan0")
    args = parser.parse_args()
    binary = shutil.which(args.binary)
    if not binary or not args.file.is_file():
        parser.error("Choose a local GGUF file and an installed llama-fit-params.")
    try:
        result = compare(args.file.absolute(), binary, args.device)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return int(any(not row["equal"] for row in result["checks"]))


if __name__ == "__main__":
    sys.exit(main())
