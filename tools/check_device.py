"""Compare six full local files with the sizing archive using one llama.cpp backend."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from collect import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory of files or a llama.cpp Hub cache")
    parser.add_argument("--binary", default="llama-fit-params")
    parser.add_argument("--device", default="none")
    parser.add_argument("--gpu-layers", default="0")
    parser.add_argument("--output", type=Path, help="save the matched template reports")
    args = parser.parse_args()
    reports = []
    for case in json.loads((ROOT / "data/runtime-checks.json").read_text()):
        path = args.directory / case["filename"]
        if not path.exists():
            folder = args.directory / ("models--" + case["repo"].replace("/", "--"))
            path = folder / "snapshots" / case["revision"] / case["filename"]
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != case["sha256"]:
                raise ValueError(f"{case['repo']} differs from the original revision")
        cmd = [
            sys.executable, ROOT / "which_gguf_device.py", "--offline", "--json",
            "--context", str(case["context"]), "--kv", case["cache"], "--device", args.device,
            "--binary", args.binary, "--gpu-layers", args.gpu_layers,
        ]
        template = json.loads(subprocess.check_output([*cmd, case["repo"], "--quant", "Q4_K_M"]))
        full = json.loads(subprocess.check_output([*cmd, "--file", path]))
        if template["revision"] != case["revision"] or template["runs"] != full["runs"]:
            raise ValueError(f"{case['repo']} differs on this backend")
        print(case["repo"], len(full["runs"]), "matching settings")
        reports.append(template)
    if args.output:
        args.output.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
