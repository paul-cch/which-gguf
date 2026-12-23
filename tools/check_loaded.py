"""Recheck the six measured allocations from full, locally available GGUFs."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from collect import PLANNER, ROOT, parse_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="directory with the six exact files, or a llama.cpp Hub cache"
    )
    folder = parser.parse_args().directory
    for case in json.loads((ROOT / "data/runtime-checks.json").read_text()):
        path = folder / case["filename"]
        if not path.exists():
            path = (
                folder / ("models--" + case["repo"].replace("/", "--")) / "blobs" / case["sha256"]
            )
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != case["sha256"]:
                raise ValueError(f"{path.name} differs from the published revision")
        out = subprocess.check_output(
            [PLANNER, "--load", path, str(case["context"]), case["cache"]],
            env={**os.environ, "OMP_NUM_THREADS": "2"},
            text=True,
            timeout=90,
        )
        (row,) = parse_plan(out)["plans"]
        if row[:2] != [case["cache"], case["context"]] or row[2:5] != case["planned_bytes"]:
            raise ValueError(f"{case['repo']} differs on this backend: {row}")
        print(case["repo"], "matched", sum(row[2:5]), "bytes")


if __name__ == "__main__":
    main()
