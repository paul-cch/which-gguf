"""Package a local Cascade 3 checker without model data or external dependencies."""

import argparse
import json
import sys
from pathlib import Path

from reference import HERE, cases
from study import INVENTORY, ORACLE, require

sys.path.insert(0, str(HERE.parent))
from nemo.bundle import write

ROOT = HERE.parents[1]


def build(out):
    results = json.loads((ROOT / "data/cascade-3-prompts.json").read_bytes())
    require(results["reference_sha256"] == ORACLE, "Reference mismatch")
    requests, files = [], []
    for (name, body), check in zip(cases(), results["cases"], strict=True):
        require(name == check["case"], "Unexpected case")
        requests.append({**check, "body": body})
    for row, result in zip(INVENTORY["builds"], results["results"], strict=True):
        part = row["parts"][0]
        require(
            part["sha256"] == result["file"] and result["add_bos"], "Unexpected header"
        )
        files.append(
            {
                "repo": row["repo"],
                "revision": row["revision"],
                "other_header_sha256": result["other_header_sha256"],
                **part,
            }
        )
    contents = json.dumps({"files": files, "cases": requests}, separators=(",", ":"))
    write(
        out.parent,
        out.name,
        {
            "__main__.py": (HERE / "check.py").read_bytes(),
            "local_server.py": (HERE.parent / "nemo/check.py").read_bytes(),
            "checks.json": contents.encode(),
            "LICENSE": (ROOT / "LICENSE").read_bytes(),
            "data-LICENSE.md": (ROOT / "data/LICENSE.md").read_bytes(),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    build(cli.parse_args().out)
