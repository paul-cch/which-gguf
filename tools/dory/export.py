"""Combine independently measured one-slot and batch-output plans for Dory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from replay import BLOCK, CASES, MODES, WINDOWS, decompose, require, sources

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs/nemotron-dory-2/plans.js"
TABLE = ROOT / "data/dory-plans.csv"


def read(path):
    with path.open(newline="") as stream:
        return [
            {
                key: int(val)
                if key.endswith("_bytes")
                or key in ("loops", "default_loops", "context_tokens")
                else val
                for key, val in row.items()
            }
            for row in csv.DictReader(stream)
        ]


def export(chat, batch):
    manifest = sources()
    files = manifest["files"]
    require(len(chat) == len(batch) == len(CASES) * len(files), "Incomplete plan grid")
    merged, builds, shared = [], [], []
    for i, file in enumerate(files):
        profile = []
        weight = file["bytes"] - file["header_bytes"]
        for j, case in enumerate(CASES):
            row, full = chat[len(merged)], batch[len(merged)]
            loops, mode, context, kv = case
            info = {
                "repo_id": file["repo"],
                "revision": file["revision"],
                "path": file["path"],
                "file_bytes": file["bytes"],
                "sha256": file["sha256"],
                "build": file["name"],
                "default_loops": file["default_loops"],
                "loops": loops,
                "mode": mode,
                "context_tokens": context,
                "cache": kv,
                "model_bytes": weight,
            }
            parts = decompose(manifest["architecture"], *case)
            info.update(parts)
            info["context_bytes"] = sum(parts.values())
            for variant in (row, full):
                compute = variant["compute_bytes"]
                require(
                    compute > 0
                    and variant
                    == dict(
                        info,
                        compute_bytes=compute,
                        total_bytes=weight + sum(parts.values()) + compute,
                    ),
                    f"Incorrect plan {i},{j}",
                )
            require(
                full["compute_bytes"] >= row["compute_bytes"],
                "Unexpected smaller batch plan",
            )
            profile.append(
                [*parts.values(), row["compute_bytes"], full["compute_bytes"]]
            )
            merged.append(
                {
                    **row,
                    "fit_compute_bytes": full["compute_bytes"],
                    "fit_total_bytes": full["total_bytes"],
                    "default_mode": file["default_mode"],
                }
            )
        if not i:
            shared = profile
        require(shared == profile, "A weight file needs a separate context profile")
        require(file["name"] and file["path"].endswith(".gguf"), "Missing build label")
        builds.append(
            {
                "repo": file["repo"],
                "revision": file["revision"],
                "name": file["name"],
                "path": file["path"],
                "sha256": file["sha256"],
                "header": file["header_sha256"],
                "bytes": file["bytes"],
                "weights": weight,
                "loops": file["default_loops"],
                "mode": file["default_mode"],
            }
        )
    csv_text = io.StringIO()
    writer = csv.DictWriter(csv_text, fieldnames=merged[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(merged)
    payload = csv_text.getvalue().encode()
    data = {
        "schema": 2,
        "pin": manifest["llama_cpp"],
        "models": builds,
        "contexts": WINDOWS,
        "caches": list(BLOCK),
        "modes": MODES,
        "profiles": shared,
        "csv": hashlib.sha256(payload).hexdigest(),
    }
    text = (
        "const doryPlans = "
        + json.dumps(data, ensure_ascii=True, separators=(",", ":"))
        + ";\n"
    )
    text += 'if (typeof module !== "undefined" && module.exports) module.exports = doryPlans;\n'
    require("<" not in text, "Unexpected markup in the browser data")
    print(
        len(merged),
        "rows for",
        len(builds),
        "download paths.",
        len(shared),
        "shared settings.",
        data["csv"],
    )
    return {PAGE: text.encode(), TABLE: payload}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--write", action="store_true", help="Create new files")
    args = parser.parse_args()
    outputs = export(read(args.chat), read(args.batch))
    if args.write:
        require(
            not any(p.exists() or p.is_symlink() for p in outputs),
            "Use clean destinations",
        )
        for path, data in outputs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
    else:
        for path, data in outputs.items():
            require(path.read_bytes() == data, f"Unexpected content in {path.name}")


if __name__ == "__main__":
    main()
