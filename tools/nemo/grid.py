"""Plan plain, embedded and same-publisher Nano 95B drafts on one llama.cpp CPU slot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from collect import WORK, prepare

SCANNER = WORK / "spec/scan"
BINARY = WORK / "nemo/context"
KEYS = (
    "kv_type",
    "context_tokens",
    "draft_max",
    "rollback_rows",
    "model_bytes",
    "target_context_bytes",
    "target_compute_bytes",
    "draft_model_bytes",
    "draft_context_bytes",
    "draft_compute_bytes",
    "shared_kv",
    "shared_compute_bytes",
    "total_bytes",
)


def require(ok, text):
    if not ok:
        raise ValueError(text)


def run(binary, *args):
    cmd = ["prlimit", "--as=3221225472", "--cpu=300", "--core=0", "--", binary, *args]
    return subprocess.run(
        cmd,
        env={**os.environ, "LLAMA_SHARE_COMPUTE_BUFFERS": "1"},
        check=False,
        capture_output=True,
        timeout=1400,
    )


def inspect(paths):
    proc = run(SCANNER, *paths)
    require(proc.returncode == 0, "Invalid split set")
    values = proc.stdout.decode().split()
    require(values[0] == "nextn" and len(values) == 14, "Unexpected inspection")
    return values[1]


def validate(text, mode):
    reader = csv.DictReader(io.StringIO(text))
    require(tuple(reader.fieldnames) == KEYS, "Unexpected columns")
    limits = [0] if mode == "off" else [1, 2, 4, 8]
    expected = set(
        itertools.product(
            ("f16", "q8_0", "q4_0"), (1 << p for p in range(11, 21)), limits
        )
    )
    rows = []
    for row in reader:
        v = {k: s if k == "kv_type" else int(s) for k, s in row.items()}
        key = (v["kv_type"], v["context_tokens"], v["draft_max"])
        require(key in expected, "Unexpected setting")
        expected.remove(key)
        require(all(v[k] >= 0 for k in KEYS[1:]), "Negative count")
        require(
            v["model_bytes"] > 0
            and v["target_context_bytes"] > 0
            and v["target_compute_bytes"] > 0,
            "Empty target",
        )
        require(
            (v["draft_model_bytes"] > 0) == (mode == "separate")
            and (v["draft_compute_bytes"] > 0) == (mode != "off"),
            "Wrong draft",
        )
        require(
            v["shared_compute_bytes"]
            in (0, min(v["target_compute_bytes"], v["draft_compute_bytes"])),
            "Invalid overlap",
        )
        require(
            v["total_bytes"]
            == sum(v[k] for k in KEYS[4:10]) - v["shared_compute_bytes"],
            "Total mismatch",
        )
        rows.append(v)
    require(not expected, "Incomplete grid")
    return rows


def path_for(root, part):
    return root / Path(part["path"]).name


def measure(source, build, dest, pin):
    key = build["files"][0]["sha256"]
    checkpoint = dest / (key + ".json")
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_bytes())
        require(
            saved["pin"] == pin and saved["files"] == build["files"],
            "Changed plan checkpoint",
        )
        for group in saved["plans"]:
            validate(group["csv"], group["mode"])
        return saved
    saved = {"pin": pin, "files": build["files"], "plans": [], "excluded": []}
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp)
        first = prepare(source, build, folder)
        state = inspect([path_for(folder, p) for p in build["files"]])
        saved["block"] = state
        jobs = [("off", "off", "")]
        if state == "embedded":
            jobs.append(("embedded", "embedded", ""))
        elif state in ("none", "empty"):
            for part in source["drafts"]:
                draft = prepare(source, {"files": [part]}, folder)
                status = inspect([draft])
                if status != "draft":
                    saved["excluded"].append(
                        {"draft": part["path"], "reason": "directory " + status}
                    )
                else:
                    jobs.append(("separate", draft, part["path"]))
        else:
            saved["excluded"].append({"draft": "", "reason": "directory " + state})
        for mode, path, draft in jobs:
            proc = run(BINARY, first, path)
            if proc.returncode:
                error = proc.stderr.decode(errors="replace")
                status = (
                    "missing input embeddings"
                    if "tensor 'token_embd.weight' not found" in error
                    else "loader error"
                )
                saved["excluded"].append(
                    {
                        "draft": draft,
                        "reason": status,
                        "mode": mode,
                        "code": proc.returncode,
                    }
                )
                print(
                    source["repo"],
                    build["quant"],
                    mode,
                    draft,
                    "failed",
                    proc.returncode,
                    flush=True,
                )
                with (dest / (key + "-" + mode + "-" + Path(draft).stem + ".log")).open(
                    "xb"
                ) as f:
                    f.write(proc.stderr)
                continue
            data = proc.stdout.decode()
            validate(data, mode)
            saved["plans"].append({"mode": mode, "draft": draft, "csv": data})
    with checkpoint.open("x") as f:
        json.dump(saved, f)
    return saved


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    (WORK / "headers").mkdir(parents=True, exist_ok=True)
    folder = args.out
    if not args.resume:
        folder.mkdir()
    require(
        folder.is_dir()
        and not folder.is_symlink()
        and not (folder / "memory.csv").exists(),
        "Use a clean plan folder",
    )
    src = HERE / "sources.json"
    h = hashlib.sha256()
    for path in (src, BINARY, SCANNER, Path(__file__)):
        h.update(path.read_bytes())
    pin = h.hexdigest()
    rows = []
    exclusions = []
    for source in json.loads(src.read_bytes()):
        for v in source["variants"]:
            meta = {
                "repo_id": source["repo"],
                "revision": source["revision"],
                "quant": v["quant"],
                "file_bytes": sum(p["bytes"] for p in v["files"]),
            }
            data = measure(source, v, folder, pin)
            meta["block"] = data["block"]
            for plan in data["plans"]:
                for r in validate(plan["csv"], plan["mode"]):
                    rows.append(
                        {**meta, "mode": plan["mode"], "draft": plan["draft"], **r}
                    )
            exclusions.extend({**meta, **e} for e in data["excluded"])
            print(
                source["repo"].split("/")[0],
                v["quant"],
                data["block"],
                len(data["plans"]),
                "modes",
                len(rows),
                "cumulative plans",
                flush=True,
            )
    with (folder / "memory.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (folder / "exceptions.json").open("x") as f:
        json.dump(exclusions, f, indent=2)


if __name__ == "__main__":
    main()
