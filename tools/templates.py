"""Build a weight-free archive and compare its CPU plans with the original snapshot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

from collect import MIB, PLANNER, ROOT, WORK, command, parse_plan


def save_json(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(value, out)
    Path(out.name).replace(path)


def template(part, folder):
    header = WORK / "headers" / part["sha256"]
    if not header.is_file():
        raise FileNotFoundError("Run the full collector first")
    out = folder / (part["sha256"] + ".template")
    meta = out.with_suffix(".json")
    if meta.is_file() and out.is_file():
        known = json.loads(meta.read_text())
        if (known["template"] == hashlib.sha256(out.read_bytes()).hexdigest()
                and known["header_bytes"] == out.stat().st_size
                and known["payload_bytes"] == part["bytes"] - header.stat().st_size):
            return out, known
    p = subprocess.run(
        ["prlimit", f"--as={1536 * MIB}", "--cpu=30", "--core=0", "--", WORK / "shape", header, out],
        timeout=45, capture_output=True, check=True, text=True,
    )
    count, vocab, old, size = map(int, p.stdout.split())
    if not (old == header.stat().st_size <= part["bytes"] and size == out.stat().st_size <= 4 * MIB):
        raise ValueError("Invalid metadata length")
    info = {
        "template": hashlib.sha256(out.read_bytes()).hexdigest(),
        "header_bytes": size,
        "payload_bytes": part["bytes"] - old,
        "tensors": count,
        "vocab_count": vocab,
    }
    save_json(meta, info)
    return out, info


def check_build(build, paths, parts, folder):
    identity = "|".join(f["sha256"] for f in build["files"])
    digest = hashlib.sha256(identity.encode()).hexdigest()
    original = json.loads((WORK / "plans" / (digest + ".json")).read_text())
    inputs = json.dumps(parts, sort_keys=True).encode()
    checked = folder / ("checked-" + hashlib.sha256(inputs).hexdigest() + ".json")
    if checked.is_file() and json.loads(checked.read_text()) == original:
        return len(original["plans"])
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        first = None
        for i, part in enumerate(parts, 1):
            suffix = f"-{i:05d}-of-{len(parts):05d}" if len(parts) > 1 else ""
            file = Path(tmp) / ("sizing" + suffix + ".gguf")
            first = first or file
            with file.open("wb") as stream:
                stream.write(paths[part["template"]].read_bytes())
                stream.truncate(part["header_bytes"] + part["payload_bytes"])
        p = subprocess.run(
            command(first), capture_output=True, timeout=90, check=True, text=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
    actual = parse_plan(p.stdout)
    if actual != original:
        raise ValueError(f"Different memory plan for {build['files'][0]['path']}")
    save_json(checked, actual)
    return len(original["plans"])


def add(archive, name, data):
    item = tarfile.TarInfo(name)
    item.size = len(data)
    item.mode = 0o644
    archive.addfile(item, io.BytesIO(data))


def pack(index, builds, paths, out):
    manifest = {
        "schema": 1, "snapshot": index["snapshot"], "llama_cpp": index["llama_cpp"],
        "purpose": "Sizing only. No weights or original vocabulary.", "builds": builds,
    }
    encoded = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode()
    with tarfile.open(out, "w:xz", format=tarfile.USTAR_FORMAT, preset=6) as archive:
        add(archive, "manifest.json", encoded)
        add(archive, "LICENSE.md", (ROOT / "data/LICENSE.md").read_bytes())
        for sha, path in paths.items():
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError("Template changed while building archive")
            add(archive, "templates/" + sha, raw)
    print(out.name, out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest())


def create(index, folder):
    builds, rows = [], []
    files, paths, checks = {}, {}, {}
    for source in index["sources"]:
        for v in source["variants"]:
            parts = []
            for f in v["files"]:
                if f["sha256"] not in files:
                    path, info = template(f, folder)
                    files[f["sha256"]] = info
                    paths[info["template"]] = path
                parts.append({**f, **files[f["sha256"]]})
            key = tuple(f["sha256"] for f in parts)
            if key not in checks:
                checks[key] = check_build(v, paths, parts, folder)
            builds.append({
                "repo": source["repo"], "revision": source["revision"], "quant": v["quant"],
                "layers": v["layers"], "architecture": v["architecture"], "limit": v["context_limit"],
                "parts": parts,
            })
            rows.append([
                source["repo"], source["revision"], v["quant"], v["architecture"],
                len(parts), sum(f["header_bytes"] for f in parts), sum(f["bytes"] for f in parts),
                checks[key], "|".join(f["template"] for f in parts),
            ])
            if len(builds) % 100 == 0:
                print(len(builds), "builds checked", flush=True)
    if len(builds) != index["counts"]["builds"] or sum(r[7] for r in rows) != index["counts"]["plans"]:
        raise ValueError("Incomplete set of checked templates")
    return builds, paths, rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "data")
    cli.add_argument("--resume", action="store_true", help="Cache verified intermediate files in WORKDIR")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    index = json.loads((ROOT / "docs/catalog.json").read_text())
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp)
        if args.resume:
            signature = hashlib.sha256()
            for f in (Path(__file__), ROOT / "tools/collect.py", PLANNER, WORK / "shape", ROOT / "docs/catalog.json"):
                signature.update(f.read_bytes())
            folder = WORK / "templates" / signature.hexdigest()
            folder.mkdir(parents=True, exist_ok=True)
        builds, paths, rows = create(index, folder)
        pack(index, builds, paths, args.out / "gguf-templates.tar.xz")
        with (args.out / "template-checks.csv").open("w", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(["repo_id", "revision", "quant", "architecture", "parts", "template_bytes",
                             "file_bytes", "matching_plans", "template_sha256s"])
            writer.writerows(rows)


if __name__ == "__main__":
    main()
