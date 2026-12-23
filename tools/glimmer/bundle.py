"""Bundle the Glimmer templates for llama-fit-params and verify the actual zipapp."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import templates
from measure import (
    HERE,
    LENGTHS,
    QUANTS,
    WORK,
    check,
    parse,
    record_path,
    unique,
)

ROOT = HERE.parents[1]
OUT = ROOT / "dist/which-gguf-glimmer.pyz"
MIB = 2**20


def pack(models):
    folder = WORK / "templates"
    folder.mkdir(exist_ok=True)
    records, paths = [], {}
    for build in models:
        parts = []
        for f in build["files"]:
            path, info = templates.template(f, folder)
            paths[info["template"]] = path
            parts.append({**f, **info})
        for item in (build, *build.get("mirrors", [])):
            records.append(
                {
                    "repo": item["repo"],
                    "revision": item["revision"],
                    "quant": item["quant"],
                    "limit": 1048576,
                    "architecture": "muse-glimmer",
                    "layers": 52,
                    "parts": [
                        {**p, **f} for p, f in zip(parts, item["files"], strict=True)
                    ],
                }
            )
    index = json.loads((ROOT / "docs/catalog.json").read_text())
    target = WORK / "gguf-templates.tar.xz"
    if not target.exists():
        templates.pack(index, records, paths, target)
    data = target.read_bytes()
    check(
        hashlib.sha256(data).hexdigest()
        == "af8e5982c774840e99972fb9a57276d60debc9dec2306368193202af85de71ad",
        "unexpected Glimmer archive (check the revision and compressor)",
    )
    source = (ROOT / "which_gguf_device.py").read_text()
    source, count = re.subn(
        r'(?m)^SHA256 = "[a-f0-9]{64}"$',
        f'SHA256 = "{hashlib.sha256(data).hexdigest()}"',
        source,
    )
    check(count == 1, "archive checksum")
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w") as archive:
        for name, payload in [
            ("__main__.py", source.encode()),
            (target.name, data),
            ("LICENSE", (ROOT / "LICENSE").read_bytes()),
        ]:
            entry = zipfile.ZipInfo(name)
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, payload)
    print(
        OUT.name,
        OUT.stat().st_size,
        hashlib.sha256(OUT.read_bytes()).hexdigest(),
        flush=True,
    )


def verify(build, values, n, k, v):
    kv = k if k == v else f"{k}/{v}"
    cmd = [
        sys.executable,
        OUT,
        build["repo"],
        "--quant",
        build["quant"],
        "--offline",
        "--gpu-layers",
        "0",
        "--context",
        str(n),
        "--kv",
        kv,
        "--json",
    ]
    reply = json.loads(subprocess.check_output(cmd, timeout=260))
    for field in ("repo", "revision", "quant"):
        check(reply[field] == build[field], field)
    check(reply["context_tokens"] == n and reply["kv_type"] == kv, "settings")
    (run,) = reply["runs"]
    rows = run["rows"]
    check(
        run["gpu_layers"] == "0" and not any(r["kind"] == "device" for r in rows),
        "device",
    )
    (host,) = (r for r in rows if r["kind"] == "host")
    extra = sum(r["model"] for r in rows if r["name"] == "CPU_REPACK")
    expected = values[k, v, n, "fit"]
    check(extra == expected["repacked"] // MIB, "repacked MiB")
    check(
        host["model"] == (expected["model"] - expected["repacked"]) // MIB, "host MiB"
    )
    for field in ("context", "compute"):
        check(host[field] == expected[field] // MIB, field)


def main():
    models = unique()
    check(len(models) == 59, "build count")
    complete = {record_path(b): parse(record_path(b).read_text()) for b in models}
    pack(models)
    checks = 0
    for i, build in enumerate(models):
        # Full grid for Meta. Mixed-cache 256K for every other build, including mirrors.
        cases = (
            [(n, k, v) for n in LENGTHS for k, v in QUANTS]
            if i == 0
            else [(262144, "q8_0", "q4_0")]
        )
        for item in (build, *build.get("mirrors", [])):
            for n, k, v in cases:
                verify(item, complete[record_path(build)], n, k, v)
                checks += 1
        print(i + 1, "verified", checks, flush=True)


if __name__ == "__main__":
    main()
