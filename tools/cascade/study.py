"""Compare pinned Cascade 3 GGUF prompts with the corrected NVIDIA reference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import quote

from reference import HERE, cases

INVENTORY = json.loads((HERE / "sources.json").read_bytes())
ORACLE = "45e9f75687ce3df52a931e933596fb64bbd7397bb90db191de6a2f87e43f7afe"
FLAG = "tokenizer.ggml.add_bos_token"
OVERRIDE = f"{FLAG}=bool:false"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def token_hash(ids):
    return sha(struct.pack(f"<{len(ids)}I", *ids))


def download(build, part):
    """Request only the prefix through the tensor directory, including its padding."""
    size = part["header_bytes"]
    require(24 <= size <= 8 * 2**20, "Invalid header length")
    url = f"https://huggingface.co/{build['repo']}/resolve/{build['revision']}/{quote(part['path'])}"
    request = urllib.request.Request(
        url, headers={"Range": f"bytes=0-{size - 1}", "Accept-Encoding": "identity"}
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        require(
            response.status == 206
            and response.headers.get("Content-Range")
            == f"bytes 0-{size - 1}/{part['bytes']}",
            "The Hub did not return the requested byte range",
        )
        return response.read(size + 1)


def fixture(folder, build, fetch):
    """Write disposable sparse files with the original metadata and no weights."""
    paths = []
    for part in build["parts"]:
        data = fetch(build, part)
        require(
            sha(data) == part["header_sha256"] and len(data) == part["header_bytes"],
            "Header differs from the frozen source",
        )
        path = folder / Path(part["path"]).name
        with path.open("xb") as file:
            file.write(data)
            file.truncate(part["bytes"])
        require(
            path.stat().st_blocks * 512 <= len(data) + 65536, "Expected a sparse file"
        )
        paths.append(path)
    return paths


def check_sparse(folder, min_free):
    require(shutil.disk_usage(folder).free > min_free, "Insufficient free disk space")
    with tempfile.TemporaryFile(dir=folder) as f:
        f.truncate(8 * 2**20)
        require(
            os.fstat(f.fileno()).st_blocks * 512 <= 65536, "Use a sparse filesystem"
        )


def mark(header, key, kind):
    # Only use on the hash-matched headers with these known keys.
    prefix = struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", kind)
    require(header.count(prefix) == 1, f"Expected exactly one {key}")
    return header.index(prefix) + len(prefix)


def identify(header):
    pos = mark(header, FLAG, 7)
    require(header[pos] in (0, 1), "Invalid BOS setting")
    at = mark(header, "tokenizer.chat_template", 8)
    length = struct.unpack_from("<Q", header, at)[0]
    template = header[at + 8 : at + 8 + length]
    require(0 < length == len(template) <= 200000, "Invalid template length")
    return {
        "offset": pos,
        "add_bos": bool(header[pos]),
        "template_sha256": sha(template),
        "template_bytes": length,
        "other_header_sha256": sha(
            header[:pos] + bytes([1 - header[pos]]) + header[pos + 1 :]
        ),
    }


def render(binary, first, inputs, override):
    cmd = ["prlimit", "--as=2147483648", "--cpu=90", "--core=0", "--", binary, first]
    if override:
        cmd += ["--override-kv", OVERRIDE]
    result = subprocess.run(
        cmd, input=inputs, capture_output=True, check=True, timeout=240
    )
    metadata, *actual = map(json.loads, result.stdout.splitlines())
    return metadata, actual


def score(expected, observed):
    if observed.get("rejected"):
        return "rejected", None
    ids = observed["tokens"]
    require(ids and all(0 <= token < 131072 for token in ids), "Unexpected token ID")
    if observed["prompt"] != expected["prompt"]:
        status = "render"
    elif ids == expected["tokens"]:
        status = "match"
    elif ids == [1, *expected["tokens"]]:
        status = "extra_bos"
    else:
        status = "other"
    return status, token_hash(ids)


def run(binary, reference, folder, builds, fetch, min_free):
    require(sha(reference.read_bytes()) == ORACLE, "Unexpected NVIDIA prompt reference")
    records = json.loads(reference.read_bytes())
    prompts = list(cases())
    require(
        [n for n, _ in prompts] == [r["name"] for r in records], "Different prompts"
    )
    payload = b"".join(
        (json.dumps(body, ensure_ascii=False) + "\n").encode() for _, body in prompts
    )
    expected = [
        {
            "case": r["name"],
            "tokens": len(r["tokens"]),
            "sha256": token_hash(r["tokens"]),
            "with_bos_sha256": token_hash([1, *r["tokens"]]),
        }
        for r in records
    ]
    results, streams = [], []
    check_sparse(folder, min_free)
    for index, build in enumerate(builds, 1):
        require(shutil.disk_usage(folder).free > min_free, "Free space reserve reached")
        with tempfile.TemporaryDirectory(dir=folder) as name:
            first, *_ = fixture(Path(name), build, fetch)
            with first.open("rb") as file:
                details = identify(file.read(build["parts"][0]["header_bytes"]))
            record = {"file": build["parts"][0]["sha256"], **details}
            for mode in ("original", "override"):
                metadata, outputs = render(binary, first, payload, mode == "override")
                require(
                    metadata["template_bytes"] == details["template_bytes"],
                    "Template changed",
                )
                require(
                    metadata["bos"] == (details["add_bos"] and mode == "original"),
                    "Effective BOS setting differs",
                )
                scores = [
                    list(score(a, b)) for a, b in zip(records, outputs, strict=True)
                ]
                stream = {**metadata, "scores": scores}
                if stream not in streams:
                    streams.append(stream)
                record[mode] = streams.index(stream)
        results.append(record)
        if index % 10 == 0:
            print(index, "of", len(builds), "builds", flush=True)
    return {
        "reference_sha256": ORACLE,
        "cases": expected,
        "distinct_sequences": len({r["sha256"] for r in expected}),
        "streams": streams,
        "results": results,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binary", required=True, type=Path)
    cli.add_argument("--reference", required=True, type=Path)
    cli.add_argument(
        "--temp", required=True, type=Path, help="local sparse filesystem on Linux"
    )
    cli.add_argument("--out", required=True, type=Path, help="new report file")
    cli.add_argument(
        "--only", metavar="SHA256", help="limit to one model by first-file SHA-256"
    )
    cli.add_argument("--reserve-mib", type=int, default=512)
    cli.add_argument("--fetch-headers", action="store_true", required=True)
    args = cli.parse_args()
    require(not args.out.exists(), "Use a new report file")
    require(args.reserve_mib >= 32, "Reserve at least 32 MiB to hold a header")
    selected = INVENTORY["builds"]
    if args.only:
        selected = [b for b in selected if b["parts"][0]["sha256"] == args.only]
        require(len(selected) == 1, "Unknown first file")
    report = run(
        args.binary.resolve(),
        args.reference,
        args.temp,
        selected,
        download,
        args.reserve_mib * 2**20,
    )
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(
        len(report["results"]), "builds,", len(report["streams"]), "different results"
    )


if __name__ == "__main__":
    main()
