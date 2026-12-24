"""Build the Pack of Pups release manifest, audit summary and paired CPU plans."""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from collect import parse_plan, prepare

REPO = "paulccg/Pack-of-Pups-IQ2_XS-GGUF"
ORIGINAL = "LoyalAI/Pack-of-Pups"
BASE = "0fd0bfd5114e9bb85a1423a2908c6eac22ccdc66"
SOURCE_MANIFEST = "ba793eeceadd148d380ef3508f729cffa56b3bbf9aac36b3d57ad579f739123e"
SHARDS = (1871985184, 9646908224, 4480100544)
MODEL = "Pack-of-Pups-IQ2_XS-Mix"
ENGINE = "5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098"
ARCHITECTURE = {
    "architecture": "qwen4exp",
    "layers": 40,
    "parameters": 55518065792,
    "context_limit": 1048576,
    "lazy_bytes": 4480100352,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def describe(trunk):
    values = trunk["shared"]
    by_type = collections.defaultdict(list)
    for row in values.values():
        by_type[row["kind"]].append(row)
    counts = {k: len(v) for k, v in by_type.items()}
    require(
        counts == {"F32": 355, "Q4_K": 343, "Q5_K": 20, "Q6_K": 23, "Q8_0": 20},
        "Unexpected shared tensors",
    )
    require(
        sum(math.prod(x["shape"]) for x in values.values()) == 2825352320,
        "Shared weight count",
    )
    require(
        sum(row["bytes"] for row in values.values()) == 1860989440, "Shared byte count"
    )
    stats = {}
    for kind, group in sorted(by_type.items()):
        error = math.fsum(item["squared_error"] for item in group)
        energy = math.fsum(item["energy"] for item in group)
        require(
            0 <= error < energy and math.isfinite(energy),
            "Invalid shared weight distortion",
        )
        stats[kind] = {
            "tensors": len(group),
            "bytes": sum(r["bytes"] for r in group),
            "values": sum(math.prod(x["shape"]) for x in group),
            "with_importance": sum(x["imatrix"] for x in group),
            "squared_error_ratio": error / energy,
        }
    require(stats["F32"]["squared_error_ratio"] == 0, "F32 changed")
    return stats


def audit(w):
    trunk, experts, table = (
        read(w / (name + ".json")) for name in ("trunk", "experts", "table")
    )
    shared, expert, reverse = (
        read(w / (name + ".json"))
        for name in ("shared-audit", "experts-audit", "reverse")
    )
    matrices = read(HERE / "imatrices.json")
    manifest = w / "in/SHA256SUMS"
    require(
        digest(manifest)
        == SOURCE_MANIFEST
        == experts["inputs"]["manifest"]
        == reverse["source_manifest_sha256"],
        "Source manifest changed",
    )
    require(
        trunk["revision"]
        == experts["inputs"]["revision"]
        == table["inputs"]["revision"]
        == BASE,
        "Source revision changed",
    )
    require(
        trunk["imatrix"] == matrices["unsloth"]["sha256"]
        and experts["inputs"]["matrices"]
        == {k: v["sha256"] for k, v in matrices.items()},
        "Matrix changed",
    )
    pins = {line[66:]: line[:64] for line in manifest.read_text().splitlines()}
    require(
        len(table["shards"]) == reverse["matched_originals"] == 128,
        "Lookup shard count",
    )
    require(
        reverse["values"] == table["verified_values"] == 20480458752
        and reverse["rows"] == 160003584,
        "Lookup size",
    )
    for j, item in enumerate(table["shards"]):
        require(item["input"] == pins[f"lookup/{j:03}.tern"], "Mismatched lookup input")
    require(
        shared["token_ids"] == 248320
        and shared["source_tensors"] == 891
        and shared["f32_tensors"] == 355
        and shared["quantized_tensors"] == 406
        and shared["sampled_rows"] > 0,
        "Incomplete shared audit",
    )
    require(
        expert["checked_slices"] == len(experts["finished"]) == 480
        and expert["sampled_rows"] == 4320
        and expert["sampled_values"] == 6635520
        and expert["max_dense_abs_difference"] < 1e-5,
        "Expert audit",
    )
    require(
        set(expert["error_by_projection"]) == {"down", "up", "gate"},
        "Missing projection",
    )
    for file, h in [
        *trunk["source"].items(),
        *experts["inputs"]["source"].items(),
        ("table.py", table["inputs"]["script"]),
    ]:
        require(
            file == Path(file).name and digest(HERE / file) == h, "Changed source file"
        )
    require(
        table["inputs"]["kernel"] == experts["inputs"]["kernel"]
        and table["inputs"]["ggml"] == experts["inputs"]["library"],
        "Quantization library changed",
    )
    cases = (trunk, experts, table)
    files = []
    for i, (part, proof, size) in enumerate(
        zip(
            cases,
            [shared["sha256"], expert["sha256"], reverse["split_sha256"]],
            SHARDS,
            strict=True,
        ),
        1,
    ):
        p = w / f"{MODEL}-{i:05d}-of-00003.gguf"
        require(
            not p.is_symlink()
            and p.stat().st_size == size == part["bytes"]
            and digest(p) == part["sha256"] == proof,
            "File mismatch " + p.name,
        )
        files.append({"path": p.name, "bytes": size, "sha256": proof})
    require(
        sum(SHARDS) == trunk["total_bytes"] == 15998993952, "Unexpected combined size"
    )
    model = {"repo": REPO, "quant": "IQ2_XS-Mix", "files": files}
    peer = read(HERE / "q2-k.json")
    require(
        peer["revision"] == "364d0f8aa8e71092dfddc8c2fe13369fb9beda31"
        and len(peer["files"]) == 4
        and sum(f["bytes"] for f in peer["files"]) == 18641659520,
        "Wrong peer",
    )
    inputs = {
        "base": {"repo": ORIGINAL, "revision": BASE, "sha256sums": SOURCE_MANIFEST},
        "matrices": matrices,
        "llama_cpp": ENGINE,
        "models": {"iq2_mix": model, "q2_k": peer},
        **ARCHITECTURE,
    }
    proof = {
        "shared": shared,
        "experts": expert,
        "lookup": reverse,
        "shared_by_type": describe(trunk),
        "source": {
            **trunk["source"],
            **experts["inputs"]["source"],
            "table.py": table["inputs"]["script"],
        },
        "kernel": experts["inputs"]["kernel"],
        "ggml": experts["inputs"]["library"],
    }
    return inputs, proof


def measure(binary, path):
    run = subprocess.run(
        ["prlimit", "--as=4294967296", "--cpu=90", "--core=0", "--", binary, path],
        capture_output=True,
        timeout=240,
        check=True,
    )
    data = parse_plan(run.stdout.decode())
    plans = data.pop("plans")
    require(data == ARCHITECTURE, "Wrong model layout")
    require(
        {(kv, n) for kv, n, *_ in plans}
        == {(k, 2**p) for p in range(11, 19) for k in ("f16", "q8_0", "q4_0")},
        "Incomplete plans",
    )
    return plans


def memory(manifest, binary, w, peer_path):
    models = manifest["models"]
    rows = []
    for name, m in models.items():
        first = peer_path if name == "q2_k" else w / m["files"][0]["path"]
        size = sum(f["bytes"] for f in m["files"])
        for kv, n, weights, context, compute, repack in measure(binary, first):
            require(
                weights == {"iq2_mix": 15987988992, "q2_k": 18630654464}[name],
                "Unexpected weight allocation",
            )
            rows.append(
                {
                    "variant": name,
                    "cache": kv,
                    "context_tokens": n,
                    "file_bytes": size,
                    "model_bytes": weights,
                    "lazy_bytes": manifest["lazy_bytes"],
                    "repack_bytes": repack,
                    "context_bytes": context,
                    "compute_bytes": compute,
                    "total_bytes": weights + context + compute,
                }
            )
    require(len(rows) == 48, "Incomplete paired plans")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--planner", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    peer = parser.add_mutually_exclusive_group(required=True)
    peer.add_argument(
        "--peer", type=Path, help="Local directory containing the four Q2_K files"
    )
    peer.add_argument(
        "--fetch-headers",
        action="store_true",
        help="Fetch only the four pinned Q2_K headers for the planner",
    )
    args = parser.parse_args()
    os.umask(0o077)
    require(not args.out.exists(), "Use a new report directory")
    manifest, summary = audit(args.build)
    m = manifest["models"]["q2_k"]
    with tempfile.TemporaryDirectory(dir=args.build) as scratch:
        if args.fetch_headers:
            first = prepare(m, m, Path(scratch))
        else:
            for file in m["files"]:
                p = args.peer / file["path"]
                require(
                    p.stat().st_size == file["bytes"] and digest(p) == file["sha256"],
                    p.name,
                )
            first = args.peer / m["files"][0]["path"]
        rows = memory(manifest, args.planner, args.build, first)
    args.out.mkdir()
    for name, data in (("pack-of-pups", manifest), ("pack-of-pups-audit", summary)):
        with (args.out / (name + ".json")).open("x") as f:
            json.dump(data, f, sort_keys=True, allow_nan=False, indent=2)
            f.write("\n")
    with (args.out / "pack-of-pups-memory.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (args.out / "SHA256SUMS").open("x") as f:
        for record in manifest["models"]["iq2_mix"]["files"]:
            print(record["sha256"], record["path"], sep="  ", file=f)


if __name__ == "__main__":
    main()
