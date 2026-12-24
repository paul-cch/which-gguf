"""Reconcile each GGUF type and byte offset. Export a compact index and Parquet table."""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import io
import json
import math
import os
import re
import sys
import tarfile
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import which_gguf_device as device

DATA = ROOT / "data"
DOCS = ROOT / "docs"
ARCHIVE = DATA / device.PACK
TABLE = DATA / "tensor_layouts.parquet"
BROWSER = DOCS / "gguf-diff/layouts.bin"
SUMMARY = DATA / "tensor-layouts.json"
CATALOG = DOCS / "catalog.json"
MIXES = DOCS / "tensor-types.json"
TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
SCHEMA = pa.schema(
    [
        ("model", pa.string()),
        ("repo_id", pa.string()),
        ("revision", pa.string()),
        ("quant", pa.string()),
        ("architecture", pa.string()),
        ("part", pa.int16()),
        ("file_path", pa.string()),
        ("file_sha256", pa.string()),
        ("tensor_name", pa.string()),
        ("storage_type", pa.string()),
        *[(f"ne{i}", pa.int64()) for i in range(4)],
        ("elements", pa.int64()),
        ("tensor_bytes", pa.int64()),
        ("file_offset", pa.int64()),
    ]
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(
        obj, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode()


def archive():
    with tarfile.open(
        fileobj=io.BytesIO(device.verify(ARCHIVE.read_bytes())), mode="r:xz"
    ) as f:
        item = f.next()
        require(
            item and item.name == "manifest.json" and item.isfile(),
            "Missing template manifest",
        )
        return json.load(f.extractfile(item))


def layouts(folder, record, p, b, i):
    key = p["template"]
    data = gzip.decompress((folder / "directories" / (key + ".gz")).read_bytes())
    require(digest(data) == record["digests"][key], "Changed tensor log")
    head, *tensors = data.decode().splitlines()
    fields = head.split("\t")
    count, header, alignment, part, parts, total = map(int, fields[:6])
    require(
        len(fields) == 7
        and fields[6] in ([b["architecture"], "-"] if i else [b["architecture"]]),
        "Inconsistent architecture",
    )
    require(
        alignment > 0 and alignment & (alignment - 1) == 0 and part == i,
        "Invalid part number or alignment",
    )
    require(
        parts == len(b["parts"]) or (len(b["parts"]) == 1 and parts == 0),
        "Inconsistent shard count",
    )
    require(
        total in (-1, sum(x["tensors"] for x in b["parts"])),
        "Inconsistent declared tensor count",
    )
    require(count == len(tensors) == p["tensors"], "Inconsistent directory count")
    padding = p["header_bytes"] - header
    require(
        padding == 0 or (not count and 0 <= padding < alignment),
        "Changed template prefix",
    )
    start = p["bytes"] - p["payload_bytes"]
    require(
        24 <= start <= p["bytes"] and (not count or start % alignment == 0),
        "Invalid header",
    )
    info = []
    end = 0
    for line in tensors:
        name, kind, *values = line.split("\t")
        elements, offset, size, *rest = map(int, values)
        shape = tuple(rest[:4])
        block, stored = rest[4:]
        require(
            TOKEN.fullmatch(name) and re.fullmatch(r"[a-zA-Z0-9_]+", kind),
            "Unexpected tensor name or type",
        )
        require(
            len(shape) == 4 and min(shape) > 0 and math.prod(shape) == elements,
            "Invalid shape",
        )
        require(
            block > 0
            and stored > 0
            and shape[0] % block == 0
            and elements // block * stored == size,
            "Storage calculation failed",
        )
        require(
            offset == ((end + alignment - 1) // alignment) * alignment,
            "Unexpected offset",
        )
        end = offset + size
        info.append((name, shape, kind.upper(), block, stored, elements, size, offset))
    require(0 <= p["payload_bytes"] - end < alignment, "Unexpected file length")
    return (start, alignment, info)


class Bundle:
    def __init__(self):
        self.catalog = json.loads(CATALOG.read_bytes())
        self.mixes = json.loads(MIXES.read_bytes())
        self.by_id = {
            (s["repo"], s["revision"], b["quant"]): (s, b)
            for s in self.catalog["sources"]
            for b in s["variants"]
        }
        self.types = {}
        self.shapes = {}
        self.parts = {}
        self.builds = []
        self.tensors = 0
        self.entries = 0
        self.shards = 0
        self.written = set()

    def rows(self, folder):
        record = json.loads((folder / "summary.json").read_bytes())
        require(
            record["templates_sha256"] == device.SHA256 and not record["differences"],
            "Invalid template scan",
        )
        manifest = archive()
        require(
            all(manifest[k] == self.catalog[k] for k in ("snapshot", "llama_cpp")),
            "Snapshot mismatch",
        )
        for b in manifest["builds"]:
            repo, revision, quant = b["repo"], b["revision"], b["quant"]
            s, ref = self.by_id.pop((repo, revision, quant))
            files = [{k: p[k] for k in ("path", "bytes", "sha256")} for p in b["parts"]]
            require(
                files == ref["files"] and ref["architecture"] == b["architecture"],
                "File list changed",
            )
            names = set()
            types = collections.defaultdict(lambda: [0, 0, 0])
            tags = []
            for i, p in enumerate(b["parts"]):
                start, alignment, info = layouts(folder, record, p, b, i)
                entries = []
                key = p["sha256"]
                for name, shape, kind, block, stored, num, size, offset in info:
                    require(name not in names, "Duplicate tensor across shards")
                    names.add(name)
                    descriptor = (name, *shape)
                    shape_id = self.shapes.setdefault(descriptor, len(self.shapes))
                    bits = (kind, block, stored)
                    type_id = self.types.setdefault(bits, len(self.types))
                    require(type_id < 256, "Storage type dictionary overflow")
                    entries.append(shape_id * 256 + type_id)
                    totals = types[kind]
                    totals[0] += size
                    totals[1] += num
                    totals[2] += 1
                    self.tensors += 1
                    self.entries += num
                    yield (
                        s["name"],
                        repo,
                        revision,
                        quant,
                        b["architecture"],
                        i + 1,
                        p["path"],
                        key,
                        name,
                        kind,
                        *shape,
                        num,
                        size,
                        start + offset,
                    )
                self.shards += 1
                part = [start, alignment, p["bytes"], entries]
                require(
                    self.parts.setdefault(key, part) == part,
                    "Different directories for one hash",
                )
                tags.append([key, p["path"]])
            group = repo + ":" + quant
            expected = {k: v for k, *v in self.mixes[group]}
            require(
                types == expected
                and sum(v[1] for v in types.values()) == ref["parameters"],
                "Tensor table mismatch",
            )
            require(group not in self.written, "Duplicate repository and quantization")
            self.written.add(group)
            self.builds.append(
                [s["name"], repo, revision, quant, b["architecture"], tags]
            )
        require(
            not self.by_id and self.written == self.mixes.keys(), "Incomplete build set"
        )
        require(
            len({k[0] for k in self.types}) == len(self.types), "Ambiguous type sizes"
        )
        require(len(self.parts) == record["unique_files"], "Missing file")

    def index(self):
        return {
            "schema": 1,
            "snapshot": self.catalog["snapshot"],
            "types": list(self.types),
            "shapes": list(self.shapes),
            "parts": self.parts,
            "builds": self.builds,
        }

    def summary(self, index):
        return {
            "schema": 1,
            "snapshot": self.catalog["snapshot"],
            "llama_cpp": self.catalog["llama_cpp"],
            "catalog_sha256": digest(CATALOG.read_bytes()),
            "templates_sha256": device.SHA256,
            "mixes_sha256": digest(MIXES.read_bytes()),
            "uncompressed_index_sha256": digest(index),
            "builds": len(self.builds),
            "model_names": len({x[0] for x in self.builds}),
            "parts": self.shards,
            "unique_files": len(self.parts),
            "storage_types": len(self.types),
            "descriptors": len(self.shapes),
            "tensor_rows": self.tensors,
            "elements_including_repeats": self.entries,
        }


def groups(gen):
    chunk = []
    for row in gen:
        chunk.append(row)
        if len(chunk) == 49152:
            yield pa.Table.from_arrays(
                [
                    pa.array(col, type=field.type)
                    for col, field in zip(zip(*chunk), SCHEMA, strict=True)
                ],
                schema=SCHEMA,
            )
            chunk.clear()
    if chunk:
        yield pa.Table.from_arrays(
            [
                pa.array(col, type=field.type)
                for col, field in zip(zip(*chunk), SCHEMA, strict=True)
            ],
            schema=SCHEMA,
        )


def pack(path, model, folder):
    with pq.ParquetWriter(
        path, SCHEMA, compression="zstd", compression_level=7, write_statistics=True
    ) as writer:
        for i, chunk in enumerate(groups(model.rows(folder))):
            writer.write_table(chunk)
            if i % 5 == 4:
                print("Wrote", (i + 1) * 49152, "tensors", flush=True)


def run(args):
    folder = args.dirs
    model = Bundle()
    out = args.out
    paths = (
        [out / x.name for x in (TABLE, BROWSER, SUMMARY)]
        if out
        else [TABLE, BROWSER, SUMMARY]
    )
    table, browser, summary = paths
    if args.write:
        require(
            not any(p.exists() for p in paths),
            "Use a new --out folder or verify without --write.",
        )
        if out:
            out.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=table.parent) as tmp:
            stage = Path(tmp) / table.name
            pack(stage, model, folder)
            check = Bundle()
            verify(stage, check, folder)
            data = encode(model.index())
            require(encode(check.index()) == data, "Directory mismatch")
            with (
                browser.open("xb") as f,
                gzip.GzipFile(
                    filename="", mode="wb", fileobj=f, compresslevel=8, mtime=0
                ) as stream,
            ):
                stream.write(data)
            require(
                gzip.decompress(browser.read_bytes()) == data,
                "Compressed index mismatch",
            )
            with summary.open("x") as f:
                json.dump(model.summary(data), f, indent=2)
                f.write("\n")
            os.link(stage, table)
    else:
        verify(table, model, folder)
        data = encode(model.index())
        require(data == gzip.decompress(browser.read_bytes()), "Browser data mismatch")
        require(
            json.loads(summary.read_bytes()) == model.summary(data), "Summary mismatch"
        )
    print(
        "Verified",
        len(model.builds),
        "builds,",
        model.tensors,
        "records,",
        len(model.parts),
        "files",
    )
    print(
        "Parquet, index, compressed bytes",
        table.stat().st_size,
        len(data),
        browser.stat().st_size,
    )


def verify(table, model, folder):
    actual = pq.ParquetFile(table)
    require(actual.schema_arrow.equals(SCHEMA), "Schema mismatch")
    for x, y in zip(
        actual.iter_batches(batch_size=49152, use_threads=False),
        groups(model.rows(folder)),
        strict=True,
    ):
        require(pa.Table.from_batches([x]).equals(y), "Tensor mismatch")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dirs", type=Path, required=True, help="Directory from scan.py")
    cli.add_argument(
        "--write",
        action="store_true",
        help="Create all three exports and read them back",
    )
    cli.add_argument("--out", type=Path, help="Write to a separate directory")
    run(cli.parse_args())
