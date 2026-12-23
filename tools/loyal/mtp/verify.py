"""Compare each tensor and field of an MTP build with the two source GGUFs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import gguf
from layout import BASE_SHA, DRAFT_SHA, MERGED_SHA, require, sha


def read(path):
    reader = gguf.GGUFReader(path)
    fields = {}
    for key, field in reader.fields.items():
        # Include the field type as well as the decoded value. Do not retain
        # large arrays, tensor views or a reference to the mmap.
        start = field.offset
        after = (
            field.parts[-1].ctypes.data
            - reader.data.ctypes.data
            + field.parts[-1].nbytes
        )
        fields[key] = hashlib.sha256(reader.data[start:after]).digest()
    tensors = {}
    here = int(reader.data_offset)
    for tensor in reader.tensors:
        name = tensor.name
        require(
            name not in tensors and here == int(tensor.data_offset), "Bad directory"
        )
        size = int(tensor.n_bytes)
        tensors[name] = (
            tensor.tensor_type.name,
            tuple(map(int, tensor.shape)),
            size,
            here,
        )
        here += size
    require(here == path.stat().st_size, "Trailing bytes")
    return fields, tensors


def compare(src, dst, size):
    digest = hashlib.sha256()
    while size:
        take = min(4 << 20, size)
        a = src.read(take)
        b = dst.read(take)
        require(len(a) == take and a == b, "Tensor data differs")
        digest.update(b)
        size -= take
    return digest.hexdigest()


def verify(base, draft, result, manifest):
    require(sha(base) == BASE_SHA and sha(draft) == DRAFT_SHA, "Unexpected input file")
    merged_sha = sha(result)
    require(merged_sha == MERGED_SHA, "Unexpected combined digest")
    source, a = read(base)
    _, b = read(draft)
    combined, c = read(result)
    changed = {k for k in source if combined.get(k) != source[k]}
    require(
        source.keys() == combined.keys()
        and changed == {"GGUF.tensor_count", "general.name", "general.description"},
        "Unexpected metadata changes",
    )
    extra = b.keys() - a.keys()
    require(
        c.keys() == a.keys() | extra
        and len(a) == 851
        and len(extra) == 15
        and all(k.startswith("blk.64.") for k in extra),
        "Unexpected tensor names",
    )
    require(manifest.keys() == c.keys(), "Incomplete digest list")
    with base.open("rb") as left, draft.open("rb") as right, result.open("rb") as out:
        for name, target in c.items():
            entry, stream = (b[name], right) if name in extra else (a[name], left)
            require(entry[:3] == target[:3], "Tensor type or shape differs")
            stream.seek(entry[3])
            out.seek(target[3])
            require(compare(stream, out, entry[2]) == manifest[name], "Digest mismatch")
    return {
        "combined_bytes": result.stat().st_size,
        "equal_tensor_bytes": sum(t[2] for t in c.values()),
        "prediction_tensor_bytes": sum(b[k][2] for k in extra),
        "prediction_tensors": len(extra),
        "sha256": merged_sha,
        "target_tensor_bytes": sum(t[2] for t in a.values()),
        "target_tensors": len(a),
        "unchanged_metadata": sum(
            not k.startswith("GGUF.") and k not in changed for k in source
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "draft", "merged"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    evidence = Path(__file__).resolve().parents[3] / "data"
    manifest = json.loads((evidence / "loyal-mtp-tensors.json").read_bytes())
    summary = verify(args.base, args.draft, args.merged, manifest)
    require(
        summary == json.loads((evidence / "loyal-mtp-verification.json").read_bytes()),
        "Totals differ",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
