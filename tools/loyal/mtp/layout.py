"""Derive the Loyal MTP header edits and checksums from two pinned public GGUFs."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import gguf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recipe import BLOCK, string_field

BASE_SHA = "a1affbb388bcb199bb728271bf091f2bc1dba11fe6da183c06ccc01dcb0a3b1f"
DRAFT_SHA = "98a72f16e648f77e15b3dcfc7828702e2211f05b95777cb27dc85cb87e621db4"
MERGED_SHA = "e0bd18e63f0930f6714c7443fc4784244367e18b1cc11a4292220f566ae2d205"
NAME = "Loyal-6GB-TQ1_0-MTP.gguf"
TEXT = {
    "general.name": "Loyal 6GB TQ1_0 with Qwen3.8 MTP",
    "general.description": (
        "Which GGUF? folded the signs into the Loyal 6GB weights and attached the "
        "Q4_0 prediction block from ggml-org/Qwen3.8-27B-GGUF. The draft reuses the "
        "Loyal embedding and output matrices."
    ),
}
ROOT = Path(__file__).resolve().parents[3]
BASE_RECIPE = ROOT / "docs/loyal-6gb/recipe.json"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def end(field):
    return int(field.offset + sum(part.nbytes for part in field.parts))


def read_gguf(path):
    # Keep one large tokenizer in gguf-py at a time.
    r = gguf.GGUFReader(path)
    require(
        r.alignment == 32 and r.byte_order == "I",
        "Unexpected GGUF alignment or endianness",
    )
    header = bytes(r.data[: r.data_offset])
    fields = {
        name: (int(f.offset), end(f))
        for name, f in r.fields.items()
        if not name.startswith("GGUF.")
    }
    tensors = {}
    cursor = len(header)
    for t in r.tensors:
        require(
            t.name not in tensors and int(t.data_offset) == cursor,
            "Unexpected tensor offsets",
        )
        tensors[t.name] = (cursor, int(t.n_bytes), int(t.field.offset), end(t.field))
        cursor += int(t.n_bytes)
    require(cursor == path.stat().st_size, "Trailing bytes")
    return header, fields, tensors


def build(base, draft):
    require(sha(base) == BASE_SHA and sha(draft) == DRAFT_SHA, "Use the pinned GGUFs")
    source = json.loads(BASE_RECIPE.read_bytes())
    header, fields, tensors = read_gguf(base)
    aux, keys, extra = read_gguf(draft)
    require(
        len(header) == source["data"] and source["output"] == BASE_SHA, "Wrong recipe"
    )
    for key, (a, b) in fields.items():
        if key.startswith(("qwen35.", "tokenizer.")):
            x, y = keys[key]
            require(header[a:b] == aux[x:y], f"Mismatched metadata {key}")
    require(len(tensors) == 851 and len(extra) == 18, "Unexpected tensor count")
    require(
        set(tensors) & set(extra)
        == {"token_embd.weight", "output.weight", "output_norm.weight"},
        "Unexpected shared tensors",
    )

    # The MTP graph prefers a block-local tensor in each of these three
    # positions. The pinned Q4_0 block supplies only its own normalization.
    overrides = {
        name
        for name in extra
        if name.startswith(("blk.64.nextn.shared_head_", "blk.64.nextn.embed_tokens."))
    }
    require(
        overrides == {"blk.64.nextn.shared_head_norm.weight"},
        "Unexpected head overrides",
    )

    # The trunk already declares 64 decoding blocks plus one NextN block.
    # All tensor offsets in GGUF are relative to the start of the data area.
    edits = [(8, 24, struct.pack("<QQ", len(tensors) + 15, len(fields)))]
    for name, value in TEXT.items():
        edits.append((*fields[name], string_field(name, value)))
    records = bytearray()
    start = extra["blk.64.attn_k.weight"][0]
    offset = base.stat().st_size - len(header)
    count = 0
    for name, (address, length, a, b) in extra.items():
        if name in tensors:
            require(address < start, "Non-contiguous prediction block")
            continue
        require(
            address >= start and name.startswith("blk.64."),
            "Unexpected prediction tensor",
        )
        records += aux[a : b - 8] + struct.pack("<Q", offset)
        offset += length
        count += 1
    require(count == 15 and start == 1_441_288_768, "Unexpected prediction block")
    last = max(entry[3] for entry in tensors.values())
    require(not any(header[last:]), "Nonzero padding")
    size = last + len(records) + sum(len(payload) - (b - a) for a, b, payload in edits)
    edits.append((last, len(header), bytes(records) + bytes(-size % 32)))
    new = header
    for a, b, payload in sorted(edits, reverse=True):
        new = new[:a] + payload + new[b:]
    require(len(new) % 32 == 0, "Misaligned output")

    # Match the exact chunk boundaries of the existing sign-folding converter.
    first_size = BLOCK - source["header"] + len(header)
    merged = hashlib.sha256(new)
    with base.open("rb") as stream:
        first = stream.read(first_size)
        require(
            hashlib.sha256(first).hexdigest() == source["blocks"][0][1],
            "Bad first chunk",
        )
        first_out = hashlib.sha256(new + first[len(header) :]).hexdigest()
        merged.update(first[len(header) :])
        while chunk := stream.read(BLOCK):
            merged.update(chunk)
    blocks = []
    patch = hashlib.sha256()
    with draft.open("rb") as stream:
        stream.seek(start)
        while chunk := stream.read(BLOCK):
            blocks.append(hashlib.sha256(chunk).hexdigest())
            patch.update(chunk)
            merged.update(chunk)
    require(merged.hexdigest() == MERGED_SHA, "Unexpected combined model")
    return {
        "name": NAME,
        "base": BASE_SHA,
        "draft": DRAFT_SHA,
        "start": start,
        "end": draft.stat().st_size,
        "edits": [[a, b, data.hex()] for a, b, data in sorted(edits)],
        "data": len(new),
        "first": first_out,
        "blocks": blocks,
        "patch": patch.hexdigest(),
        "size": len(new) + offset,
        "output": merged.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("draft", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.base, args.draft), indent=2))


if __name__ == "__main__":
    main()
