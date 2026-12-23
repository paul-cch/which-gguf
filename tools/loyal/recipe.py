"""Describe the exact edits needed to run the published Loyal 6GB file in llama.cpp."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path

import gguf

REPO = "LoyalAI/loyal-6gb"
REV = "5a1e0aadca6e25468146e0ef18e1f191102de693"
SHA = "fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079"
HEADER = "80b8f38d0ecda0b0f2c61c8d89c2ead5e20789ed6211e0ee2956c9ebe569a8de"
SIZE = 6_163_839_520
BLOCK = 16 * 1024**2
BASIS = "prism.hadamard."
NAME = "Loyal-6GB-TQ1_0.gguf"
TEXT = {
    "general.name": "Loyal 6GB TQ1_0 for llama.cpp",
    "general.description": (
        "Which GGUF? folded the post-Hadamard signs into the ternary columns "
        "of LoyalAI/loyal-6gb. The TQ1_0 scales and chat template are unchanged."
    ),
    "general.license": "apache-2.0",
    "general.source.url": f"https://huggingface.co/{REPO}/tree/{REV}",
    "general.source.huggingface.repository": REPO,
    BASIS + "sign_mode": "identity",
}
REMOVE = (BASIS + "sign_widths", BASIS + "sign_values")


def pack_string(s):
    data = s.encode()
    return struct.pack("<Q", len(data)) + data


def string_field(key, value):
    return pack_string(key) + struct.pack("<I", 8) + pack_string(value)


def describe(source):
    if source.stat().st_size != SIZE:
        raise ValueError(f"Expected {SIZE:,} bytes")
    r = gguf.GGUFReader(source)
    raw = bytes(r.data[: r.data_offset])
    if hashlib.sha256(raw).hexdigest() != HEADER:
        raise ValueError("This is not the supported Loyal 6GB header")
    if r.get_field(BASIS + "sign_mode").contents() != "explicit-post":
        raise ValueError("Expected signs after the Hadamard transform")
    fields = {k: v for k, v in r.fields.items() if not k.startswith("GGUF.")}
    widths = fields[REMOVE[0]].contents()
    signs = fields[REMOVE[1]].contents()
    if (
        widths != [5120, 6144, 17408]
        or len(signs) != sum(widths)
        or set(signs) != {-1, 1}
    ):
        raise ValueError("Unexpected sign map")
    sign_data = fields[REMOVE[1]].offset + 8 + len(REMOVE[1]) + 4 + 4 + 8
    if list(struct.unpack_from(f"<{len(signs)}i", raw, sign_data)) != signs:
        raise ValueError("Invalid sign offset")

    folded = set(fields[BASIS + "weight_names"].contents())
    ranges = []
    end = int(r.data_offset)
    for t in sorted(r.tensors, key=lambda a: a.data_offset):
        width = int(t.shape[0])
        if t.data_offset < end or t.data_offset - end >= r.alignment:
            raise ValueError("Invalid tensor order or padding")
        end = int(t.data_offset + t.n_bytes)
        ternary = t.tensor_type == gguf.GGMLQuantizationType.TQ1_0
        if ternary != (t.name in folded):
            raise ValueError(f"Unexpected transform for {t.name}")
        if ternary:
            if (
                len(t.shape) != 2
                or width not in widths
                or t.n_bytes != t.n_elements // 256 * 54
            ):
                raise ValueError(f"Invalid TQ1_0 shape for {t.name}")
            ranges.append([int(t.data_offset), end, width])
    if len(r.tensors) != 851 or len(ranges) != len(folded) or end != SIZE:
        raise ValueError("Incomplete tensor index")
    if Counter(width for _, _, width in ranges) != {5120: 272, 6144: 64, 17408: 64}:
        raise ValueError("Unexpected input widths")

    # Keep tokenizer strings, array encodings, tensor records and all other
    # metadata byte-for-byte. GGUF tensor offsets are relative to the data area.
    added = b"".join(string_field(k, v) for k, v in TEXT.items() if k not in fields)
    n = len(fields) + len(set(TEXT) - set(fields)) - len(REMOVE)
    edits = [[16, 24, (struct.pack("<Q", n) + added).hex()]]
    for key, field in fields.items():
        if key in REMOVE or key in TEXT:
            data = b"" if key in REMOVE else string_field(key, TEXT[key])
            edits.append(
                [
                    int(field.offset),
                    int(field.offset + sum(p.nbytes for p in field.parts)),
                    data.hex(),
                ]
            )
    end = int(
        r.tensors[-1].field.offset + sum(p.nbytes for p in r.tensors[-1].field.parts)
    )
    if any(raw[end:]) or len(raw) >= BLOCK:
        raise ValueError("Unexpected GGUF padding")
    size = end + sum(len(x) // 2 - (b - a) for a, b, x in edits)
    edits.append([end, len(raw), bytes(-size % r.alignment).hex()])
    return {
        "source": f"https://huggingface.co/{REPO}/resolve/{REV}/loyal-6gb.gguf",
        "sha256": SHA,
        "size": SIZE,
        "name": NAME,
        "chunk": BLOCK,
        "header": len(raw),
        "data": size + (-size % r.alignment),
        "signs": sign_data,
        "widths": widths,
        "edits": edits,
        "ranges": ranges,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    base = describe(args.source)
    with args.dest.open("x") as f:
        json.dump(base, f, separators=(",", ":"))
        f.write("\n")
    print(
        f"{len(base['ranges'])} transformed tensors. Final size {SIZE - base['header'] + base['data']:,} bytes."
    )


if __name__ == "__main__":
    main()
