"""Repack the original Puli files into 15 CPU-ready SafeTensors shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from . import MAPPED_CREDIT
from .files import check_files, check_host

COPIES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "LICENSE",
    "LICENSE-NAL.txt",
    "USAGE_POLICY.md",
)
NOTICE = """Based on Loyal Puli 30B by Loyal (https://loyal.ai).
Repacked for the Which GGUF? AVX2 CPU runner on 23 December 2026.
Source https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/4050012f91e3fb088446b4938b4fbb3553564bc0

Repacked groups of five trits as interleaved two-bit codes and grouped the scale
and gain bytes for AVX2. Stored the per-row references, scale factors, learned
normalizations and Hadamard diagonals in the form used by the CPU runner.
The activation quantization is performed at runtime. No weights were trained.
This distribution is independent of Loyal and Meta.

Loyal's modifications are licensed under the No Anthropic License v1.0.
See LICENSE-NAL.txt sections 10 and 11 for attribution and other requirements.
The underlying Muse Glimmer 1.5 30B model by Meta remains under Apache 2.0.
See LICENSE and USAGE_POLICY.md.
"""


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def add(arrays, name, matrix):
    for suffix, data in matrix.arrays().items():
        arrays[name + "." + suffix] = data


def groups(source):
    from safetensors import safe_open

    from .model import NORM, PROJ, load_layer, projection

    with safe_open(source / "embedding.st", framework="np") as f:
        yield {key: f.get_tensor(key) for key in f.offset_keys()}
    with safe_open(source / "head.st", framework="np") as f:
        arrays = {"norm": f.get_tensor("model.language_model.norm.weight").astype("f")}
        add(arrays, "lm_head", projection("lm_head", f, f))
        yield arrays
        del arrays
    with safe_open(source / "scales.st", framework="np") as aux:
        for i in range(0, 52, 4):
            arrays = {}
            for offset in range(4):
                layer = load_layer(source, aux, i + offset)
                prefix = f"layers.{i + offset}."
                for key, name in PROJ.items():
                    add(arrays, prefix + name, layer[key])
                for name in NORM:
                    arrays[prefix + name] = layer[name]
                del layer
            yield arrays
            del arrays


def save_group(path, arrays):
    from safetensors.numpy import save_file

    from .mapped import read_tensors

    tmp = path.with_suffix(".partial")
    save_file(arrays, tmp, metadata={"credit": MAPPED_CREDIT})
    mapped = read_tensors(tmp)
    if set(mapped) != set(arrays):
        raise ValueError("Tensor names changed during serialization")
    for key, source in arrays.items():
        dest = mapped[key]
        if (
            dest.shape != source.shape
            or dest.dtype != source.dtype
            or hashlib.sha256(source).digest() != hashlib.sha256(dest).digest()
        ):
            raise ValueError(f"Mismatch in {key}")
    tmp.replace(path)


def pack(source, dest):
    from .mapped import PARTS

    if shutil.disk_usage(dest.parent).free < 9 * 2**30:
        raise OSError("Please allow 9 GiB for the CPU-ready files.")
    dest.mkdir(mode=0o700)
    for name in COPIES:
        shutil.copyfile(source / name, dest / name)
    (dest / "NOTICE").write_text(NOTICE)
    weight_map = {}
    total = 0
    for name, arrays in zip(PARTS, groups(source), strict=True):
        if set(weight_map).intersection(arrays):
            raise ValueError("Duplicate tensor name")
        save_group(dest / name, arrays)
        weight_map.update({k: name for k in arrays})
        total += sum(v.nbytes for v in arrays.values())
        print(name, len(arrays), "tensors verified", file=sys.stderr, flush=True)
        del arrays
    idx = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (dest / "model.safetensors.index.json").write_text(
        json.dumps(idx, sort_keys=True, indent=2) + "\n"
    )
    hashes = "".join(f"{checksum(f)}  {f.name}\n" for f in sorted(dest.iterdir()))
    (dest / "SHA256SUMS").write_text(hashes)
    return checksum(dest / "SHA256SUMS")


def main():
    print(MAPPED_CREDIT, file=sys.stderr, flush=True)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "source", type=Path, help="Local directory with the original 64 verified files"
    )
    cli.add_argument(
        "destination", type=Path, help="New directory for the CPU-ready version"
    )
    args = cli.parse_args()
    os.umask(0o077)
    check_host()
    check_files(args.source)
    print("SHA256SUMS digest", pack(args.source, args.destination))


if __name__ == "__main__":
    main()
