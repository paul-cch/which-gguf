"""Build Daniel Oliveira's packed Neutrino-2 layout one expert at a time.

The resulting GGUF requires a matching patched llama.cpp. No draft head.
Adapted from danslo/neutrino2-vulkan (MIT, see LICENSE).
Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
from dense import Tensor, check_prefix, chunks, encode, save
from weights import ATTRIBUTION, DECODER, NOTICES, PINS, digest, open_source, require

Q = gguf.GGMLQuantizationType
NAME = "Neutrino-2-Trellis.gguf"
CHANGES = (
    "Neutrino-2 by Fermion Research. Independent conversion by paulccg with "
    "Daniel Oliveira's packed GGUF layout. Retained trellis experts, packed "
    "attention and tiered output. Changed the input table to Q8_0 and used "
    "GGML layouts for side tensors. Original model repository tokenizer and "
    "template. No draft head or Fermion runtime. Requires a custom build of "
    "llama.cpp. The Fermion Community License 1.1 applies. " + ATTRIBUTION
)
TYPES = {
    np.dtype(k): v
    for k, v in ((np.int32, Q.I32), (np.float32, Q.F32), (np.float16, Q.F16))
}


def array(name, x):
    return Tensor(name, x.shape, TYPES[x.dtype], ("data", x))


def matrices(ref, source):
    yield array("nf_table", ref.nf_table())
    for name, value in ref.head_parts(source).items():
        yield array(f"output.{name}", value)
    sign, rot, _ = ref.rot_factors(0, "head", ref.N_EMBD)
    yield array("output.nf_rot_sign", sign)
    yield array("output.nf_rot_q", rot)
    yield Tensor("token_embd.weight", (200058, ref.N_EMBD), Q.Q8_0, ("vocab", "embed"))
    for scope, name in source.entries:
        if scope != "side":
            continue
        if name == "message_input.query":
            for j, layer in enumerate(ref.decode_side(source, name), ref.LOOP_START):
                yield array(f"blk.{j}.loop_msg_query.weight", layer)
        else:
            target, x = ref.side_tensor(source, name)
            compressed = ref.side_q8(source, name)
            if compressed is None:
                yield array(target, x)
            else:
                yield Tensor(target, x.shape, Q.Q8_0, ("data", compressed))
    bias = source.arr("bias", "e_score_correction_bias")
    for layer in range(ref.N_LAYER):
        base = f"blk.{layer}."
        yield array(base + "exp_probs_b.bias", bias[layer].astype(np.float32))
        for name, dst in ref.ATTN.items():
            scope = f"L{layer}.{name}"
            prefix = base + dst + "."
            shape = ref.attn_nf(source, layer, name).shape
            yield Tensor(prefix + "nf_data", shape, Q.I32, ("nf", layer, name))
            if dst in ("attn_q", "attn_output"):
                cols = int(source.arr(scope, "shape")[1])
                sign, rot, _ = ref.rot_factors(layer, name, cols)
                yield array(prefix + "nf_rot_sign", sign)
                yield array(prefix + "nf_rot_q", rot)
            for letter in ("A", "B"):
                key = (scope, "eora_" + letter)
                if key in source.entries:
                    yield array(
                        prefix + "corr_" + letter.lower(),
                        source.arr(*key).astype(np.float16),
                    )
        for side, dst, width in (
            ("gu", "gate_up", ref.N_EMBD),
            ("dn", "down", ref.N_FF),
        ):
            prefix = base + f"ffn_{dst}_exps."
            scope = f"L{layer:02d}"
            rates = source.arr(scope, side + "::rates").astype(np.int64)
            require(
                rates.shape == (128,) and np.all((rates >= 4) & (rates <= 8)),
                "expert rates",
            )
            per = ref.N_EMBD * width // ref.TILE
            sizes = np.array(
                [ref.tile_words(int(x)) * per for x in rates], dtype=np.int64
            )
            offsets = sizes.cumsum() - sizes
            require(sizes.sum() < 2**31, "word offsets")
            index = np.column_stack((offsets, rates)).astype(np.int32)
            yield Tensor(
                prefix + "tb_data",
                (int(sizes.sum()),),
                Q.I32,
                ("experts", layer, side, index),
            )
            yield array(prefix + "tb_index", index)
            scale = source.arr(scope, side + "::alpha").astype(np.float32)
            yield array(prefix + "tb_scale", scale / np.float32(ref.CODEBOOK_SCALE))
            sign, rot, _ = ref.rot_factors(layer, side, width)
            yield array(prefix + "tb_rot_sign", sign)
            yield array(prefix + "tb_rot_q", rot)
    codes = np.ascontiguousarray(source.arr("lut", "exp_lut_i8"))
    yield array("trellis_codebook", codes.view("<i4").ravel())


def verify_tiles(words, rows, rate, original):
    """Undo the 32-row interleave, byte order and optional wraparound prefix."""
    size = (144 * rate + 31) // 32
    restored = words.reshape(rows // 32, -1, size, 32).transpose(0, 3, 1, 2)
    raw = (
        np.ascontiguousarray(restored, dtype=">i4").view(np.uint8).reshape(-1, size * 4)
    )
    if rate % 2:
        require(np.array_equal(raw[:, :2], raw[:, -2:]), "odd rate wraparound")
        raw = raw[:, 2:]
    require(np.array_equal(raw, original), "trellis bits changed")


def buffers(ref, source, tensor):
    mode, *args = tensor.source
    if mode == "data":
        yield args[0]
    elif mode == "nf":
        yield ref.attn_nf(source, *args)
    else:
        require(mode == "experts", tensor.name)
        layer, side, index = args
        position = 0
        for expert, (offset, expected) in enumerate(index):
            rate, tiles = ref.expert_tiles(source, layer, side, expert)
            require(offset == position and rate == expected, "expert index")
            words = ref.pack_tiles(tiles, rate)
            verify_tiles(words, ref.N_EMBD, rate, tiles)
            position += words.size
            yield words


def write_tensor(f, tensor, ref, source):
    if tensor.source[0] == "vocab":
        book = {"vocab": ref.codebook(source, "vocab_lut_i8")}
        return encode(f, tensor, chunks(ref, source, book, tensor))
    start = f.tell()
    h = hashlib.sha256()
    count = 0
    for b in buffers(ref, source, tensor):
        buf = np.ascontiguousarray(b)
        if buf.dtype.kind == "f":
            require(np.isfinite(buf).all(), tensor.name)
        if tensor.kind != Q.Q8_0:
            require(TYPES[buf.dtype] == tensor.kind, "dtype")
        require(f.tell() + buf.nbytes <= start + tensor.size, "overflow")
        h.update(buf)
        require(f.write(memoryview(buf).cast("B")) == buf.nbytes, "short write")
        count += 1
    require(f.tell() == start + tensor.size, "incorrect tensor size")
    f.write(bytes(tensor.padded - tensor.size))
    return {
        "name": tensor.name,
        "type": tensor.kind.name,
        "offset": start,
        "bytes": tensor.size,
        "chunks": count,
        "sha256": h.hexdigest(),
    }


def header(ref, plan, original, parent):
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        path = Path(tmp) / "header"
        g = gguf.GGUFWriter(path, "inkling2_loop")
        ref.add_metadata(g, SimpleNamespace(mode="packed"))
        url = "https://huggingface.co/" + PINS["repo"]
        g.add_source_repo_url(url)
        g.add_source_url(url + "/tree/" + PINS["revision"])
        g.add_base_model_count(1)
        g.add_base_model_name(0, "Neutrino-2")
        g.add_base_model_organization(0, "Fermion Research")
        g.add_base_model_repo_url(0, url)
        g.add_base_model_version(0, PINS["revision"])
        g.add_string("conversion.changes", CHANGES)
        g.add_string("conversion.sha256", PINS["weights"]["sha256"])
        for n in NOTICES:
            g.add_string("conversion." + n, (original / n).read_text(encoding="utf-8"))
        for t in plan:
            if t.kind == Q.Q8_0:
                shape = gguf.quant_shape_to_byte_shape(t.shape, t.kind)
                g.add_tensor_info(
                    t.name, shape, np.dtype(np.uint8), t.size, raw_dtype=t.kind
                )
            else:
                g.add_tensor_info(
                    t.name,
                    t.shape,
                    t.source[1].dtype if t.source[0] == "data" else np.dtype(np.int32),
                    t.size,
                )
        g.write_header_to_file()
        g.write_kv_data_to_file()
        g.write_ti_data_to_file()
        (f,) = g.fout
        g.write_padding(f, f.tell())
        g.close()
        return path.read_bytes()


def convert(args):
    print(ATTRIBUTION, flush=True)
    ref, source = open_source(args.original, args.decoder)
    plan = list(matrices(ref, source))
    head = header(ref, plan, args.original, args.output.parent)
    require(len({t.name for t in plan}) == len(plan), "duplicate tensor")
    size = len(head) + sum(t.padded for t in plan)
    require(5_000_000_000 < size < 5_500_000_000, "unexpected size")
    print(
        f"{NAME}  {len(plan)} tensors  {size:,} bytes  header {hashlib.sha256(head).hexdigest()}",
        flush=True,
    )
    if args.plan:
        return
    reserve = args.keep_free * 2**30
    require(
        reserve >= 0 and shutil.disk_usage(args.output.parent).free >= reserve + size,
        "insufficient disk space",
    )
    args.output.mkdir(mode=0o700)
    for name in NOTICES:
        shutil.copyfile(args.original / name, args.output / name)
        require(digest(args.output / name) == PINS["files"][name], "notice")
    (args.output / "CHANGES.txt").write_text(CHANGES + "\n", encoding="utf-8")
    partial = args.output / (NAME + ".part")
    notes = []
    with partial.open("x+b") as f:
        f.write(head)
        for i, t in enumerate(plan):
            require(
                shutil.disk_usage(args.output).free >= reserve + size - f.tell(),
                "disk space",
            )
            notes.append(write_tensor(f, t, ref, source))
            if i % 100 == 0:
                print(i, t.name, f.tell(), flush=True)
        f.flush()
        os.fsync(f.fileno())
        require(f.tell() == size, "unexpected length")
        h = hashlib.sha256()
        check_prefix(f, head, plan, notes, h)
        require(f.tell() == size and not f.read(1), "readback length")
    report = {
        "credit": ATTRIBUTION,
        "model": "Neutrino-2 by Fermion Research",
        "source": PINS["revision"],
        "model_sha256": PINS["weights"]["sha256"],
        "decoder_sha256": DECODER,
        "script_sha256": digest(Path(__file__)),
        "header_sha256": hashlib.sha256(head).hexdigest(),
        "name": NAME,
        "size": size,
        "numpy": np.__version__,
        "tensors": len(plan),
        "sha256": h.hexdigest(),
        "records": notes,
    }
    save(args.output / "conversion.json", report)
    os.link(partial, args.output / NAME)
    partial.unlink()
    print(h.hexdigest(), NAME, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("decoder", type=Path)
    cli.add_argument(
        "output", type=Path, help="new directory on a drive with hard links"
    )
    cli.add_argument("--keep-free", type=int, default=5, metavar="GiB")
    cli.add_argument(
        "--plan", action="store_true", help="check inputs and report output size only"
    )
    convert(cli.parse_args())
