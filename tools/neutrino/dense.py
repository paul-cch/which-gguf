"""Convert Fermion Research's Neutrino-2 server weights to a stock llama.cpp GGUF.

Adapted from Daniel Oliveira's dense converter (see LICENSE and README).
Powered by Neutrino, Fermion Research.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
from weights import (
    ATTRIBUTION,
    DECODER,
    NOTICES,
    PINS,
    decode_vocab,
    digest,
    open_source,
    require,
    vocab_chunks,
)

Q = gguf.GGMLQuantizationType
NAME = "Neutrino-2-Q5_0.gguf"
CHANGES = (
    "Neutrino-2 by Fermion Research. Independent conversion by paulccg using Daniel "
    "Oliveira's decoder. Decoded server weights, Q5_0 experts, Q8_0 attention and "
    "vocabulary, F32 side tensors. Original model repository tokenizer and chat "
    "template. No speculative head or Fermion runtime. The GGUF remains subject "
    "to the Fermion Community License 1.1. " + ATTRIBUTION
)


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple
    kind: Q
    source: tuple

    @property
    def size(self):
        block, size = gguf.GGML_QUANT_SIZES[self.kind]
        require(self.shape[-1] % block == 0, self.name)
        return math.prod(self.shape) // block * size

    @property
    def padded(self):
        return gguf.GGUFWriter.ggml_pad(self.size, gguf.GGUF_DEFAULT_ALIGNMENT)


def tensors(ref, w):
    for dst, src in (("token_embd", "embed"), ("output", "head")):
        yield Tensor(dst + ".weight", (200058, ref.N_EMBD), Q.Q8_0, ("vocab", src))
    for scope, name in w.entries:
        if scope != "side":
            continue
        if name == "message_input.query":
            x = ref.decode_side(w, name)
            for i, matrix in enumerate(x):
                yield Tensor(
                    f"blk.{ref.LOOP_START + i}.loop_msg_query.weight",
                    matrix.shape,
                    Q.F32,
                    ("loop", name, i),
                )
        else:
            dst, matrix = ref.side_tensor(w, name)
            yield Tensor(dst, matrix.shape, Q.F32, ("side", name))
    for layer in range(ref.N_LAYER):
        base = f"blk.{layer}."
        yield Tensor(base + "exp_probs_b.bias", (ref.N_EXPERT,), Q.F32, ("bias", layer))
        for src, dst in ref.ATTN.items():
            shape = tuple(int(x) for x in w.arr(f"L{layer}.{src}", "shape"))
            yield Tensor(
                base + dst + ".weight", shape, Q.Q8_0, ("attention", layer, src)
            )
        for side, dst, width in (
            ("gu", "ffn_gate_up_exps", ref.N_EMBD),
            ("dn", "ffn_down_exps", ref.N_FF),
        ):
            shape = (ref.N_EXPERT, ref.N_EMBD, width)
            yield Tensor(base + dst + ".weight", shape, Q.Q5_0, ("expert", layer, side))


def header(ref, plan, original, parent):
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        path = Path(tmp) / "header"
        g = gguf.GGUFWriter(path, "inkling2_loop")
        ref.add_metadata(g, SimpleNamespace(mode="dense"))
        g.add_file_type(gguf.LlamaFileType.MOSTLY_Q5_0)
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
            if t.kind == Q.F32:
                g.add_tensor_info(t.name, t.shape, np.dtype(np.float32), t.size)
            else:
                bs = gguf.quant_shape_to_byte_shape(t.shape, t.kind)
                g.add_tensor_info(
                    t.name, bs, np.dtype(np.uint8), t.size, raw_dtype=t.kind
                )
        g.write_header_to_file()
        g.write_kv_data_to_file()
        g.write_ti_data_to_file()
        (fp,) = g.fout
        g.write_padding(fp, fp.tell())
        g.close()
        return path.read_bytes()


def chunks(ref, w, books, t):
    kind, *args = t.source
    if kind == "vocab":
        (name,) = args
        count = 0
        for offset, blob, desc in vocab_chunks(ref, w, name):
            require(offset == count, "out-of-order tokens")
            x = decode_vocab(ref, name, books[kind], blob, desc)
            count += len(x)
            yield x
        require(count == t.shape[0], "table length")
    elif kind == "loop":
        name, i = args
        yield ref.decode_side(w, name)[i]
    elif kind == "side":
        name, x = ref.side_tensor(w, *args)
        require(name == t.name, "side tensor order")
        yield x
    elif kind == "bias":
        yield w.arr("bias", "e_score_correction_bias")[args[0]].astype(np.float32)
    elif kind == "attention":
        yield ref.decode_attn(w, *args)
    elif kind == "expert":
        for i in range(ref.N_EXPERT):
            yield ref.decode_expert(w, *args, i, books[kind])
    else:
        raise ValueError(kind)


def encode(stream, t, matrices):
    sha = hashlib.sha256()
    start = stream.tell()
    count, samples, err, signal = 0, 0, 0.0, 0.0
    for x in matrices:
        require(
            x.dtype == np.float32 and np.isfinite(x).all(), t.name + " invalid weights"
        )
        if t.source[0] == "vocab":
            require(x.shape[1:] == t.shape[1:], "vocabulary shape")
        elif t.source[0] == "expert":
            require(x.shape == t.shape[1:], "expert shape")
        else:
            require(x.shape == t.shape, t.name + " shape")
        if t.kind == Q.F32:
            data = np.ascontiguousarray(x)
        else:
            data = np.ascontiguousarray(gguf.quants.quantize(x, t.kind))
            stride = gguf.GGML_QUANT_SIZES[t.kind][1]
            scales = data.reshape(-1, stride)[:, :2].view("<f2")
            require(np.isfinite(scales).all(), t.name + " invalid scales")
            # Sample every 64th row of each matrix or vocabulary piece.
            actual = gguf.quants.dequantize(np.ascontiguousarray(data[::64]), t.kind)
            sample = x[::64]
            samples += sample.size
            signal += float(np.sum(sample**2, dtype=np.float64))
            err += float(np.sum((sample - actual) ** 2, dtype=np.float64))
        count += 1
        require(stream.tell() + data.nbytes <= start + t.size, "too many bytes")
        sha.update(data)
        require(stream.write(memoryview(data).cast("B")) == data.nbytes, "short write")
    require(stream.tell() == start + t.size, t.name + " size")
    stream.write(bytes(t.padded - t.size))
    return {
        "name": t.name,
        "type": t.kind.name,
        "bytes": t.size,
        "offset": start,
        "chunks": count,
        "sha256": sha.hexdigest(),
        "sample_values": samples,
        "sample_error_sq": err,
        "sample_input_sq": signal,
    }


def check_prefix(fp, head, plan, records, whole):
    fp.seek(0)
    require(fp.read(len(head)) == head, "header differs")
    whole.update(head)
    require(len(records) <= len(plan), "too many records")
    for t, note in zip(plan, records):
        require(
            (t.name, t.size, t.kind.name, fp.tell())
            == (note["name"], note["bytes"], note["type"], note["offset"]),
            "wrong tensor",
        )
        h = hashlib.sha256()
        left = t.size
        while left:
            buf = fp.read(min(2**20, left))
            require(buf, "truncated " + t.name)
            h.update(buf)
            whole.update(buf)
            left -= len(buf)
        require(h.hexdigest() == note["sha256"], t.name + " checksum")
        pad = bytes(t.padded - t.size)
        require(fp.read(len(pad)) == pad, t.name + " padding")
        whole.update(pad)


def save(path, doc):
    raw = json.dumps(doc, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def output(ref, w, args, head, plan, size):
    dest = args.output
    path = dest / NAME
    part = dest / (NAME + ".part")
    journal = dest / "progress.jsonl"
    meta = dest / "build.json"
    version = {
        "credit": ATTRIBUTION,
        "name": NAME,
        "source": PINS["revision"],
        "model_sha256": PINS["weights"]["sha256"],
        "decoder_sha256": DECODER,
        "header_sha256": hashlib.sha256(head).hexdigest(),
        "script_sha256": digest(Path(__file__)),
        "reader_sha256": digest(Path(__file__).with_name("weights.py")),
        "numpy": np.__version__,
        "size": size,
        "tensors": len(plan),
    }
    books = {"expert": ref.codebook(w), "vocab": ref.codebook(w, "vocab_lut_i8")}
    if not args.resume:
        dest.mkdir()
    require(
        dest.is_dir() and not dest.is_symlink() and not path.exists(),
        "choose a fresh output directory",
    )
    with (dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            for f in (part, journal, meta):
                require(
                    f.is_file() and not f.is_symlink() and f.stat().st_nlink == 1,
                    "invalid checkpoint",
                )
            require(json.loads(meta.read_bytes()) == version, "different build")
            for n in NOTICES:
                require(digest(dest / n) == PINS["files"][n], f"changed {n}")
            require(
                (dest / "CHANGES.txt").read_text() == CHANGES + "\n", "changed notice"
            )
        else:
            for n in NOTICES:
                shutil.copyfile(args.original / n, dest / n)
            (dest / "CHANGES.txt").write_text(CHANGES + "\n", encoding="utf-8")
            save(meta, version)
            with part.open("xb") as f:
                f.write(head)
                f.flush()
                os.fsync(f.fileno())
            journal.touch(exist_ok=False)
        with part.open("r+b") as fp, journal.open("a+b") as progress:
            progress.seek(0)
            records = [json.loads(line) for line in progress]
            check_prefix(fp, head, plan, records, hashlib.sha256())
            require(fp.tell() <= part.stat().st_size <= size, "unexpected partial size")
            reserve = args.keep_free * 2**30
            require(
                shutil.disk_usage(dest).free >= size - fp.tell() + reserve,
                "insufficient free disk",
            )
            if fp.tell() < part.stat().st_size:
                require(args.resume, "unexpected trailing data")
                fp.truncate()
            start = time.monotonic()
            for i, t in enumerate(plan[len(records) :], len(records)):
                require(
                    shutil.disk_usage(dest).free >= t.padded + reserve, "disk guard"
                )
                note = encode(fp, t, chunks(ref, w, books, t))
                fp.flush()
                if t.size >= 2**20 or i % 64 == 0:
                    os.fsync(fp.fileno())
                progress.write(json.dumps(note, allow_nan=False).encode() + b"\n")
                progress.flush()
                records.append(note)
                if i % 100 == 0 or t.source[0] in ("expert", "vocab"):
                    print(
                        f"{i + 1}/{len(plan)}  {fp.tell() / 1e9:.2f} GB  {time.monotonic() - start:.1f} s  {t.name}",
                        flush=True,
                    )
            os.fsync(progress.fileno())
            os.fsync(fp.fileno())
            require(fp.tell() == size and len(records) == len(plan), "incomplete write")
            print("Reading back every tensor", flush=True)
            whole = hashlib.sha256()
            check_prefix(fp, head, plan, records, whole)
            require(fp.tell() == size and not fp.read(1), "unexpected end")
            report = dict(version, sha256=whole.hexdigest(), records=records)
            result = dest / "conversion.json"
            if result.exists():
                require(
                    args.resume and json.loads(result.read_bytes()) == report,
                    "report differs",
                )
            else:
                save(result, report)
        os.link(part, path)
        part.unlink()
        print(whole.hexdigest(), path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("decoder", type=Path)
    parser.add_argument(
        "output", type=Path, help="new folder on a filesystem with hard links"
    )
    parser.add_argument("--keep-free", type=int, default=5, metavar="GiB")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan",
        action="store_true",
        help="verify the inputs and calculate storage only",
    )
    mode.add_argument(
        "--resume",
        action="store_true",
        help="verify completed tensors before resuming a partial file",
    )
    args = parser.parse_args()
    require(
        args.keep_free >= 0 and args.output.parent.is_dir(),
        "invalid destination or reserve",
    )
    print(ATTRIBUTION, flush=True)
    ref, w = open_source(args.original, args.decoder)
    plan = list(tensors(ref, w))
    head = header(ref, plan, args.original, args.output.parent)
    size = len(head) + sum(t.padded for t in plan)
    free = shutil.disk_usage(args.output.parent).free
    print(
        f"{len(plan)} tensors. {size:,} bytes in GGUF. {free / 2**30:.2f} GiB free.",
        flush=True,
    )
    if not args.plan:
        if not args.resume:
            require(
                free >= size + args.keep_free * 2**30 + 2**20, "insufficient disk space"
            )
        output(ref, w, args, head, plan, size)


if __name__ == "__main__":
    main()
