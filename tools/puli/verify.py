"""Cross-check Puli decoding with dense float64 transforms and a separate GGUF reader."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import gguf
import ml_dtypes
import numpy as np
from convert import Projection, kernel, save
from model import CREDIT, WORK, Q, fetch, inputs, source_directory, tensors
from safetensors import safe_open


def sylvester():
    result = np.ones((1, 1))
    for _ in range(9):
        result = np.block([[result, result], [result, -result]])
    return result / np.sqrt(512)


def reference(matrix, row, w, aux, hadamard):
    t = matrix.tensor
    key = t.src
    if t.layer is None:
        prefix, source = key, w
    else:
        prefix, source = f"{t.layer}.{key}", aux
    height, width = t.shape
    if t.rope:
        row = np.arange(height).reshape(-1, 2, 64).transpose(0, 2, 1).ravel()[row]
    raw = matrix.codes
    if matrix.bits == 2:
        pos = row * width + np.arange(width)
        levels = (raw[pos // 5] // (3 ** (pos % 5)) % 3).astype(float) - 1
        g = w.get_slice(key + ".g")[row]
        indices = np.unpackbits(g, bitorder="little").reshape(-1, 2) @ [1, 2]
        gains = np.array([0.62, 0.86, 1.12, 1.48])[indices]
        codes = aux.get_slice(prefix + ".s")[row].astype(float)
        scale = np.exp2((codes - 128) / 24) * float(w.get_slice(key + ".r")[row, 0])
        x = levels * np.repeat(gains, 16) * np.repeat(scale, 128)
    else:
        bits = matrix.bits
        if bits == 8:
            vals = raw[row].astype(float)
        else:
            codes = np.unpackbits(raw[row], bitorder="little").reshape(-1, bits)
            vals = codes @ (2.0 ** np.arange(bits)) - (2**bits - 1) / 2
        scale = source.get_slice(prefix + ".s")[row].astype(float)
        x = vals * np.repeat(scale, 64)
    diag = source.get_tensor(prefix + ".d").astype(float)
    return (x.reshape(-1, 512) @ hadamard).reshape(-1) * diag


def verify_stored(path, t, row, encoded):
    plan = list(tensors())
    data_offset = path.stat().st_size - sum(item.nbytes for item in plan)
    if not 0 < data_offset < 20 * 2**20:
        raise ValueError("Invalid data offset")
    start = sum(item.nbytes for item in plan[: plan.index(t)])
    with path.open("rb") as f:
        f.seek(data_offset + start + row * encoded.nbytes)
        if f.read(encoded.nbytes) != encoded.tobytes():
            raise ValueError(f"{t.dst} differs on row {row}")


def check_matrices(hashes, download, path, source=None):
    hadamard = sylvester()
    fn = kernel()
    results = []
    with safe_open(
        fetch("scales.st", hashes["scales.st"], download, source), framework="np"
    ) as aux:
        for name in ("layer-00.st", "layer-49.st", "embedding.st", "head.st"):
            with safe_open(
                fetch(name, hashes[name], download, source), framework="np"
            ) as weights:
                for t in tensors():
                    if t.file != name or t.fmt == Q.F32:
                        continue
                    matrix = Projection(t, weights, aux)
                    peak = 0.0
                    rows = [
                        0,
                        1,
                        2,
                        3,
                        4,
                        63,
                        64,
                        127,
                        128,
                        t.shape[0] // 2,
                        t.shape[0] - 1,
                    ]
                    for row in rows:
                        stats = np.zeros(3)
                        raw, inspect = matrix.pack(fn, row, 1, stats, inspect=True)
                        exact = reference(matrix, row, weights, aux, hadamard)
                        diff = np.linalg.norm(inspect[0] - exact) / max(
                            np.linalg.norm(exact), 1e-12
                        )
                        if not np.isfinite(diff) or diff > 2e-6:
                            raise ValueError(
                                f"Bad reconstruction in {t.dst} row {row}: {diff}"
                            )
                        peak = max(peak, float(diff))
                        target = (
                            inspect[0].astype(ml_dtypes.bfloat16).astype(np.float64)
                        )
                        err = target - gguf.dequantize(raw, t.fmt)[0].astype(np.float64)
                        expected = [target @ target, err @ err, np.max(np.abs(err))]
                        np.testing.assert_allclose(
                            stats, expected, rtol=2e-6, atol=1e-10
                        )
                        if path is not None:
                            verify_stored(path, t, row, raw)
                    results.append(dict(name=t.dst, rows=rows, max_relative_l2=peak))
                    print(t.dst, f"{peak:.3g}", flush=True)
                    del matrix
    return results


def check_tokens(tokenizer_tool, gguf_file, directory=WORK):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(directory / "tokenizer.json")).compile()
    texts = [
        "What is the capital of France?",
        "print('hello world')\n\n    for i in range(1024): pass\n",
        "日本語の文章と数字123456789。中文测试。안녕하세요!",
        "Il était une fois… ¿Cuánto?  Café e\u0301 🐾\n    ",
        "العربية، فارسی و اردو | Ελληνικά | Olá! Привет мир.",
        "<|begin_of_text|><|start|>user<|message|>What is 2 + 2?<|eot|>",
    ]
    total = 0
    for text in texts:
        cmd = [tokenizer_tool, "-m", gguf_file, "--offline", "--ids", "--stdin"]
        proc = subprocess.run(
            cmd, input=text.encode(), check=True, capture_output=True, timeout=90
        )
        ids = json.loads(proc.stdout)
        if ids != tok.encode(text).ids:
            raise ValueError(f"Tokenizer mismatch on example {texts.index(text)}")
        total += len(ids)
    return dict(prompts=len(texts), token_ids=total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="Path to llama-tokenize")
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Reuse a separate packed checkpoint without downloading, copying or changing it.",
    )
    args = parser.parse_args()
    directory = source_directory(parser, args)
    os.umask(0o077)
    print(CREDIT, flush=True)
    hashes = inputs(args.download, directory)
    result = {"credit": CREDIT}
    if args.tokenizer and args.gguf:
        result["tokenizer"] = check_tokens(args.tokenizer, args.gguf, directory or WORK)
        print(result["tokenizer"], flush=True)
    sample = check_matrices(hashes, args.download, args.gguf, directory)
    result.update(matrices=sample, file_checked=args.gguf is not None)
    if args.gguf:
        save(WORK / "cross-check.json", result)
    print(
        len(sample),
        "matrices checked. Largest relative L2 error before BF16 rounding:",
        max(item["max_relative_l2"] for item in sample),
    )


if __name__ == "__main__":
    main()
