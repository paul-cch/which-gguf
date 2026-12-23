"""Choose Engram lookup rows using real WikiText-2 token histories on b13638."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import gguf
import numpy as np

FIRST = "db57d7c49eae10aeb69c8b15ebfe103716b22e8bebe247de19456f3396f8c6e8"
CORPUS = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"
N = 8192
MASK = (1 << 64) - 1
ROWS = 768022850


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def indices(metadata, tokens):
    def val(key):
        return metadata["deepseek41." + key].contents()

    check(val("ple.layers") == [1, 14], "Unexpected layers")
    check(
        val("ple.ngram_size") == 4 and val("ple.heads_per_ngram") == 8,
        "Unexpected n-gram layout",
    )
    check(val("embedding_length_per_layer_input") == 256, "Unexpected width")
    offsets = val("ple.head_offsets")
    sizes = val("ple.head_vocab_sizes")
    check(len(sizes) == len(offsets) == 48, "Unexpected head count")
    check(
        offsets[0] == 0
        and all(i + n == j for i, n, j in zip(offsets, sizes, offsets[1:] + [ROWS])),
        "Unexpected lookup table bounds",
    )
    factors = val("ple.layer_multipliers")
    vocab = val("engram.token_map")
    pad = vocab[val("engram.pad_token_id")]
    check(len(factors) == 8 and len(vocab) == 129280 and pad >= 0, "Invalid map")
    selected = np.empty((2, len(tokens), 24), dtype="<u4")
    # Match llama_model_deepseek41::engram_hash. Use a single sequence.
    # An absent predecessor or a dead token masks all earlier predecessors.
    for i, token in enumerate(tokens):
        check(0 <= token < len(vocab), "Token ID outside vocabulary")
        history = []
        blocked = False
        for shift in range(4):
            t = vocab[tokens[i - shift]] if i >= shift else -1
            blocked = blocked or t == -1
            history.append(pad if blocked else t)
        for e in range(2):
            rolling = factors[4 * e] * history[0] & MASK
            for order in range(1, 4):
                rolling ^= (factors[4 * e + order] * history[order]) & MASK
                for h in range(8):
                    col = 8 * (order - 1) + h
                    k = e * 24 + col
                    selected[e, i, col] = offsets[k] + rolling % sizes[k]
    check(selected.max() < ROWS, "Index out of bounds")
    return selected


def make(binary, part, corpus, out):
    check(digest(part.read_bytes()) == FIRST, "Need pinned UD-IQ1_S part 1")
    buf = corpus.read_bytes()
    check(digest(buf) == CORPUS, "Unexpected corpus")
    cmd = [
        binary,
        "--offline",
        "-m",
        part,
        "--no-bos",
        "--no-escape",
        "--ids",
        "--stdin",
    ]
    raw = subprocess.run(
        cmd,
        input=buf[:81920],
        capture_output=True,
        check=True,
        timeout=100,
    )
    ids = json.loads(raw.stdout)[:N]
    check(len(ids) == N, "Not enough tokens")
    doc = gguf.GGUFReader(part)
    selected = indices(doc.fields, ids)
    with out.open("xb") as f:
        f.write(selected.tobytes())
    print(
        json.dumps(
            {
                "tokens": N,
                "token_sha256": digest(np.asarray(ids, "<i4").tobytes()),
                "unique": int(np.unique(selected).size),
                "lookups": selected.size,
                "sha256": digest(selected.tobytes()),
            }
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("part", type=Path)
    cli.add_argument("corpus", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    make(args.tokenizer, args.part, args.corpus, args.out)
