"""Measure prediction changes when swapping just the Qwen4 PLE in llama.cpp."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

FIRST = "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
SECOND = FIRST.replace("00001", "00002")
CORPUS = "wiki.test.raw"
INPUTS = {
    FIRST: "8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810",
    SECOND: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    CORPUS: "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08",
}
WIDTHS = {"IQ4_NL": 72, "Q2_0": 36, "PTQ1_0": 28}
ROWS, HEADER = 160003584, 192
WINDOWS, LENGTH, FIRST_PREFIX, VOCAB = 16, 512, 256, 248320
COUNT = LENGTH - FIRST_PREFIX
LOGIT_BYTES = WINDOWS * (LENGTH + COUNT * VOCAB) * 4


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def capture(args, name, table, signature, *, pair=None):
    prefix = args.private / name
    logits = prefix.with_suffix(".bin")
    meta = prefix.with_suffix(".json")
    if meta.exists():
        info = json.loads(meta.read_bytes())
        if info["signature"] != signature or info["sha256"] != digest(logits):
            raise ValueError("Previous logit capture changed")
        return logits, info
    if shutil.disk_usage(prefix.parent).free < LOGIT_BYTES + 2**31:
        raise OSError("Insufficient disk space for private logits")
    payload = ROWS * WIDTHS[name]
    if table.stat().st_size != payload + HEADER:
        raise ValueError("Unexpected table length")
    parts = [
        args.predict,
        pair if pair is not None else args.files / FIRST,
        "-" if name == "IQ4_NL" or pair is not None else table,
        str(payload),
        args.files / CORPUS,
        logits,
    ]
    with (
        prefix.with_suffix(".out").open("wb") as out,
        prefix.with_suffix(".log").open("wb") as err,
    ):
        subprocess.run(parts, stdout=out, stderr=err, check=True, timeout=10800)
    lines = prefix.with_suffix(".out").read_text().splitlines()
    lazy, vocab, tokens, bos = map(int, lines[0].split())
    if (
        len(lines) != 1 + WINDOWS
        or lazy != payload
        or vocab != VOCAB
        or tokens < WINDOWS * LENGTH
        or bos not in (0, 1)
        or logits.stat().st_size != LOGIT_BYTES
    ):
        raise ValueError("Incomplete inference")
    seconds = []
    for i, line in enumerate(lines[1:]):
        window, start, duration = line.split()
        if (
            int(window) != i
            or int(start) != i * tokens // WINDOWS
            or not 0 < float(duration) < 10800
        ):
            raise ValueError("Unexpected window")
        seconds.append(float(duration))
    info = {
        "tokens": tokens,
        "bos": bos,
        "seconds": seconds,
        "sha256": digest(logits),
        "signature": signature,
    }
    write(meta, info)
    return logits, info


def log_softmax(values):
    z = values.astype(np.float64)
    z -= z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def window_scores(base, trial, ids, vocab=VOCAB):
    def read(stream):
        return np.fromfile(stream, "<f4", 8 * vocab).reshape(8, vocab)

    kl = loss = 0.0
    flips = correct = 0
    positions = np.arange(FIRST_PREFIX, LENGTH)
    for indices in np.split(positions, COUNT // 8):
        x, y = read(base), read(trial)
        p, q = log_softmax(x), log_softmax(y)
        delta = (np.exp(p) * (p - q)).sum(axis=1)
        if not np.isfinite(delta).all() or delta.min() < -1e-10:
            raise ValueError("Invalid divergence")
        kl += float(np.maximum(delta, 0).sum())
        loss -= float(q[np.arange(len(indices)), ids[indices]].sum())
        best = y.argmax(axis=1)
        flips += int(np.count_nonzero(best != x.argmax(axis=1)))
        correct += int(np.count_nonzero(best == ids[indices]))
    return {
        "predictions": COUNT,
        "sum_kl_nats": kl,
        "sum_nll_nats": loss,
        "top1_changes": flips,
        "top1_correct": correct,
    }


def compare(
    base, variant, name, table_digest, *, quant="UD-Q3_K_XL", backbone_sha=INPUTS[FIRST]
):
    ref, info = base
    trial, arm = variant
    if info["tokens"] != arm["tokens"] or info["bos"] != arm["bos"]:
        raise ValueError("Tokenizer mismatch")
    with ref.open("rb") as a, trial.open("rb") as b:
        for i in range(WINDOWS):
            ids = np.fromfile(a, "<i4", LENGTH)
            if (
                len(ids) != LENGTH
                or ids.min() < 0
                or ids.max() >= VOCAB
                or not np.array_equal(ids, np.fromfile(b, "<i4", LENGTH))
            ):
                raise ValueError("Token mismatch")
            metrics = window_scores(a, b, ids)
            if name == "IQ4_NL" and (metrics["sum_kl_nats"] or metrics["top1_changes"]):
                raise ValueError("Baseline self-comparison failed")
            yield {
                "text_quant": quant,
                "text_sha256": backbone_sha,
                "table": name,
                "table_sha256": table_digest,
                "table_bytes": ROWS * WIDTHS[name] + HEADER,
                "window": i,
                "start": i * info["tokens"] // WINDOWS,
                "input_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
                "input_tokens": LENGTH,
                "adds_bos": bool(info["bos"]),
                "process_seconds": arm["seconds"][i],
                **metrics,
            }
        if a.read(1) or b.read(1):
            raise ValueError("Unexpected trailing output")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--files",
        type=Path,
        required=True,
        help="Two unmodified text shards and wiki.test.raw",
    )
    parser.add_argument(
        "--predict", type=Path, required=True, help="Native predictor built for b13638"
    )
    parser.add_argument(
        "--private",
        type=Path,
        required=True,
        help="Private scratch directory with 11 GiB free",
    )
    parser.add_argument("--q2", type=Path, required=True)
    parser.add_argument("--ptq", type=Path, required=True)
    parser.add_argument("--q2-sha256", required=True)
    parser.add_argument("--ptq-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.private.mkdir(parents=True, exist_ok=True)
    inputs = {args.files / key: value for key, value in INPUTS.items()}
    inputs.update({args.q2: args.q2_sha256, args.ptq: args.ptq_sha256})
    for path, sha in inputs.items():
        if digest(path) != sha:
            raise ValueError("Input digest mismatch: " + path.name)
    signature = [*inputs.values(), digest(args.predict), digest(Path(__file__))]
    tables = {"IQ4_NL": args.files / SECOND, "Q2_0": args.q2, "PTQ1_0": args.ptq}
    output = args.private / "predictions.csv"
    if output.exists():
        raise FileExistsError("Use a fresh output directory to run another comparison")
    baseline = capture(args, "IQ4_NL", tables["IQ4_NL"], signature)
    results = []
    for name, table in tables.items():
        checkpoint = args.private / (name + "-rows.json")
        if checkpoint.is_file():
            saved = json.loads(checkpoint.read_text())
            if saved["signature"] != signature:
                raise ValueError("Different inputs or program")
            rows = saved["rows"]
        else:
            arm = (
                baseline if name == "IQ4_NL" else capture(args, name, table, signature)
            )
            rows = list(compare(baseline, arm, name, inputs[table]))
            write(checkpoint, {"signature": signature, "rows": rows})
        if len(rows) != WINDOWS or any(
            row["table"] != name or row["window"] != i or row["predictions"] != COUNT
            for i, row in enumerate(rows)
        ):
            raise ValueError("Unexpected rows")
        results.extend(rows)
        if name != "IQ4_NL":
            (args.private / (name + ".bin")).unlink(missing_ok=True)
        print(name, len(rows), "paired windows", flush=True)
    tmp = output.with_suffix(".partial")
    with tmp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=sorted(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    tmp.replace(output)
    baseline[0].unlink()
    print(
        "Predictions", sum(r["predictions"] for r in results), "SHA-256", digest(output)
    )


if __name__ == "__main__":
    main()
