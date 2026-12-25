"""Test whether your local GGUF chooses the same WinoGrande answers with F16, Q8 and Q4."""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import re
import resource
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

if __package__:
    from . import wino
else:
    # The release launcher uses Python isolated mode. Trust only the adjacent kit.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import wino

require = wino.require
FORMATS = F16, Q8, Q4 = wino.FORMATS
# Reuse the six balanced orders. Q8 and Q4 refer to key type in the mixed run.
MIXED = {F16: F16, Q8: "q8_0:q4_0", Q4: "q4_0:q8_0"}
MIXED_SCORER = "0b3072838501f07bbcda12d3070d14c6df9189ce131bf15b9914fa3455c08586"
BIN = Path(__file__).resolve().parents[1] / "bin"
SCORER = "0be2d6d056d76c2a2555376c5b0b3341de03fc4641f6ee9f4fc905c4387129ce"
RUNTIME = "cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4"
BACKEND = "libggml-cpu-haswell.so"
LIBS = ("libllama.so.1", "libggml.so.1", "libggml-base.so.1", BACKEND)
URL = (
    "https://huggingface.co/datasets/ikawrakow/winogrande-eval-for-llama.cpp/resolve/"
    "93f7fb0697ca6cd2c7e5727dcba3b7200fa4014c/winogrande-debiased-eval.csv"
)
CSV_SIZE = 155325
QUICK = 48
SHAPE = r"^items=(\d+) vocabulary=(\d+) decode=(\d+) targets=(\d+) longest=(\d+)$"


def file_sha256(path):
    """Stream large files on every supported version, including Python 3.10."""
    if sys.version_info >= (3, 11):
        return wino.digest(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inputs(local):
    """The CSV stays separate from the kit. The scorer sees only the paired text."""
    if local is None:
        with urllib.request.urlopen(URL, timeout=30) as f:
            raw = f.read(CSV_SIZE + 1)
    else:
        require(
            local.is_file() and local.stat().st_size == CSV_SIZE, "Check the CSV size."
        )
        with local.open("rb") as f:
            raw = f.read(CSV_SIZE + 1)
    return wino.prepare(raw)


def platform_check():
    require(sys.version_info >= (3, 10), "Use Python 3.10 or later.")
    require(
        sys.platform == "linux" and platform.machine() == "x86_64",
        "This kit needs x86-64 Linux.",
    )
    flags = [
        set(line.split(":", 1)[1].split())
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("flags") and ":" in line
    ]
    needed = {"sse4_2", "avx", "avx2", "fma", "f16c", "bmi2"}
    require(flags and all(needed <= f for f in flags), "Use a Haswell-compatible CPU.")


def runtime(binary, lib, threads):
    require(
        lib.is_dir() and not re.search("[:;]", str(lib)), "Check the library directory."
    )
    for name in LIBS:
        require(
            file_sha256(lib / name) == wino.large.SPEC["runtime"][name],
            "Expected the b13638 Linux CPU library " + name,
        )
    identity = file_sha256(binary)
    if binary == BIN / "wino-score":
        require(identity == SCORER, "Check the bundled scorer against SHA256SUMS.")
    if binary == BIN / "wino-score-mixed":
        require(identity == MIXED_SCORER, "Check the mixed scorer against SHA256SUMS.")
    return identity, {
        "PATH": os.defpath,
        "LC_ALL": "C",
        "OMP_NUM_THREADS": str(threads),
        "LD_LIBRARY_PATH": str(lib),
        "GGML_BACKEND_PATH": str(lib / BACKEND),
        "HF_HUB_OFFLINE": "1",
    }


def shape(log, count):
    found = re.findall(SHAPE, log, re.MULTILINE)
    require(len(found) == 1, "Missing tokenizer counts.")
    n, vocab, decoded, scored, longest = map(int, found[0])
    require(
        n == count and vocab > 1 and decoded >= scored >= 2 * n and 1 < longest <= 129,
        "Unexpected tokenizer counts.",
    )
    return {
        "items": n,
        "vocabulary": vocab,
        "decoded": decoded,
        "scored": scored,
        "longest": longest,
    }


def validate(log, fmt, lanes, count):
    sizes = shape(log, count)
    for name, value in (
        ("n_ctx", 256 * lanes),
        ("n_seq_max", lanes),
        ("n_ctx_seq", 256),
        ("n_batch", 128),
        ("n_ubatch", 128),
        ("flash_attn", "enabled"),
        ("kv_unified", "false"),
    ):
        require(
            re.findall(rf"llama_context: {name}\s*=\s*(\S+)", log) == [str(value)],
            "Unexpected runtime setting " + name,
        )
    require(fmt in {*FORMATS, *MIXED.values()}, "Unknown cache combination.")
    keys, _, values = fmt.partition(":")
    values = values or keys
    caches = re.findall(
        r"llama_kv_cache: size =\s*[\d.]+ MiB [^\n]+?K \((\w+)\):\s*[\d.]+ MiB, V \((\w+)\):",
        log,
    )
    require(
        caches
        and len(caches) == log.count("llama_kv_cache: size =")
        and all(k == keys and v == values for k, v in caches)
        and "CPU_REPACK model buffer" not in log
        and "LLAMA_ATTN_ROT_DISABLE" not in log
        and "non-consecutive token position" not in log,
        "Expected cache types " + fmt + " with Flash Attention.",
    )
    final = re.findall(
        r"^done batches=(\d+) decoded=(\d+) scored=(\d+)$", log, re.MULTILINE
    )
    require(len(final) == 1, "Missing completion counts.")
    batches, seen, scored = map(int, final[0])
    require(
        seen == sizes["decoded"]
        and scored == sizes["scored"]
        and 2 * count <= batches * lanes
        and batches <= 2 * count,
        "Incomplete decode.",
    )
    return sizes


def memory_mib(log):
    """Use only the runtime's KV allocations. Hybrid state is reported separately."""
    amounts = re.findall(r"llama_kv_cache: size =\s*(\d+\.\d+) MiB ", log)
    require(
        amounts and len(amounts) == log.count("llama_kv_cache: size ="),
        "Missing KV allocation.",
    )
    return [float(x) for x in amounts]


def call(args, env, work, prompt, fmt, lanes, target):
    proc = subprocess.run(
        [args.binary, args.model, prompt, fmt, str(args.threads), str(lanes), target],
        env=env,
        cwd=work,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
    )
    if proc.returncode:
        # Keep paths, prompts and runtime logs out of the report.
        detail = proc.stderr.decode(errors="replace").strip().splitlines()
        if detail:
            print("Local scorer:", ascii(detail[-1][:240]), file=sys.stderr)
        raise ValueError(
            f"{fmt} exited with {proc.returncode}. No comparison was saved."
        )
    return proc.stdout.decode() + "\n" + proc.stderr.decode(errors="replace")


def quick_summary(rows, labels):
    ids = set(range(QUICK))
    require(all(set(row) == ids for row in rows.values()), "Incomplete quick check.")
    pairs = ((F16, F16), (Q8, F16), (Q4, F16), (Q4, Q8))
    return {
        "overall": [
            dict(cache=a, reference=b, **wino.compare(rows[a], rows[b], labels))
            for a, b in pairs
        ]
    }


def run(args, work):
    platform_check()
    binary, env = runtime(args.binary, args.runtime, args.threads)
    require(args.model.is_file(), "Select the local GGUF or its first part.")
    prompt = work / "inputs.tsv"
    lines, labels = inputs(args.csv)
    count = wino.ITEMS if args.full else QUICK
    prompt.write_bytes(b"".join(lines[:count]))
    model_files = wino.large.kv_check.inputs(args.model, prompt)[:-1]
    require(all(p.stat().st_size > 32 for p in model_files), "Check the model size.")
    loaded = [*model_files, args.binary, *(args.runtime / k for k in LIBS)]
    before = wino.large.kv_check.stamp(loaded)
    declared = shape(call(args, env, work, prompt, F16, 8, "--inspect"), count)
    print(
        f"{count:,} items, {declared['decoded']:,} input tokens per format, "
        f"{declared['scored']:,} scored tokens.",
        file=sys.stderr,
        flush=True,
    )
    require(before == wino.large.kv_check.stamp(loaded), "Model or runtime changed.")
    if args.inspect:
        return {"mode": "inspect", **declared}
    digests = (
        [file_sha256(p) for p in model_files] if args.full or args.hash_model else []
    )
    tasks = wino.TESTS if args.full else [(0, fmt, 8) for fmt in FORMATS]
    rows = {fmt: {} for fmt in FORMATS}
    if args.full:
        rows["serial"] = {}
    counts = {}
    allocation = {}
    for step, (block, fmt, lanes) in enumerate(tasks, 1):
        ids = wino.indices(block) if args.full else list(range(QUICK))
        prompt.write_bytes(b"".join(lines[i] for i in ids))
        target = work / f"{step}.tsv"
        cache_format = MIXED[fmt] if args.mixed else fmt
        print(
            f"{step}/{len(tasks)}  {cache_format}  {len(ids)} items  {lanes} sequences",
            file=sys.stderr,
            flush=True,
        )
        log = call(args, env, work, prompt, cache_format, lanes, target)
        require(
            before == wino.large.kv_check.stamp(loaded), "Model or runtime changed."
        )
        measured = validate(log, cache_format, lanes, len(ids))
        require(
            measured == counts.setdefault(block, measured),
            "Token counts changed across formats.",
        )
        if args.mixed and lanes == 8:
            sizes = memory_mib(log)
            require(
                allocation.setdefault(cache_format, sizes) == sizes,
                "KV allocation changed between blocks.",
            )
        cache = "serial" if lanes == 1 else fmt
        require(not set(rows[cache]).intersection(ids), "Duplicate items.")
        rows[cache].update(wino.parse_scores(target, ids, measured))
    blocks = [counts[i] for i in range(len(wino.ORDER) if args.full else 1)]
    for key in ("items", "decoded", "scored"):
        require(
            sum(b[key] for b in blocks) == declared[key],
            "Totals differ from the tokenizer.",
        )
    require(
        all(b["vocabulary"] == declared["vocabulary"] for b in counts.values())
        and max(b["longest"] for b in blocks) == declared["longest"],
        "Unexpected vocabulary or length.",
    )
    summary = wino.summarize(rows, labels) if args.full else quick_summary(rows, labels)
    if args.mixed:
        require(set(allocation) == set(MIXED.values()), "Missing cache allocation.")
        summary["kv_mib"] = allocation
        # The paired comparison and serial control are unchanged. Publish both
        # actual cache types on each side so readers cannot treat them as uniform.
        for group in [summary["overall"], *summary.get("blocks", [])]:
            for row in group:
                for key in ("cache", "reference"):
                    row[key] = MIXED[row[key]]
    return dict(
        schema=2 if args.mixed else 1,
        mode="full" if args.full else "quick",
        threads=args.threads,
        counts=declared,
        input_sha256=wino.SOURCE,
        runtime_revision=RUNTIME,
        binary_sha256=binary,
        model_sha256=digests,
        **summary,
    )


def cli(argv=None):
    p = argparse.ArgumentParser(
        prog="kv-choices", description=__doc__, allow_abbrev=False
    )
    p.add_argument("model", type=Path, help="local model or first GGUF part")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--csv", type=Path, help="pinned WinoGrande validation CSV, completely offline"
    )
    source.add_argument(
        "--download",
        action="store_true",
        help="fetch only the 155,325-byte CSV from Hugging Face",
    )
    p.add_argument(
        "--full",
        action="store_true",
        help="all 1,267 questions and a serial control (default is a 48-item smoke test)",
    )
    p.add_argument(
        "--mixed",
        action="store_true",
        help="compare F16 with Q8_0 keys and Q4_0 values, then the reverse pairing",
    )
    p.add_argument("--inspect", action="store_true", help="check tokenization only")
    p.add_argument(
        "--hash-model",
        action="store_true",
        help="include full weight SHA-256 digests in the quick report too",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=2,
        metavar="N",
        help="CPU threads, 1 to 256 (default 2)",
    )
    p.add_argument(
        "--out", type=Path, help="write an aggregate JSON report to a new path"
    )
    p.add_argument(
        "--runtime",
        type=Path,
        default=BIN,
        help="directory with the official b13638 Linux CPU libraries",
    )
    p.add_argument(
        "--binary",
        type=Path,
        default=None,
        help="path to a trusted local build of wino-score",
    )
    args = p.parse_args(argv)
    if not 1 <= args.threads <= 256:
        p.error("use between 1 and 256 threads")
    if args.inspect and args.out:
        p.error("--inspect has no scores to save")
    args.model = args.model.expanduser().absolute()
    if args.binary is None:
        args.binary = BIN / ("wino-score-mixed" if args.mixed else "wino-score")
    args.binary = args.binary.expanduser().absolute()
    args.runtime = args.runtime.expanduser().resolve()
    if args.out and (
        args.out.is_symlink() or args.out.exists() or not args.out.parent.is_dir()
    ):
        p.error("choose a new report name in an existing folder")
    return args


def main():
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    args = cli()
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="kv-choices-") as work:
        result = run(args, Path(work))
    if args.inspect:
        print("Tokenization passed. No inference run.")
        return
    if args.out:
        wino.large.write(args.out, result)
    if not args.full:
        print("Quick check only. Use --full for the validation split.")
    if args.mixed:
        for pair, entries in result["kv_mib"].items():
            print(f"{pair}  KV {sum(entries):.2f} MiB across eight sequences")
        print("Read each pair as keys:values. F16 uses F16 for both.")
    print("Cache       Compare     Correct     Changed   Gained   Lost   Ties")
    for row in result["overall"]:
        print(
            f"{row['cache']:<12}{row['reference']:<12}{row['correct']:>4}/{row['items']:<5}"
            f"{row['changed']:>7}{len(row['gained']):>9}{len(row['lost']):>7}{len(row['ties']):>7}"
        )
    if args.full:
        print(
            "Serial F16 control changes on the first 24 items:",
            result["serial_f16"]["changed"],
        )
    print(
        f"Finished in {time.monotonic() - start:.1f} seconds. This checks short sentences only."
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, ValueError) as exc:
        raise SystemExit(f"kv-choices: {exc}") from None
