"""Measure multi-token prediction on a Linux CPU using a local llama-server."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import median

from runtime import complete, digest, require, serve

PROMPTS = [
    ("list", "Give a numbered list of 24 vegetables, one per line. Start with carrot."),
    (
        "code",
        "Write a Python function that merges two sorted lists without sorting the result. Include a short example.",
    ),
    (
        "prose",
        "Explain how the phases of the Moon work to a ten-year-old in about 140 words.",
    ),
    (
        "data",
        "Return only a JSON array with 12 fictional towns. Each object needs a name, a river and a population.",
    ),
    (
        "rewrite",
        "Rewrite this memo as a friendly 140-word message for library visitors. The library will close on Friday for painting and reopen on Tuesday. Returns are due Wednesday.",
    ),
    (
        "list",
        "List the first 32 powers of two, starting at one. Use one equation per line.",
    ),
    (
        "code",
        "Write a short JavaScript function to group a list of books by author. Show how to call it with three books.",
    ),
    (
        "prose",
        "Write the first 150 words of a mystery set on a night train. Begin with a missing umbrella.",
    ),
    (
        "data",
        "Generate a CSV with the header month,rain_mm,sunny_days and a fictional row for each month of a year. No commentary.",
    ),
    (
        "rewrite",
        "Expand these notes into a 150-word project update for a community garden. Six beds planted. Two more need soil. Rain delayed the fence. Volunteers meet at noon on Saturday.",
    ),
]
WARMUP = "List numbers from 1 to 12 with a space between each number."
LOYAL = {
    "plain": "a1affbb388bcb199bb728271bf091f2bc1dba11fe6da183c06ccc01dcb0a3b1f",
    "embedded": "e0bd18e63f0930f6714c7443fc4784244367e18b1cc11a4292220f566ae2d205",
    "draft": "98a72f16e648f77e15b3dcfc7828702e2211f05b95777cb27dc85cb87e621db4",
}
PIN = "70ed81e32ded506c82d4a8681719333684382f4cc65d6d5c8a459663d8871357"
CONDITIONS = ["off", "embedded-1", "embedded-2", "embedded-4", "separate-2"]


def design(modes, quick):
    """Balanced orders and reversed prompt pairs. No timing-dependent choices."""
    n = len(modes)
    order = {4: [0, 1, 3, 2], 5: [0, 1, 4, 2, 3]}[n]
    schedule = []
    for r in range(2 * n):
        line = [modes[(r + i) % n] for i in order]
        prompts = [r % n, n + r % n] if not quick else [0, 1]
        if r >= n:
            line.reverse()
            prompts.reverse()
        schedule.append((line, prompts))
    for j in range(n):
        require(
            Counter(line[j] for line, _ in schedule) == Counter({m: 2 for m in modes}),
            "Position imbalance",
        )
    pairs = Counter(pair for line, _ in schedule for pair in pairwise(line))
    require(
        len(pairs) == n * (n - 1) and set(pairs.values()) == {2}, "Transition imbalance"
    )
    return schedule[:1] if quick else schedule


def inputs(path):
    split = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", path.name, re.I)
    if not split:
        require(
            not re.search(r"-\d{5}-of-\d{5}\.gguf$", path.name, re.I),
            "Select the first shard",
        )
        return [digest(path)]
    count = int(split[2])
    require(1 <= count <= 128, "Unexpected shard count")
    return [
        digest(path.with_name(f"{split[1]}-{j:05d}-of-{count:05d}.gguf"))
        for j in range(1, count + 1)
    ]


def atomic(path, content):
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    Path(stream.name).replace(path)


def save(path, data):
    atomic(path, json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def descriptor(args):
    targets = {
        k: inputs(v)
        for k, v in vars(args).items()
        if k in ("plain", "embedded", "draft") and v
    }
    if args.loyal:
        require(
            targets == {k: [sha] for k, sha in LOYAL.items()},
            "Use all three pinned Loyal inputs",
        )
        modes = CONDITIONS
    else:
        require(
            set(targets) in ({"plain", "draft"}, {"embedded"}),
            "Choose --embedded or both --plain and --draft",
        )
        prefix = "embedded" if args.embedded else "separate"
        modes = ["off", *(f"{prefix}-{k}" for k in (1, 2, 4))]
    server = digest(args.server)
    if args.loyal:
        require(server == PIN, "Loyal study requires llama-server b13638 Linux x86-64")
    if Path(__file__).is_file():
        here = Path(__file__).parent
        program = [digest(here / name) for name in ("bench.py", "runtime.py")]
    else:
        program = [digest(Path(sys.argv[0]))]
    return {
        "schema": 1,
        "server_sha256": server,
        "gguf_sha256": targets,
        "program_sha256": program,
        "quick": args.quick,
        "modes": modes,
        "threads": args.threads,
        "ctx": 2048,
        "kv": "f16",
        "seed": 44,
        "temperature": 0,
        "max_tokens": 64,
        "warmup_tokens": 12,
        "prompts_sha256": hashlib.sha256(json.dumps(PROMPTS).encode()).hexdigest(),
    }


def validate(row, expected):
    require(all(row[k] == v for k, v in expected.items()), "Mismatched checkpoint")
    require(
        row["cache_n"] == 0 and 1 < row["generated"] <= 64 and row["prompt_n"] > 0,
        "Invalid token count",
    )
    require(
        0 <= row["accepted"] <= row["draft"]
        and (row["mode"] != "off" or row["draft"] == 0),
        "Invalid proposal counts",
    )
    for key in ("request_ms", "prompt_ms", "decode_ms", "peak_kib"):
        require(math.isfinite(row[key]) and row[key] > 0, "Invalid timing or memory")
    for key in ("prompt_sha256", "tokens_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", row[key]), "Invalid digest")
    require(row["stop"] in ("eos", "limit", "word"), "Unknown stop reason")


def collect(args, setup):
    conditions = design(setup["modes"], setup["quick"])
    rows = []
    for r, (order, questions) in enumerate(conditions):
        for slot, mode in enumerate(order):
            jobs = []
            for pos, i in enumerate(questions):
                key = dict(
                    round=r + 1,
                    slot=slot + 1,
                    mode=mode,
                    position=pos + 1,
                    prompt=i,
                    kind=PROMPTS[i][0],
                )
                file = args.out / f"r{r + 1:02}-s{slot + 1}-p{pos + 1}.json"
                if file.exists():
                    row = json.loads(file.read_bytes())
                    validate(row, key)
                    rows.append(row)
                else:
                    jobs.append((file, key))
            if not jobs:
                continue
            print(f"Round {r + 1}/{len(conditions)} · {mode}", flush=True)
            external = mode.startswith("separate")
            target = (
                (args.plain or args.embedded)
                if mode == "off" or external
                else args.embedded
            )
            limit = 0 if mode == "off" else int(mode.split("-")[1])
            with serve(
                args.server,
                target,
                2048,
                "f16",
                limit,
                args.draft if external else None,
                args.threads,
            ) as (sock, pid, _):
                complete(sock, pid, WARMUP, 12)
                for file, key in jobs:
                    stats, _ = complete(sock, pid, PROMPTS[key["prompt"]][1], 64)
                    row = {**key, **stats}
                    validate(row, key)
                    save(file, row)
                    rows.append(row)
    return rows


def summary(rows, setup):
    modes = setup["modes"]
    order = design(modes, setup["quick"])
    lookup = {(r["round"], r["mode"], r["prompt"]): r for r in rows}
    require(
        len(lookup) == len(rows) == len(order) * len(modes) * 2, "Incomplete design"
    )
    for r, (sequence, pair) in enumerate(order, 1):
        for slot, m in enumerate(sequence, 1):
            for pos, i in enumerate(pair, 1):
                row = lookup[r, m, i]
                validate(
                    row,
                    dict(
                        round=r,
                        slot=slot,
                        mode=m,
                        position=pos,
                        prompt=i,
                        kind=PROMPTS[i][0],
                    ),
                )

    def ref(row):
        return lookup[row["round"], "off", row["prompt"]]

    for row in rows:
        require(
            all(row[k] == ref(row)[k] for k in ("prompt_sha256", "prompt_n")),
            "Different prompts across settings",
        )

    def rate(xs):
        # The first generated token uses the last prompt batch. This is the
        # n_gen_steps() convention in b13638 server-common.h.
        return (
            1000 * sum(x["generated"] - 1 for x in xs) / sum(x["decode_ms"] for x in xs)
        )

    result = {}
    for mode in modes:
        sample = [r for r in rows if r["mode"] == mode]
        per_prompt = []
        for i in sorted({r["prompt"] for r in sample}):
            sub = [r for r in sample if r["prompt"] == i]
            base = [ref(x) for x in sub]
            same = sum(r["tokens_sha256"] == ref(r)["tokens_sha256"] for r in sub)
            per_prompt.append(
                dict(
                    prompt=i,
                    kind=PROMPTS[i][0],
                    runs=len(sub),
                    identical=same,
                    decode_tps=rate(sub),
                    decode_ratio=rate(sub) / rate(base),
                    wall_ratio=sum(y["request_ms"] for y in base)
                    / sum(x["request_ms"] for x in sub),
                )
            )
        proposed = sum(r["draft"] for r in sample)
        accepted = sum(r["accepted"] for r in sample)
        matched = [x for x in per_prompt if x["identical"] == x["runs"]]
        result[mode] = dict(
            runs=len(sample),
            generated=sum(r["generated"] for r in sample),
            proposed=proposed,
            accepted=accepted,
            acceptance=accepted / proposed if proposed else None,
            peak_kib=max(r["peak_kib"] for r in sample),
            decode_tps=rate(sample),
            median_decode_ratio=median(x["decode_ratio"] for x in per_prompt),
            median_wall_ratio=median(x["wall_ratio"] for x in per_prompt),
            matched_median_decode_ratio=median(x["decode_ratio"] for x in matched)
            if matched
            else None,
            identical=sum(x["identical"] for x in per_prompt),
            matched_prompts=len(matched),
            faster_prompts=sum(x["decode_ratio"] > 1 for x in per_prompt),
            per_prompt=per_prompt,
        )
    return {"settings": setup, "modes": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--server",
        type=Path,
        required=True,
        help="trusted local llama-server executable",
    )
    parser.add_argument(
        "--embedded", type=Path, help="model with its own prediction block"
    )
    parser.add_argument("--plain", type=Path, help="main model for a separate draft")
    parser.add_argument("--draft", type=Path, help="draft model paired with --plain")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="directory for local checkpoints and results",
    )
    parser.add_argument(
        "--quick", action="store_true", help="one round, two prompts per setting"
    )
    parser.add_argument(
        "--loyal",
        action="store_true",
        help="compare all three pinned Loyal study inputs",
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue an interrupted matching run"
    )
    args = parser.parse_args()
    require(
        1 <= args.threads <= 512 and (not args.loyal or args.threads == 4),
        "Invalid thread count",
    )
    os.umask(0o077)
    args.server = args.server.resolve(strict=True)
    require(not args.out.is_symlink(), "Choose a regular output folder")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=args.resume)
    with (args.out / "bench.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        setup = descriptor(args)
        manifest = args.out / "settings.json"
        if manifest.is_file():
            require(
                args.resume and json.loads(manifest.read_bytes()) == setup,
                "Different run settings",
            )
        else:
            require(
                not any(p.name != "bench.lock" for p in args.out.iterdir()),
                "Choose a fresh output folder",
            )
            save(manifest, setup)
        rows = collect(args, setup)
        report = summary(rows, setup)
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=sorted(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        atomic(args.out / "timings.csv", out.getvalue())
        save(args.out / "results.json", report)
    for mode, r in report["modes"].items():
        print(
            f"{mode:12} {r['decode_tps']:.2f} tok/s · {r['median_decode_ratio']:.2f}× median vs off · {r['accepted']}/{r['proposed']} accepted · {r['peak_kib'] / 2**20:.2f} GiB peak RSS"
        )
    print(
        "Quick check only."
        if args.quick
        else "Results describe this machine, prompt set and build."
    )


if __name__ == "__main__":
    main()
