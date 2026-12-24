"""Plan aligned CPU contexts on one GGUF per memory profile and check other builds."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from plan_export import CATALOG, INDEX, sha, sources, validate
from plan_grid import WORK, device, identity, require, save, snapshot

FIRST, LAST, STEP = 2048, 262144, 256
BATCH = 128
META = ("architecture", "context_limit", "parameters", "layers", "lazy_bytes")


def contexts(ref):
    return range(FIRST, min(ref["context_limit"], LAST) + 1, STEP)


def held_out(tag, ref, anchors):
    """The same model and revision always get the same non-anchor probes."""
    new = [n for n in contexts(ref) if str(n) not in anchors]
    if not new:
        return [FIRST]  # 2K-only models have no intermediate size.
    key = hashlib.sha256("\0".join(tag).encode()).digest()
    choices = {new[0], new[-1]}
    for low, high, pos in [(0, len(new) // 2, 0), (len(new) // 2, len(new), 8)]:
        if high > low:
            choices.add(
                new[low + int.from_bytes(key[pos : pos + 8], "big") % (high - low)]
            )
    return sorted(choices)


def profiles(catalog, mixed):
    validate(catalog, mixed)
    tables = [
        a | b for a, b in zip(catalog["profiles"], mixed["profiles"], strict=True)
    ]
    groups = [[] for _ in tables]
    for tag, (_, ref) in sources(catalog).items():
        groups[ref["profile"]].append((tag, ref))
    for group in groups:
        require(
            group and len({contexts(b) for _, b in group}) == 1,
            "Different context ceilings",
        )
        require(
            len({b["architecture"] for _, b in group}) == 1, "Different architectures"
        )
    return tables, groups


def matches(anchor, allocation, chat):
    # One-output graph reservations may change compute, never context storage.
    return anchor is None or (
        anchor[0] == allocation[0] if chat else anchor == allocation
    )


def parse(output, ref, tables, sizes, *, chat=False):
    header, *rows = output.splitlines()
    require(header.split() == [str(ref[k]) for k in META], "Wrong model metadata")
    results = {pair: {} for pair in tables}
    requested = set(sizes)
    for line in rows:
        pair, *values = line.split()
        n, weights, state, compute, repack = map(int, values)
        require(n in requested and pair in tables, "Unexpected context or cache")
        require(
            weights == ref["model_bytes"] and repack == ref["repacked_bytes"],
            "Model bytes changed",
        )
        require(
            state > 0 and compute > 0 and n not in results[pair],
            "Invalid allocation or duplicate",
        )
        anchor = tables[pair].get(str(n))
        require(matches(anchor, [state, compute], chat), "Catalog disagreement")
        results[pair][n] = [state, compute]
    require(all(set(v) == requested for v in results.values()), "Missing native plans")
    return results


def space(args):
    require(
        shutil.disk_usage(args.out).free > args.reserve_gib * 2**30 + 64 * 2**20,
        "Low disk space",
    )
    require(shutil.disk_usage(args.tmp).free > 128 * 2**20, "Low scratch space")


def execute(args, build, data, ref, tables, sizes):
    space(args)
    with tempfile.TemporaryDirectory(dir=args.tmp) as folder:
        first = device.prepare(Path(folder), build, data)
        files = sorted(Path(folder).glob("*.gguf"))
        require(first == files[0] and len(files) == len(build["parts"]), "Wrong parts")
        allocated = sum(f.stat().st_blocks * 512 for f in files)
        require(allocated < 32 * 2**20, "Unexpected template storage")
        mode = "--chat-contexts" if args.chat else "--contexts"
        if len(tables) == 9:
            mode += "-kv"
        result = subprocess.run(
            [
                "prlimit",
                "--as=4294967296",
                "--cpu=300",
                "--core=0",
                "--",
                args.binary,
                mode,
                ",".join(map(str, sizes)),
                first,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
            timeout=1200,
            env={"PATH": os.defpath, "OMP_NUM_THREADS": "1"},
        )
        require(not result.stderr, result.stderr[:300])
        return parse(result.stdout, ref, tables, sizes, chat=args.chat), allocated


def signature(rows):
    raw = json.dumps(rows, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def batch(args, profile, tag, build, data, ref, tables, sizes):
    path = args.out / f"grid-{profile}-{sizes[0]}.json"
    spec = dict(profile=profile, model=list(tag), contexts=list(sizes))
    if not path.exists():
        rows, used = execute(args, build, data, ref, tables, sizes)
        compact = {key: [row[n] for n in sizes] for key, row in rows.items()}
        save(
            path, dict(**spec, plans=compact, sha256=signature(compact), allocated=used)
        )
    record = json.loads(path.read_bytes())
    require(all(record[k] == v for k, v in spec.items()), "Changed batch")
    plans = record["plans"]
    require(
        signature(plans) == record["sha256"] and set(plans) == set(tables),
        "Damaged batch",
    )
    for pair, row in plans.items():
        for n, value in zip(sizes, row, strict=True):
            require(
                len(value) == 2 and all(type(x) is int and x > 0 for x in value),
                "Bad plan",
            )
            require(
                matches(tables[pair].get(str(n)), value, args.chat), "Changed anchor"
            )
    return record


def split_grid(args, tag, build, data, ref, tables, samples):
    """Measure both output limits at all lengths when a file needs a separate plan."""
    sizes = contexts(ref)
    receipt = {}
    for chat in (False, True):
        mode = "chat" if chat else "batch"
        child = argparse.Namespace(**(vars(args) | {"chat": chat}))
        profile = mode + "-" + signature(tag)
        digests = []
        values = {key: [] for key in tables}
        for pos in range(0, len(sizes), BATCH):
            record = batch(
                child, profile, tag, build, data, ref, tables, sizes[pos : pos + BATCH]
            )
            digests.append(record["sha256"])
            if chat == args.chat:
                for key, row in record["plans"].items():
                    values[key].extend(row)
        if chat == args.chat:
            selected = {
                k: [v[sizes.index(n)] for n in samples["contexts"]]
                for k, v in values.items()
            }
            require(
                signature(selected) == samples["sha256"],
                "Full build plan differs from its probes",
            )
        receipt[mode] = signature(digests)
    return receipt


def check(args, profile, tag, build, data, ref, tables, dense):
    sizes = held_out(tag, ref, tables["f16"])
    expected = {
        key: [row[(n - FIRST) // STEP] for n in sizes] for key, row in dense.items()
    }
    path = args.out / f"check-{signature(tag)}.json"
    spec = dict(profile=profile, model=list(tag), contexts=sizes)
    if not path.exists():
        samples = args.out / f"separate-{signature(tag)}.json"
        if not samples.exists():
            rows, used = execute(args, build, data, ref, tables, sizes)
            actual = {key: [row[n] for n in sizes] for key, row in rows.items()}
            if actual == expected:
                save(path, dict(**spec, sha256=signature(actual), allocated=used))
            else:
                print("Measuring separate plan", *tag[::2], flush=True)
                save(samples, dict(**spec, sha256=signature(actual), allocated=used))
        if samples.exists():
            probe = json.loads(samples.read_bytes())
            require(
                all(probe[k] == v for k, v in spec.items()), "Changed separate probe"
            )
            require(
                probe["sha256"] != signature(expected), "Unexpected separate profile"
            )
            extra = split_grid(args, tag, build, data, ref, tables, probe)
            save(path, dict(**probe, separate=extra))
    record = json.loads(path.read_bytes())
    require(all(record[k] == v for k, v in spec.items()), "Changed build check")
    require(
        (record["sha256"] != signature(expected)) == ("separate" in record),
        "Expected an exact match or a separate plan",
    )
    if "separate" in record:
        require(
            record["separate"]
            == split_grid(args, tag, build, data, ref, tables, record),
            "Changed separate build plan",
        )
    return record


def inputs(args):
    return dict(
        chat=args.chat,
        binary=sha(args.binary),
        catalog=sha(CATALOG),
        mixed=sha(INDEX),
        archive=device.SHA256,
        runner=sha(Path(__file__)),
        planner=sha(Path(__file__).parents[1] / "planner.cpp"),
    )


def run(args):
    proof = inputs(args)
    manifest = args.out / "inputs.json"
    finish = args.out / "complete.json"
    require(not finish.exists(), "Grid already complete")
    if args.resume:
        require(json.loads(manifest.read_bytes()) == proof, "Changed inputs")
    else:
        save(manifest, proof)
    builds, data = snapshot()
    lookup = {identity(b): b for b in builds}
    catalog = json.loads(CATALOG.read_bytes())
    tables, groups = profiles(catalog, json.loads(INDEX.read_bytes()))
    total = checks = expanded = shared = max_disk = 0
    reports = {}
    separate = {}
    priority = sorted(
        range(len(groups)), key=lambda p: (p not in (12, 0, 13, 39, 45, 77), p != 12, p)
    )
    for p in priority:
        group = groups[p]
        tag, ref = group[0]
        sizes = contexts(ref)
        dense = {k: [] for k in tables[p]}
        digests = []
        print(
            "Profile",
            p,
            "of",
            len(groups),
            *tag[::2],
            len(sizes),
            "contexts",
            flush=True,
        )
        for pos in range(0, len(sizes), BATCH):
            part = batch(
                args,
                p,
                tag,
                lookup[tag],
                data,
                ref,
                tables[p],
                sizes[pos : pos + BATCH],
            )
            for pair, values in part["plans"].items():
                dense[pair].extend(values)
                total += len(values)
                expanded += len(values) * len(group)
            max_disk = max(max_disk, part["allocated"])
            digests.append(part["sha256"])
        probes = []
        for other, variant in group[1:]:
            record = check(
                args, p, other, lookup[other], data, variant, tables[p], dense
            )
            max_disk = max(max_disk, record["allocated"])
            checks += len(record["contexts"]) * len(dense)
            shared += 1
            probes.append(record)
            if "separate" in record:
                separate[signature(other)] = record["separate"]
        reports[str(p)] = dict(grid=signature(digests), checks=signature(probes))
        print(
            "Native grid",
            total,
            "probes",
            checks,
            "other builds",
            shared,
            "max scratch",
            max_disk,
            flush=True,
        )
    require(
        proof == inputs(args) and shared + len(groups) == len(builds),
        "Inputs changed or missing builds",
    )
    report = dict(
        inputs=proof,
        profiles=reports,
        native=total,
        checks=checks,
        expanded=expanded,
        representatives=len(groups),
        other_builds=shared,
        max_scratch_bytes=max_disk,
        separate=separate,
    )
    inherited = args.out / "resumed-from.json"
    if inherited.exists():
        report["resumed_from"] = json.loads(inherited.read_bytes())
    save(finish, report)
    print({k: v for k, v in report.items() if isinstance(v, int)}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORK / "aligned-plans")
    parser.add_argument("--binary", type=Path, default=WORK / "planner")
    parser.add_argument("--tmp", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--reserve-gib", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--chat", action="store_true", help="Reserve one text output as in llama-cli"
    )
    args = parser.parse_args()
    require(args.reserve_gib >= 1, "Invalid disk reserve")
    os.umask(0o077)
    if not args.resume:
        args.out.mkdir()
    with (args.out / "run.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
