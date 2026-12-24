"""Cross-check aligned CPU plans and export only the native measurements as Parquet."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_grid as grid  # noqa: E402
from plan_export import CATALOG, DATA, INDEX, require, sha  # noqa: E402

OUTPUT = CATALOG.parent / "context-length/plans.json"
LAUNCHES = OUTPUT.with_name("loaded.js")
TABLE = DATA / "context_grid.parquet"
LOADED = DATA / "context-loaded.csv"
# The first batch run used the code published at 593ea0a, before the single-output option.
BATCH_SOURCE = (
    "6e647904fb4ae72c319f8e884d246f82ce07f074ab3a2ab0b570d44ad024e265",
    "5fa0ce7417c543c3568a0cdc21718205c48723c777e3210259e733640a0ba2a5",
)


def pack(values):
    """First reading, followed by (number of steps, exact signed byte delta) runs."""
    codes = [values[0]]
    diffs = (b - a for a, b in itertools.pairwise(values))
    for delta, steps in itertools.groupby(diffs):
        codes.extend((sum(1 for _ in steps), delta))
    return codes


def unpack(codes, length):
    require(
        type(codes) is list
        and len(codes) % 2 == 1
        and all(type(n) is int for n in codes),
        "Invalid series",
    )
    values = [codes[0]]
    for count, delta in zip(codes[1::2], codes[2::2], strict=True):
        require(0 < count <= length - len(values), "Invalid series length")
        start = values[-1]
        values.extend(start + i * delta for i in range(1, count + 1))
    require(
        len(values) == length and all(0 < n < 2**53 for n in values),
        "Invalid allocation",
    )
    return values


def specs(catalog):
    return dict(
        schema=2,
        first=grid.FIRST,
        last=grid.LAST,
        step=grid.STEP,
        columns=["context_bytes", "compute_bytes", "chat_compute_bytes"],
        llama_cpp=catalog["llama_cpp"],
        snapshot=catalog["snapshot"],
        catalog_sha256=sha(CATALOG),
        mixed_sha256=sha(INDEX),
        template_sha256=grid.device.SHA256,
    )


def vocabulary(groups):
    """Match the count of original tokenizer entries to each build and profile."""
    builds, _ = grid.snapshot()
    counts = {}
    for build in builds:
        entries = [
            part["vocab_count"] for part in build["parts"] if part["vocab_count"]
        ]
        require(
            len(entries) == 1 and 0 < entries[0] <= 2000000,
            "Expected a single token directory",
        )
        counts[grid.identity(build)] = entries[0]
    result = []
    for group in groups:
        sizes = {counts[tag] for tag, _ in group}
        require(len(sizes) == 1, "Different vocabulary sizes in one profile")
        result.append(sizes.pop())
    return result


def file_key(build):
    """Distinguish builds by all file digests, in part order."""
    return ":".join(f["sha256"] for f in build["files"])


def read_grid(root, p, tag, ref, tables, digest):
    sizes = grid.contexts(ref)
    dense = {key: [] for key in tables}
    digests = []
    for i in range(0, len(sizes), grid.BATCH):
        requested = list(sizes[i : i + grid.BATCH])
        part = json.loads((root / f"grid-{p}-{requested[0]}.json").read_bytes())
        require(
            part["model"] == list(tag)
            and part["profile"] == p
            and part["contexts"] == requested,
            "Unexpected grid sample",
        )
        data = part["plans"]
        require(
            set(data) == set(tables) and grid.signature(data) == part["sha256"],
            "Changed batch",
        )
        for key, row in data.items():
            require(
                len(row) == len(requested)
                and all(
                    len(v) == 2 and all(type(n) is int and 0 < n < 2**53 for n in v)
                    for v in row
                ),
                "Wrong batch length",
            )
            dense[key].extend(row)
        digests.append(part["sha256"])
    require(grid.signature(digests) == digest, "Wrong grid receipt")
    return dense


def select(dense, sizes, samples):
    return {kv: [data[sizes.index(n)] for n in samples] for kv, data in dense.items()}


def read_profile(root, p, group, tables, receipt):
    (tag, ref), *others = group
    sizes = grid.contexts(ref)
    dense = read_grid(root, p, tag, ref, tables, receipt["grid"])
    probes = []
    extra = {}
    for key, build in others:
        record = json.loads((root / f"check-{grid.signature(key)}.json").read_bytes())
        samples = grid.held_out(key, build, tables["f16"])
        require(
            record["model"] == list(key)
            and record["profile"] == p
            and record["contexts"] == samples,
            "Unexpected probe sample",
        )
        checked = select(dense, sizes, samples)
        mismatch = record["sha256"] != grid.signature(checked)
        require(mismatch == ("separate" in record), "Unexplained probe result")
        if mismatch:
            ident = grid.signature(key)
            saved = json.loads((root / f"separate-{ident}.json").read_bytes())
            proof = record["separate"]
            require(
                record == dict(saved, separate=proof)
                and set(proof) == {"batch", "chat"},
                "Incorrect separate probe",
            )
            pair = {
                mode: read_grid(
                    root, f"{mode}-{ident}", key, build, tables, proof[mode]
                )
                for mode in ("batch", "chat")
            }
            extra[key] = combine(pair["batch"], pair["chat"])
        probes.append(record)
    require(grid.signature(probes) == receipt["checks"], "Wrong probe receipt")
    return dense, probes, extra


def paired_profile(folder, interactive, p, group, tables, receipt, second):
    batch, probes, first_extra = read_profile(folder, p, group, tables, receipt)
    chat, other_probes, second_extra = read_profile(
        interactive, p, group, tables, second
    )
    dense = combine(batch, chat)
    extra = {}
    for (tag, build), base, single in zip(group[1:], probes, other_probes, strict=True):
        if tag not in first_extra and tag not in second_extra:
            continue
        if tag in first_extra and tag in second_extra:
            require(first_extra[tag] == second_extra[tag], "Separate runs disagree")
        actual = first_extra.get(tag) or second_extra[tag]
        require(actual != dense, "Redundant separate plan")
        sizes = grid.contexts(build)
        for column, record in ((1, base), (2, single)):
            rows = select(actual, sizes, record["contexts"])
            sample = {k: [[r[0], r[column]] for r in v] for k, v in rows.items()}
            require(
                grid.signature(sample) == record["sha256"],
                "Separate plan differs from probes",
            )
        key = file_key(build)
        require(extra.setdefault(key, actual) == actual, "Conflicting file plans")
    return dense, extra, probes, other_probes


def encode(dense, series, lookup):
    def column(values):
        key = tuple(pack(values))
        if key not in lookup:
            lookup[key] = len(series)
            series.append(list(key))
        return lookup[key]

    return {
        pair: [column(values) for values in zip(*plans, strict=True)]
        for pair, plans in dense.items()
    }


def expand(data, p, group, tables, specific=None):
    spec = data["profiles"][p] if specific is None else data["separate"][specific]
    require(set(spec) == set(tables), "Missing cache formats")
    sizes = grid.contexts(group[0][1])
    dense = {}
    for pair, indices in spec.items():
        require(
            len(indices) == 3
            and all(
                type(idx) is int and 0 <= idx < len(data["series"]) for idx in indices
            ),
            "Invalid index",
        )
        columns = [unpack(data["series"][idx], len(sizes)) for idx in indices]
        dense[pair] = [list(row) for row in zip(*columns, strict=True)]
        for n, value in tables[pair].items():
            require(
                dense[pair][sizes.index(int(n))][:2] == value,
                "Disagreement at a catalog size",
            )
    return dense


def rows_for(p, group, tables, data):
    shared = expand(data, p, group, tables)
    vocab = data["vocab_counts"][p]
    for i, (tag, b) in enumerate(group):
        repo, revision, quant = tag
        sizes = grid.contexts(b)
        key = file_key(b)
        separate = key in data["separate"]
        dense = expand(data, p, group, tables, key) if separate else shared
        require(not separate or (i and shared != dense), "Invalid separate build")
        selected = grid.held_out(tag, b, tables["f16"]) if i and not separate else sizes
        info = dict(
            build_specific=separate,
            profile=p,
            vocab_tokens=vocab,
            representative=i == 0,
            repo_id=repo,
            revision=revision,
            quant=quant,
            architecture=b["architecture"],
            model_bytes=b["model_bytes"],
            repacked_bytes=b["repacked_bytes"],
        )
        for pair in sorted(dense):
            k, _, v = pair.partition(":")
            for n in selected:
                state, compute, chat = dense[pair][sizes.index(n)]
                yield dict(
                    **info,
                    context_tokens=n,
                    key_type=k,
                    value_type=v or k,
                    context_bytes=state,
                    compute_bytes=compute,
                    total_bytes=b["model_bytes"] + state + compute,
                    chat_compute_bytes=chat,
                    chat_total_bytes=b["model_bytes"] + state + chat + 4 * vocab,
                    batch_output_bytes=4 * 512 * vocab,
                    copied_logits_bytes=4 * (n // 2) * vocab,
                    scoring_total_bytes=b["model_bytes"]
                    + state
                    + compute
                    + 4 * (512 + n // 2) * vocab,
                )


def metadata(folder, groups, chat):
    receipt = json.loads((folder / "complete.json").read_bytes())
    proof = json.loads((folder / "inputs.json").read_bytes())
    code = proof["runner"], proof["planner"]
    current = sha(Path(grid.__file__)), sha(CATALOG.parents[1] / "tools/planner.cpp")
    require(
        proof == receipt["inputs"]
        and proof["catalog"] == sha(CATALOG)
        and proof["mixed"] == sha(INDEX)
        and proof["archive"] == grid.device.SHA256
        and (
            (code == current and proof.get("chat") is chat)
            or (code == BATCH_SOURCE and "chat" not in proof and not chat)
        ),
        "Changed native inputs",
    )
    require(
        set(receipt["profiles"]) == {str(p) for p in range(len(groups))},
        "Missing native profiles",
    )
    prior = folder / "resumed-from.json"
    if prior.exists() or "resumed_from" in receipt:
        record = json.loads(prior.read_bytes())
        require(
            record == receipt["resumed_from"]
            and chat
            and record["previous"]
            == dict(
                proof,
                runner="c5dc989b287b72fe0fc06d64aa27e7df69cfef0a74a99c57747f310894b3f93f",
            )
            and record["records"] == 1059
            and record["files_sha256"]
            == "09001233a6101bcfecc25e6ce41d46ac89acb59faa8156a4d339f79e761dff23",
            "Unexpected inherited measurements",
        )
    return receipt


def combine(batch, chat):
    require(batch.keys() == chat.keys(), "Different cache pairs")
    result = {}
    for pair, values in batch.items():
        result[pair] = []
        for (state, tmp), (other, single) in zip(values, chat[pair], strict=True):
            require(state == other, "Output limit changed context allocation")
            result[pair].append([state, tmp, single])
    return result


def coverage(data, tables, groups):
    counts = dict(
        native=0,
        checks=0,
        expanded=0,
        representatives=len(groups),
        other_builds=0,
        separate_builds=0,
        separate_native=0,
        repeated_checks=0,
    )
    seen = set()
    for table, group in zip(tables, groups, strict=True):
        count = len(grid.contexts(group[0][1])) * len(table)
        counts["native"] += count
        counts["expanded"] += count * len(group)
        counts["other_builds"] += len(group) - 1
        for tag, b in group[1:]:
            probes = len(grid.held_out(tag, b, table["f16"])) * len(table)
            counts["checks"] += probes
            key = file_key(b)
            if key in data["separate"]:
                seen.add(key)
                counts["separate_builds"] += 1
                counts["separate_native"] += count
                counts["repeated_checks"] += probes
    require(seen == set(data["separate"]), "Unknown separate file plan")
    counts["published_rows"] = (
        counts["native"]
        + counts["separate_native"]
        + counts["checks"]
        - counts["repeated_checks"]
    )
    return counts


def assemble(folder, interactive, catalog, tables, groups, receipt, second, ids):
    data = specs(catalog)
    data.update(series=[], profiles=[], separate={}, vocab_counts=vocabulary(groups))
    lookup = {}
    recorded = [{}, {}]
    for index, (p, table, group) in enumerate(zip(ids, tables, groups, strict=True)):
        dense, extra, probes, other = paired_profile(
            folder,
            interactive,
            p,
            group,
            table,
            receipt["profiles"][str(p)],
            second["profiles"][str(p)],
        )
        for target, records in zip(recorded, (probes, other), strict=True):
            for entry in records:
                if "separate" in entry:
                    target[grid.signature(entry["model"])] = entry["separate"]
        data["profiles"].append(encode(dense, data["series"], lookup))
        require(
            dense == expand(data, index, group, table),
            "Compression changed the native plan",
        )
        for key, values in extra.items():
            spec = encode(values, data["series"], lookup)
            require(
                data["separate"].setdefault(key, spec) == spec
                and values == expand(data, index, group, table, key),
                "Compression changed a separate plan",
            )
    for manifest, found in zip((receipt, second), recorded, strict=True):
        require(manifest.get("separate", {}) == found, "Wrong separate build receipt")
    data["counts"] = coverage(data, tables, groups)
    return data


def read_native(folder, interactive, catalog, tables, groups):
    receipt = metadata(folder, groups, False)
    second = metadata(interactive, groups, True)
    data = assemble(
        folder,
        interactive,
        catalog,
        tables,
        groups,
        receipt,
        second,
        range(len(groups)),
    )
    counts = data["counts"]
    require(
        all(
            counts[k] == receipt[k] == second[k]
            for k in ("native", "checks", "expanded", "representatives", "other_builds")
        ),
        "Mismatched native counts",
    )
    return data


def chunks(data, tables, groups):
    import pyarrow as pa

    for p, (table, group) in enumerate(zip(tables, groups, strict=True)):
        yield pa.Table.from_pylist(list(rows_for(p, group, table, data)))


def write_table(path, data, tables, groups):
    import pyarrow.parquet as pq

    stream = chunks(data, tables, groups)
    first = next(stream)
    encodings = {
        k: "DELTA_BINARY_PACKED"
        for k in (
            "context_tokens",
            "context_bytes",
            "compute_bytes",
            "total_bytes",
            "chat_compute_bytes",
            "chat_total_bytes",
            "copied_logits_bytes",
            "scoring_total_bytes",
        )
    }
    with pq.ParquetWriter(
        path,
        first.schema,
        compression="zstd",
        use_dictionary=False,
        column_encoding=encodings,
    ) as writer:
        for chunk in itertools.chain([first], stream):
            writer.write_table(chunk)


def verify(path, data, catalog, tables, groups):
    import pyarrow.parquet as pq

    require(
        all(data[k] == v for k, v in specs(catalog).items()), "Different index metadata"
    )
    require(
        len(groups) == len(data["profiles"]) == data["counts"]["representatives"],
        "Missing profiles",
    )
    require(
        sum(len(g) - 1 for g in groups) == data["counts"]["other_builds"],
        "Missing builds",
    )
    require(data["vocab_counts"] == vocabulary(groups), "Vocabulary counts differ")
    with pq.ParquetFile(path) as parquet:
        require(parquet.num_row_groups == len(groups), "Different number of row groups")
        total = 0
        for p, chunk in enumerate(chunks(data, tables, groups)):
            require(parquet.read_row_group(p).equals(chunk), "Different Parquet values")
            total += chunk.num_rows
    require(
        coverage(data, tables, groups) == data["counts"]
        and total == data["counts"]["published_rows"],
        "Different plan counts",
    )


def launch_summary(catalog, path, vocab):
    """Derive the browser's real-load table directly from the public CSV."""
    names = {(s["repo"], s["revision"]): s["name"] for s in catalog["sources"]}
    counts = {
        (s["repo"], b["quant"]): vocab[b["profile"]]
        for s in catalog["sources"]
        for b in s["variants"]
    }
    results = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            name = names[row["repo_id"], row["revision"]]
            key, value = row["key_type"], row["value_type"]
            fixed = int(row["model_bytes"]) + int(row["context_bytes"])
            results.append(
                dict(
                    name=name,
                    pair=key if key == value else f"{key}:{value}",
                    batch=fixed + int(row["compute_bytes"]),
                    chat=fixed
                    + int(row["chat_compute_bytes"])
                    + 4 * counts[row["repo_id"], row["quant"]],
                    peak=1024 * int(row["cli_peak_kib"]),
                )
            )
    raw = json.dumps(results, separators=(",", ":"), allow_nan=False)
    return "window.CONTEXT_RUNS=" + raw.replace("<", "\\u003c") + ";\n"


def verify_loaded(data, tables, groups):
    lookup = {tag: (p, ref) for p, group in enumerate(groups) for tag, ref in group}
    seen = set()
    with LOADED.open(newline="") as stream:
        for row in csv.DictReader(stream):
            tag = row["repo_id"], row["revision"], row["quant"]
            p, ref = lookup[tag]
            k, v = row["key_type"], row["value_type"]
            pair = k if k == v else f"{k}:{v}"
            require(
                (tag, pair) not in seen
                and row["file_sha256"] == ref["files"][0]["sha256"]
                and tag[2] == "Q4_K_M"
                and len(ref["files"]) == 1,
                "Unexpected loaded file",
            )
            seen.add((tag, pair))
            n = int(row["context_tokens"])
            key = file_key(ref)
            values = expand(
                data, p, groups[p], tables[p], key if key in data["separate"] else None
            )[pair][grid.contexts(ref).index(n)]
            require(
                n == 6400
                and int(row["model_bytes"]) == ref["model_bytes"]
                and int(row["repacked_bytes"]) == ref["repacked_bytes"]
                and values == [int(row[k]) for k in data["columns"]],
                "Full file differs from plan",
            )
            require(
                int(row["cli_peak_kib"]) > 0
                and row["cli_revision"] == "cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4"
                and row["context_match"] == row["compute_match"] == "1"
                and abs(float(row["cli_compute_mib"]) - values[2] / 2**20) <= 0.005001
                and abs(float(row["cli_context_mib"]) - values[0] / 2**20) <= 0.030001,
                "Different CLI buffer sizes",
            )
    require(
        len(seen) == 18
        and len({k for k, _ in seen}) == 6
        and {v for _, v in seen} == {"f16", "q8_0:q4_0", "q4_0:q8_0"},
        "Incomplete loaded controls",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native", type=Path, help="Complete context_grid.py output directory"
    )
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--chat", type=Path, help="Companion context_grid.py --chat output directory"
    )
    args = parser.parse_args()
    if bool(args.chat) != bool(args.native) or (args.write and not args.native):
        parser.error(
            "Provide both --native and --chat when reading or exporting new measurements"
        )
    catalog = json.loads(CATALOG.read_bytes())
    tables, groups = grid.profiles(catalog, json.loads(INDEX.read_bytes()))
    data = (
        read_native(args.native, args.chat, catalog, tables, groups)
        if args.native
        else json.loads(OUTPUT.read_bytes())
    )
    verify_loaded(data, tables, groups)
    launches = launch_summary(catalog, LOADED, data["vocab_counts"])
    if args.write:
        write_table(TABLE, data, tables, groups)
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        LAUNCHES.write_text(launches, encoding="utf-8")
        OUTPUT.write_text(
            json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False)
            + "\n"
        )
    require(json.loads(OUTPUT.read_bytes()) == data, "Different browser data")
    require(
        LAUNCHES.read_text(encoding="utf-8") == launches, "Different CLI measurements"
    )
    verify(TABLE, data, catalog, tables, groups)
    print(
        data["counts"],
        len(data["series"]),
        "unique series,",
        OUTPUT.stat().st_size,
        "index bytes",
    )


if __name__ == "__main__":
    main()
