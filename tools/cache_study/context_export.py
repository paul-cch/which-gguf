"""Cross-check aligned CPU plans and export only the native measurements as Parquet."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_grid as grid  # noqa: E402
from plan_export import CATALOG, DATA, INDEX, require, sha  # noqa: E402

OUTPUT = INDEX.with_name("contexts.json")
TABLE = DATA / "context_grid.parquet"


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
        values.extend(values[-1] + delta for _ in range(count))
    require(
        len(values) == length and all(0 < n < 2**53 for n in values),
        "Invalid allocation",
    )
    return values


def specs(catalog):
    return dict(
        schema=1,
        first=grid.FIRST,
        last=grid.LAST,
        step=grid.STEP,
        llama_cpp=catalog["llama_cpp"],
        snapshot=catalog["snapshot"],
        catalog_sha256=sha(CATALOG),
        mixed_sha256=sha(INDEX),
        template_sha256=grid.device.SHA256,
    )


def read_profile(root, p, group, tables, receipt):
    (tag, ref), *others = group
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
                len(row) == len(requested) and all(len(v) == 2 for v in row),
                "Wrong batch length",
            )
            dense[key].extend(row)
        digests.append(part["sha256"])
    require(grid.signature(digests) == receipt["grid"], "Wrong grid receipt")
    probes = []
    for key, build in others:
        record = json.loads((root / f"check-{grid.signature(key)}.json").read_bytes())
        samples = grid.held_out(key, build, tables["f16"])
        require(
            record["model"] == list(key)
            and record["profile"] == p
            and record["contexts"] == samples,
            "Unexpected probe sample",
        )
        checked = {
            kv: [data[sizes.index(n)] for n in samples] for kv, data in dense.items()
        }
        require(record["sha256"] == grid.signature(checked), "Probe differs from grid")
        probes.append(record)
    require(grid.signature(probes) == receipt["checks"], "Wrong probe receipt")
    return dense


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


def expand(data, p, group, tables):
    spec = data["profiles"][p]
    require(set(spec) == set(tables), "Missing cache formats")
    sizes = grid.contexts(group[0][1])
    dense = {}
    for pair, (a, b) in spec.items():
        require(
            all(type(idx) is int and 0 <= idx < len(data["series"]) for idx in (a, b)),
            "Invalid index",
        )
        state, compute = [unpack(data["series"][idx], len(sizes)) for idx in (a, b)]
        dense[pair] = [list(row) for row in zip(state, compute, strict=True)]
        for n, value in tables[pair].items():
            require(
                dense[pair][sizes.index(int(n))] == value,
                "Disagreement at a catalog size",
            )
    return dense


def rows_for(p, group, tables, dense):
    for i, (tag, b) in enumerate(group):
        repo, revision, quant = tag
        sizes = grid.contexts(b)
        selected = grid.held_out(tag, b, tables["f16"]) if i else sizes
        info = dict(
            profile=p,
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
                state, compute = dense[pair][sizes.index(n)]
                yield dict(
                    **info,
                    context_tokens=n,
                    key_type=k,
                    value_type=v or k,
                    context_bytes=state,
                    compute_bytes=compute,
                    total_bytes=b["model_bytes"] + state + compute,
                )


def read_native(folder, catalog, tables, groups):
    receipt = json.loads((folder / "complete.json").read_bytes())
    proof = json.loads((folder / "inputs.json").read_bytes())
    require(
        proof == receipt["inputs"]
        and proof["catalog"] == sha(CATALOG)
        and proof["mixed"] == sha(INDEX)
        and proof["archive"] == grid.device.SHA256
        and proof["runner"] == sha(Path(grid.__file__))
        and proof["planner"] == sha(CATALOG.parents[1] / "tools/planner.cpp"),
        "Changed native inputs",
    )
    require(
        set(receipt["profiles"]) == {str(p) for p in range(len(groups))},
        "Missing native profiles",
    )
    data = specs(catalog)
    data.update(series=[], profiles=[])
    lookup = {}
    counts = {
        key: 0
        for key in ("native", "checks", "expanded", "representatives", "other_builds")
    }
    for p, (table, group) in enumerate(zip(tables, groups, strict=True)):
        dense = read_profile(folder, p, group, table, receipt["profiles"][str(p)])
        data["profiles"].append(encode(dense, data["series"], lookup))
        require(
            dense == expand(data, p, group, table),
            "Compression changed the native plan",
        )
        count = sum(len(row) for row in dense.values())
        counts["native"] += count
        counts["expanded"] += count * len(group)
        counts["representatives"] += 1
        counts["other_builds"] += len(group) - 1
        counts["checks"] += sum(
            len(grid.held_out(k, b, table["f16"])) * len(table) for k, b in group[1:]
        )
    require(all(v == receipt[k] for k, v in counts.items()), "Mismatched native counts")
    data.update(counts=counts)
    return data


def chunks(data, tables, groups):
    import pyarrow as pa

    for p, (table, group) in enumerate(zip(tables, groups, strict=True)):
        dense = expand(data, p, group, table)
        yield pa.Table.from_pylist(list(rows_for(p, group, table, dense)))


def write_table(path, data, tables, groups):
    import pyarrow.parquet as pq

    stream = chunks(data, tables, groups)
    first = next(stream)
    encodings = {
        k: "DELTA_BINARY_PACKED"
        for k in ("context_tokens", "context_bytes", "compute_bytes", "total_bytes")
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
    with pq.ParquetFile(path) as parquet:
        require(parquet.num_row_groups == len(groups), "Different number of row groups")
        total = native = expanded = 0
        for p, chunk in enumerate(chunks(data, tables, groups)):
            require(parquet.read_row_group(p).equals(chunk), "Different Parquet values")
            count = len(grid.contexts(groups[p][0][1])) * len(tables[p])
            native += count
            total += chunk.num_rows
            expanded += count * len(groups[p])
    require(
        (native, total - native, expanded)
        == tuple(data["counts"][key] for key in ("native", "checks", "expanded")),
        "Different plan counts",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native", type=Path, help="Complete context_grid.py output directory"
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write and not args.native:
        parser.error("--write requires --native")
    catalog = json.loads(CATALOG.read_bytes())
    tables, groups = grid.profiles(catalog, json.loads(INDEX.read_bytes()))
    data = (
        read_native(args.native, catalog, tables, groups)
        if args.native
        else json.loads(OUTPUT.read_bytes())
    )
    if args.write:
        write_table(TABLE, data, tables, groups)
        OUTPUT.write_text(
            json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False)
            + "\n"
        )
    require(json.loads(OUTPUT.read_bytes()) == data, "Different browser data")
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
