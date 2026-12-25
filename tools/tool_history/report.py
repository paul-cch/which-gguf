"""Check the recorded llama.cpp calls and build the web data and per-case table."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = HERE.parents[1] / "docs" / "tool-calls"
DORY = "82753bef5cedc4932c1ed509b5c9a12be680fd86d1adb65bc3f7398d11c8eebc"
QWEN = "7f0e529032c25183bcd66c7f238da2d377f43be754a94e2725a58c4e16d2ed67"
REVISIONS = {
    "main": "cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4",
    "dory": "c7a2009584dce855eb7dece379010e89f1ceb521",
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def read(name):
    return json.loads((HERE / name).read_bytes())


def original(body):
    return body["messages"][1]["tool_calls"][0]["function"]


def result(body, calls):
    if not calls:
        return "lost"
    want = original(body)
    if len(calls) != 1 or calls[0]["name"] != want["name"]:
        return "changed"
    try:
        # Distinguish true from 1, JSON null from "null", and keep list order.
        expected = json.dumps(json.loads(want["arguments"]), sort_keys=True)
        actual = json.dumps(json.loads(calls[0]["arguments"]), sort_keys=True)
    except ValueError:
        return "invalid"
    return "same" if expected == actual else "changed"


def catalog():
    with (HERE / "sources.csv").open(newline="", encoding="utf-8") as file:
        sources = list(csv.DictReader(file))
    index, files = {}, []
    for row in sources:
        name = row["template"]
        has_override = bool(row["override"])
        spec = {
            "sha": name,
            "size": int(row["length"]),
            "rule": row["rule"] or None,
            "override": row["override"] or None,
        }
        assert has_override == bool(row["rule"]) and len(name) == 64
        assert index.setdefault(name, spec) == spec
        if row["sha256"]:
            start, end = int(row["sample_start"]), int(row["metadata_end"])
            offset = int(row["offset"])
            assert (
                0 <= start < offset < offset + spec["size"] <= end <= int(row["bytes"])
            )
            assert len(row["sha256"]) == len(row["sample_sha256"]) == 64
        files.append(
            {k: row[k] for k in ("group", "repo", "revision", "path", "template")}
        )
    assert len(files) == 237 and len(index) == 26
    assert len({r["sha256"] for r in sources if r["sha256"]}) == 205
    return index, files


def measurements(index, fixtures):
    owners = {key: key for key in index}
    owners.update(
        {row["override"]: key for key, row in index.items() if row["override"]}
    )
    assert len(owners) == 44
    records = defaultdict(list)
    table = []
    with gzip.open(HERE / "native.jsonl.gz", "rt", encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            engine, digest = item["runtime"], item["template"]
            parent = owners[digest]
            name = item["case"]
            body = fixtures[name]
            status = result(body, item["calls"])
            assert status == item["outcome"] and item["format"] == "peg-native"
            assert item["rendered"].count("<function=preview>") == 1
            records[engine, digest].append(item)
            table.append(
                {
                    "case_id": name,
                    "runtime": "llama.cpp b13638"
                    if engine == "main"
                    else "shan18 Dory",
                    "version": "original" if parent == digest else "override",
                    "thinking": item["thinking"],
                    "outcome": status,
                    "expected_arguments": original(body)["arguments"],
                    "parsed_calls": compact(item["calls"]),
                    "rendered_call": item["rendered"],
                    "parameter_types": compact(
                        body["tools"][0]["function"]["parameters"]["properties"]
                    ),
                    "generation_prefix": item["prefix"],
                    "format": item["format"],
                    "original_sha256": parent,
                    "template_sha256": digest,
                    "runtime_revision": REVISIONS[engine],
                }
            )
    assert len(table) == 2024 and len(records) == 46
    assert set(records) == {("main", key) for key in owners} | {
        ("dory", DORY),
        ("dory", index[DORY]["override"]),
    }
    tables = []
    for (engine, digest), rows in records.items():
        assert [(r["thinking"], r["case"]) for r in rows] == [
            (mode, key) for mode in (False, True) for key in fixtures
        ]
        if engine == "dory":
            for a, b in zip(rows, records["main", digest], strict=True):
                assert dict(a, runtime="main") == b
            continue
        profiles, prefixes = [], []
        for mode in (False, True):
            group = [r for r in rows if r["thinking"] == mode]
            (prefix,) = {r["prefix"] for r in group}
            prefixes.append(prefix)
            profiles.append(
                {
                    r["case"]: {k: r[k] for k in ("rendered", "calls", "outcome")}
                    for r in group
                }
            )
        assert profiles[0] == profiles[1]
        if profiles[0] not in tables:
            tables.append(profiles[0])
        payload = "".join(
            compact({k: r[k] for k in ("format", "rendered", "prefix", "calls")}) + "\n"
            for r in rows
        )
        code = "before" if digest == owners[digest] else "after"
        index[owners[digest]][code] = {
            "table": tables.index(profiles[0]),
            "prefix": prefixes,
            "check": sha(payload.encode()),
        }
    assert len(tables) == 3
    return table, tables


def servers(index, tables, fixtures):
    checked = read("servers.json")
    for server, results in checked.items():
        template = index[DORY if server == "dory" else QWEN]
        for kind, field in (("original", "before"), ("proposed", "after")):
            saved = results[kind]
            assert [(r["thinking"], r["id"]) for r in saved] == [
                (mode, key) for mode in (False, True) for key in fixtures
            ]
            for test in saved:
                case = tables[template[field]["table"]][test["id"]]
                assert test["call_sha256"] == sha(case["rendered"].encode())
    # Keep generation separate. Both files got the same outputs on all 22
    # echo requests. The two quantizations are paired checks of one model.
    assert set(checked) == {"dory", "q3", "q4"}
    assert checked["q3"]["gguf"] != checked["q4"]["gguf"]
    generated = {}
    for kind in ("original", "proposed"):
        name = kind + "_echo"
        cases = checked["q4"][name]
        assert cases == checked["q3"][name]
        assert [x["id"] for x in cases] == list(fixtures)
        for case in cases:
            key = case["id"]
            (call,) = case["output"]
            assert call["name"] == "preview" and case["reason"] == "tool_calls"
            exact = result(fixtures[key], case["output"]) == "same"
            assert exact == case["exact"]
            generated.setdefault(key, []).append(call["arguments"])
    return generated


def generate():
    index, files = catalog()
    fixtures = read("cases.json")
    assert len(fixtures) == 22
    table, profiles = measurements(index, fixtures)
    echo = servers(index, profiles, fixtures)
    sample = (HERE / "example.jinja").read_bytes()
    assert (
        sha(sample)
        == "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
    )
    wasm = (SITE / "engine.wasm").read_bytes()
    data = {
        "schema": 1,
        "engine": {"size": len(wasm), "sha": sha(wasm)},
        "templates": list(index.values()),
        "sources": files,
        "rules": read("changes.json"),
        "tests": fixtures,
        "results": profiles,
        "echo": echo,
        "example": sample.decode(),
    }
    return data, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument(
        "--parquet", action="store_true", help="Also write the Hub table using PyArrow"
    )
    args = parser.parse_args()
    data, rows = generate()
    args.output.mkdir()
    with (args.output / "tool_history.csv").open(
        "x", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    text = (
        "// Generated by tools/tool_history/report.py. The Qwen example is Apache-2.0. See notices.txt.\n"
        "const ToolCases = " + compact(data).replace("<", "\\u003c") + ";\n"
        "if (typeof module !== 'undefined') module.exports = ToolCases;\n"
    )
    (args.output / "data.js").write_bytes(text.encode())
    with (args.output / "echo.csv").open("x", encoding="utf-8", newline="") as file:
        echoes = read("servers.json")
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "quant",
                "case_id",
                "version",
                "expected_arguments",
                "generated_arguments",
                "exact",
                "prompt_tokens",
                "completion_tokens",
                "gguf_sha256",
            ]
        )
        for quant in ("q3", "q4"):
            row = echoes[quant]
            for kind in ("original", "proposed"):
                for case in row[kind + "_echo"]:
                    key = case["id"]
                    writer.writerow(
                        [
                            row["quant"],
                            key,
                            "original" if kind == "original" else "override",
                            original(data["tests"][key])["arguments"],
                            case["output"][0]["arguments"],
                            case["exact"],
                            case["prompt_tokens"],
                            case["tokens"],
                            row["gguf"],
                        ]
                    )
    if args.parquet:
        import pyarrow as pa
        import pyarrow.parquet as pq

        parquet = args.output / "tool_history.parquet"
        pq.write_table(pa.Table.from_pylist(rows), parquet, compression="zstd")
        assert pq.read_table(parquet).to_pylist() == rows
    print(len(data["sources"]), "sources,", len(rows), "render and parse checks")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to keep the consistency checks enabled.")
    main()
