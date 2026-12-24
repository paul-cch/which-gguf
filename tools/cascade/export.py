"""Verify the frozen Cascade 3 evidence and build the browser tables."""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from layouts import FORMATS, PLANS, TENSORS
from reference import HERE
from study import INVENTORY, ORACLE, require, sha

ROOT = HERE.parents[1]
DATA = ROOT / "data"
PAGE = ROOT / "docs/cascade-3"
REPORT = "41930a4cf6d30f3885f8615a6cbb9a9d0128f79660e081ef9fd0cb3112fb2d2a"
INPUTS = {
    "plans": "3f53c54b2fc3af94cf6645276803112f34cca74ce263ca23b0dec1dafbef497d",
    "tensors": "7fdd5db1cdb56b56f74fca4d5c6f9e08a002bfabc098903f8cb7d7f6135a32ab",
}
TEXT = {"first_sha256", "key_type", "value_type", "name", "type"}
CONTEXTS = [2**n for n in range(11, 21)]
GRID = list(itertools.product(FORMATS, FORMATS, CONTEXTS))


def load(name, fields, folder):
    dest = DATA / f"cascade-3-{name}.parquet"
    columns = ["first_sha256", *fields]
    schema = pa.schema([(k, pa.string() if k in TEXT else pa.int64()) for k in columns])
    if folder:
        source = folder / f"{name}.csv"
        require(sha(source.read_bytes()) == INPUTS[name], "Replayed CSV differs")
        with source.open(newline="") as stream:
            data = list(csv.DictReader(stream))
        require(list(data[0]) == columns, "Unexpected columns")
        for row in data:
            for key in set(columns) - TEXT:
                row[key] = int(row[key])
        packed = pa.Table.from_pylist(data, schema=schema)
        if not dest.exists():
            with dest.open("xb") as file:
                pq.write_table(packed, file, compression="zstd")
    table = pq.read_table(dest)
    require(table.schema == schema, "Unexpected Parquet schema")
    rows = table.to_pylist()
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    require(sha(buf.getvalue().encode()) == INPUTS[name], "CSV round trip differs")
    result = defaultdict(list)
    for row in rows:
        result[row.pop("first_sha256")].append(row)
    print(name, len(rows), "rows across", len(result), "builds")
    return result


def prompt_results():
    raw = (DATA / "cascade-3-prompts.json").read_bytes()
    require(sha(raw) == REPORT, "Prompt results changed")
    results = json.loads(raw)
    require(results["reference_sha256"] == ORACLE, "Unexpected reference")
    checks = results["cases"]
    require(
        len(checks) == 36 and len({c["sha256"] for c in checks}) == 20,
        "Different cases",
    )
    before, after = results["streams"]
    require(before["bos"] and not after["bos"], "Override did not change BOS")
    require(
        before["scores"] == [["extra_bos", c["with_bos_sha256"]] for c in checks],
        "Original mismatch",
    )
    require(
        after["scores"] == [["match", c["sha256"]] for c in checks], "Override mismatch"
    )
    return results


def label(path):
    stem = Path(path).stem.removesuffix("-00001-of-00002")
    return re.sub(
        r"^(?:Nemotron-(?:Labs-)?Cascade-?3(?:-30B)?-A3B|Nemotron-Labs-Cascade3|cascade-3)[.-]",
        "",
        stem,
        flags=re.IGNORECASE,
    )


def compile_files(plans, tensors, report):
    files, grids, dictionary = [], [], {}
    summary = []
    for build, test in zip(INVENTORY["builds"], report["results"], strict=True):
        first = build["parts"][0]
        key = first["sha256"]
        require(
            key == test["file"]
            and test["add_bos"]
            and (test["original"], test["override"]) == (0, 1),
            "Unverified file",
        )
        require(
            test["template_sha256"]
            == INVENTORY["nvidia"]["files"]["chat_template.jinja"],
            "Different template",
        )
        rows = tensors.pop(key)
        grid = plans.pop(key)
        require(
            [(row["key_type"], row["value_type"], row["context"]) for row in grid]
            == GRID,
            "Missing plans",
        )
        weights = sum(row["size"] for row in rows)
        require(
            {r["weights"] for r in grid} == {weights},
            "Unexpected CPU weight allocation",
        )
        profile = [[r["state"], r["compute"]] for r in grid]
        if profile not in grids:
            grids.append(profile)
        ids = []
        for row in rows:
            dims = tuple(row["ne" + str(i)] for i in range(4))
            require(math.prod(dims) == row["elements"], "Incorrect element count")
            spec = (row["name"], row["type"], row["size"], *dims)
            ids.append(dictionary.setdefault(spec, len(dictionary)))
        down = [v for v in rows if v["name"].endswith(".ffn_down_exps.weight")]
        up = [v for v in rows if v["name"].endswith(".ffn_up_exps.weight")]
        require(len(down) == len(up) == 23, "Expected 23 routed blocks")
        n = sum(r["ne2"] for r in down)
        require(n == sum(r["ne2"] for r in up), "Inconsistent expert count")
        layout = {
            (1856, 2944): "standard",
            (2048, 2944): "padded",
            (1856, 1472): "pruned",
        }[down[0]["ne0"], n]
        require(len({x["ne0"] for x in down}) == 1, "Different expert widths")
        total = sum(p["bytes"] for p in build["parts"])
        item = {
            "repo": build["repo"],
            "revision": build["revision"],
            "path": first["path"],
            "label": label(first["path"]),
            "id": key[:12],
            "sha": key,
            "first": first["bytes"],
            "parts": len(build["parts"]),
            "bytes": total,
            "header": first["header_bytes"],
            "digest": first["header_sha256"],
            "changed": test["other_header_sha256"],
            "offset": test["offset"],
            "layout": layout,
            "experts": n,
            "weights": weights,
            "profile": grids.index(profile),
            "tensors": ids,
        }
        files.append(item)
        summary.append(
            {
                "repo": item["repo"],
                "revision": item["revision"],
                "first_file": item["path"],
                "first_sha256": key,
                "parts": item["parts"],
                "file_bytes": total,
                "tensor_bytes": weights,
                "tensors": len(rows),
                "layout": layout,
                "routed_experts": n,
                "expert_bytes": sum(x["size"] for x in down + up),
                "expert_types": " ".join(sorted({x["type"] for x in down + up})),
                "add_bos": True,
                "cases": len(report["cases"]),
                "default_matches": 0,
                "override_matches": len(report["cases"]),
                "header_bytes": item["header"],
                "header_sha256": item["digest"],
            }
        )
    require(not plans and not tensors, "Unknown study files")
    require(
        len(files) == len({row["id"] for row in files}) == 127, "Duplicate file IDs"
    )
    require(len({row["repo"] for row in files}) == 18, "Unexpected repository count")
    require(
        Counter(f["layout"] for f in files)
        == {"standard": 121, "padded": 5, "pruned": 1},
        "Changed layouts",
    )
    headers = {(f["first"], f["digest"]) for f in files}
    require(
        len(headers) == 123
        and all((f["first"], f["changed"]) not in headers for f in files),
        "Header conflict",
    )
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(summary[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)
    data = {
        "schema": 1,
        "files": files,
        "tensors": list(dictionary),
        "profiles": grids,
        "formats": FORMATS,
        "contexts": CONTEXTS,
        "cases": [[c["case"], c["tokens"]] for c in report["cases"]],
    }
    return table.getvalue().encode(), data, summary


def prompt_rows(report):
    """Unpack the two shared token streams into queryable per-file checks."""
    for result in report["results"]:
        for mode in ("original", "override"):
            stream = report["streams"][result[mode]]
            for case, (status, observed) in zip(
                report["cases"], stream["scores"], strict=True
            ):
                history, thinking = case["case"].split("/")
                require(status in ("match", "extra_bos"), "Unexpected token result")
                yield {
                    "first_sha256": result["file"],
                    "mode": mode,
                    "add_bos": stream["bos"],
                    "history": history,
                    "thinking": thinking,
                    "reference_tokens": case["tokens"],
                    "observed_tokens": case["tokens"] + int(status == "extra_bos"),
                    "status": status,
                    "reference_sha256": case["sha256"],
                    "observed_sha256": observed,
                }


def check_parquet(name, rows, write):
    path = DATA / f"cascade-3-{name}.parquet"
    expected = pa.Table.from_pylist(rows)
    if write and not path.exists():
        with path.open("xb") as file:
            pq.write_table(expected, file, compression="zstd")
    require(pq.read_table(path).equals(expected), f"Unexpected {name} rows")
    print(path.name, len(rows), "rows", sha(path.read_bytes()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--from-csv", type=Path, help="directory written by layouts.py")
    cli.add_argument("--write", action="store_true", help="create missing exports")
    args = cli.parse_args()
    report = prompt_results()
    plans = load("plans", PLANS, args.from_csv)
    tensors = load("tensors", TENSORS, args.from_csv)
    table, data, summary = compile_files(plans, tensors, report)
    check_parquet("files", summary, args.write)
    check_parquet("prompts", list(prompt_rows(report)), args.write)
    payload = json.dumps(
        data, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    require("<" not in payload and ">" not in payload, "Unexpected markup")
    script = f"const CascadeData={payload};\n".encode()
    for path, content in (
        (DATA / "cascade-3-files.csv", table),
        (PAGE / "data.js", script),
    ):
        if args.write and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(content)
        require(path.read_bytes() == content, f"Unexpected {path.name}")
        print(path.name, len(content), sha(content))


if __name__ == "__main__":
    main()
