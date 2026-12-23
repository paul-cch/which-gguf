"""Cross-check all default and override sequences, then export scores and file identifiers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WEB = ROOT / "docs/mistral-5-nano"
DATA = ROOT / "data"
REFERENCE = "a827147b1275cdeb6b417a1fa665baa334288295c3297aaa57d90da08efa3278"
TEMPLATE = "4cd6d842cba2a13e460a2049cc8ced4a0dfcae4daf37648e20240170dc368986"
PROTOCOL = "0500ed1b1ce60913f18cb46864bab73941bd5e0b"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ids_digest(tokens):
    return digest(b"".join(t.to_bytes(4, "little") for t in tokens))


def check(raw, build, expected, actual, template):
    meta = {
        "repo_id": build["repo"],
        "revision": build["revision"],
        "quant": build["quant"],
        "embedded_template_sha256": build["template"],
        "override_sha256": template,
    }
    meta.update({k: expected[k] for k in ("category", "history", "effort")})
    tokens = expected["tokens"]
    a = actual.get("tokens")
    require(bool(a) != ("error" in actual), "Malformed response")
    pos = None
    status = "rejected"
    if a:
        require(all(type(i) is int and 0 <= i < 262144 for i in a), "Bad token ID")
        pos = next(
            (
                j
                for j, (lft, rgt) in enumerate(itertools.zip_longest(tokens, a))
                if lft != rgt
            ),
            None,
        )
        status = "match" if pos is None else "different"
    meta.update(
        expected_tokens=len(tokens),
        expected_sha256=ids_digest(tokens),
        status=status,
        tokens=len(a) if a else None,
        sha256=ids_digest(a) if a else None,
        first_difference=pos,
    )
    require(
        raw == {k: "" if v is None else str(v) for k, v in meta.items()},
        "CSV differs from the original response",
    )
    return meta


def summary(folder, headers):
    raw = (folder / "oracle.json").read_bytes()
    require(digest(raw) == REFERENCE, "Reference changed")
    cases = json.loads(raw)["cases"]
    sources = json.loads((HERE / "sources.json").read_bytes())
    builds = []
    results = []
    renderers = set()
    for name, template in [("defaults", None), ("override", TEMPLATE)]:
        source = folder / name
        with (source / "prompts.csv").open(newline="") as stream:
            rows = iter(csv.DictReader(stream))
            cursor = 0
            for src in sources:
                for v in src["variants"]:
                    first = v["files"][0]["sha256"]
                    run = json.loads((source / (first + ".json")).read_bytes())
                    program = run["program"]
                    renderers.add(program["renderer"])
                    require(
                        (program["reference"], program["override"], program["first"])
                        == (REFERENCE, template, first),
                        "Wrong checkpoint",
                    )
                    if not template:
                        head = (headers / first).read_bytes()
                        require(
                            head[:4] == b"GGUF"
                            and len(head) < 32 * 2**20
                            and (b"tokenizer.chat_template" in head)
                            == bool(run["template"]),
                            "Unexpected GGUF prefix",
                        )
                        builds.append(
                            {
                                "repo": src["repo"],
                                "revision": src["revision"],
                                "quant": v["quant"],
                                "parts": v["files"],
                                "header_bytes": len(head),
                                "header_sha256": digest(head),
                                "template": run["template"],
                            }
                        )
                    build = builds[cursor]
                    require(
                        build["template"] == run["template"],
                        "Embedded template changed",
                    )
                    cursor += 1
                    scores = [
                        check(next(rows), build, ref, out, template)
                        for ref, out in zip(cases, run["responses"], strict=True)
                    ]
                    build[name] = sum(r["status"] == "match" for r in scores)
                    results.extend(scores)
            require(next(rows, None) is None, "Trailing CSV rows")
    require(
        len(renderers) == 1 and len(builds) == 31 and len(results) == 9920,
        "Incomplete replay",
    )
    require(
        all(
            b["defaults"] == (160 if b["template"] else 0) and b["override"] == 160
            for b in builds
        )
        and sum(b["defaults"] for b in builds) == 3840
        and all(r["first_difference"] == 1 for r in results if r["status"] != "match"),
        "The published findings need revision",
    )
    return {
        "schema": 1,
        "protocol": PROTOCOL,
        "reference": REFERENCE,
        "override": TEMPLATE,
        "requests": len(cases),
        "builds": builds,
    }, results


def write(folder, headers):
    import pyarrow as pa
    import pyarrow.parquet as pq

    index, rows = summary(folder, headers)
    table = pa.Table.from_pylist(rows)
    web = WEB / "checks.json"
    target = DATA / "nemo_prompts.parquet"
    comparison = DATA / "nemo-prompts.csv"
    pq.write_table(table, target, compression="zstd")
    require(table.equals(pq.read_table(target)), "Parquet round trip failed")
    with comparison.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    web.parent.mkdir(exist_ok=True)
    web.write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")) + "\n")
    for f in (web, target, comparison):
        print(f.name, f.stat().st_size, digest(f.read_bytes()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workdir", type=Path, help="Contains nemo/ and headers/")
    args = cli.parse_args()
    write(args.workdir / "nemo", args.workdir / "headers")
