"""Verify the paired Qwen4 PLE and KV results. Build public tables and an offline page."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import itertools
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOCS = ROOT / "docs"
WEB = DOCS / "qwen4-ple/answers"
DATA = ROOT / "data/qwen4-ple"
TABLES = ("IQ4_NL", "Q2_0-opt", "PTQ1_0", "Q1_0")
EXTRA = ("PTQ1_0-Q8", "PTQ1_0-Q4")
LABELS = (*TABLES, *EXTRA)
SLUGS = ("iq4", "q2", "ptq", "q1", "ptq-q8", "ptq-q4")
CHECKS = {
    "lazy.json": "7c48a41f6ec1065bfaccdfaba9295f341b059ce6e7033cf25e4fb48f4f0cdac8",
    "comparisons.json": "6ec9355c4510fb768c0a075336947c47449aa7fdaf46ca6a896bc5e65657b725",
    "verdicts.json": "c51b64136a89151376d8c2a0d7180e22dc57329f3f15e5247c7b6a16d3001814",
    "winogrande-cache.json": "0fc5a157c4983865f92c119c5f13ada35e3f55659c461d2e1714232a5419b79a",
}
ITEMS = 1267
CSV_SHA = "6726173ef65ffdc4abb0d28b755375d288ffb3eb41633bd833288c411c8ebf7c"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def pinned(path):
    b = path.read_bytes()
    require(
        digest(b) == CHECKS[path.name], "Different report. Check the original files."
    )
    return json.loads(b)


def pair(a, b):
    """Report the change from a to b. Both strings encode correctness by original row ID."""
    require(
        isinstance(a, str)
        and isinstance(b, str)
        and all(len(t) == ITEMS and set(t) <= set("01") for t in (a, b)),
        "Expected two full correctness vectors",
    )
    gained = [
        i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x == "0" and y == "1"
    ]
    lost = [
        i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x == "1" and y == "0"
    ]
    return {
        "correct": b.count("1"),
        "changed": len(gained) + len(lost),
        "gained": gained,
        "lost": lost,
        "items": ITEMS,
    }


def confirm(a, b, ref):
    require(
        all(ref[k] == v for k, v in pair(a, b).items()),
        "Changed result or example order",
    )


def apply(line, ref):
    result = list(line)
    for field, v in [("gained", "1"), ("lost", "0")]:
        for i in ref[field]:
            require(
                type(i) is int and 0 <= i < ITEMS and result[i] != v, "Invalid change"
            )
            result[i] = v
    b = "".join(result)
    confirm(line, b, ref)
    return b


def derive(report, results, prior):
    require(results["report_sha256"] == CHECKS["comparisons.json"], "Different source")
    rows = results["rows"].copy()
    require(set(rows) == set(report["reports"]) == set(TABLES), "Missing PLE table")
    for key in TABLES:
        case = report["reports"][key]
        confirm(rows[key], rows[key], case["overall"])
    require(
        len(report["comparisons"]) == 6
        and {frozenset((r["table"], r["reference"])) for r in report["comparisons"]}
        == {frozenset(p) for p in itertools.combinations(TABLES, 2)},
        "Expected the six distinct table pairs",
    )
    for row in report["comparisons"]:
        confirm(rows[row["reference"]], rows[row["table"]], row)
    anchor = report["reports"]["PTQ1_0"]

    def hashes(items):
        return {(r["block"], r["sequences"]): r["scores_sha256"] for r in items}

    first = hashes(anchor["results"])
    require(
        len(first) == 7
        and first == hashes([r for r in prior["results"] if r["cache"] == "f16"]),
        "F16 control differs. Do not combine experiments.",
    )
    require(
        prior["threads"] == 4 and prior["input_sha256"] == CSV_SHA,
        "Different KV experiment",
    )
    base = rows["PTQ1_0"]
    refs = prior["overall"]
    require(
        [(r["reference"], r["cache"]) for r in refs]
        == [("f16", "f16"), ("f16", "q8_0"), ("f16", "q4_0"), ("q8_0", "q4_0")],
        "Unexpected KV report",
    )
    confirm(base, base, refs[0])
    rows[EXTRA[0]] = apply(base, refs[1])
    rows[EXTRA[1]] = apply(base, refs[2])
    confirm(rows[EXTRA[0]], rows[EXTRA[1]], refs[3])
    return rows


def metrics(report, prior, files):
    inputs = report["reports"]
    checked = inputs["IQ4_NL"]
    for name, pin in checked["bundle_sha256"].items():
        src = (
            HERE / name
            if name.startswith("ple")
            else HERE.parent / "cache_study" / name
        )
        require(digest(src.read_bytes()) == pin, "Different scorer or inputs")
    meta = []
    for name, slug in zip(LABELS, SLUGS, strict=True):
        table = name if name in TABLES else "PTQ1_0"
        cfg = inputs[table]
        ref = files["tables"][table]
        cache = "f16" if name in TABLES else ("q8_0" if name == EXTRA[0] else "q4_0")
        require(
            cfg["threads"] == 4
            and cfg["cache"] == "f16"
            and cfg["csv_sha256"] == CSV_SHA
            and not cfg["overall"]["ties"]
            and cfg["binary_sha256"] == checked["binary_sha256"]
            and cfg["bundle_sha256"] == checked["bundle_sha256"]
            and cfg["first_sha256"] == files["first"]["sha256"]
            and cfg["table_sha256"] == ref["sha256"],
            "Changed input or ties",
        )
        part = (
            [x for x in cfg["results"] if x["mode"] == "auto" and x["sequences"] == 8]
            if name in TABLES
            else [
                x
                for x in prior["results"]
                if x["cache"] == cache and x["sequences"] == 8
            ]
        )
        require(
            len(part) == 6
            and {x["block"] for x in part} == set(range(6))
            and [sum(x[k] for x in part) for k in ("items", "decoded", "scored")]
            == [1267, 53111, 14200]
            and all(x["exit"] == 0 and x["stop"] is None for x in part),
            "Incomplete scoring",
        )
        part.sort(key=lambda x: x["block"])
        entry = {
            "id": slug,
            "mode": "auto",
            "table": table,
            "cache": cache,
            "pair_bytes": files["first"]["bytes"] + ref["bytes"],
            "publisher": ref["repo"].split("/")[0],
            "url": "https://huggingface.co/"
            + ref["repo"]
            + "/blob/"
            + ref["revision"]
            + "/"
            + ref["path"],
            "peak_kib": [x["peak_kib"] for x in part],
        }
        if name in TABLES:
            expected = (ref["bytes"] - ref["header_bytes"]) if table != "Q1_0" else 0
            require(
                all(row["lazy_bytes"] == expected for row in part),
                "Different lazy loading decision",
            )
            entry["serial_changed"] = cfg["serial"]["changed"]
            entry["loaded_kib"] = [x["table_rss_kib"]["loaded"] for x in part]
            entry["scored_kib"] = [x["table_rss_kib"]["scored"] for x in part]
        meta.append(entry)
    return meta


def loading(q, report, payload):
    """Match all six full partitions and the separate serial control."""
    require(
        report["original_sha256"] == CHECKS["comparisons.json"]
        and report["binary_sha256"] == q["binary_sha256"]
        and report["same_scores"] == [True] * 6
        and [r["block"] for r in report["extra"]] == [1, 2, 3, 4, 5],
        "Different follow-up or scorer",
    )
    cases = q["results"] + report["extra"]
    require(
        len(cases) == 14 and all(row.get("mode") in ("auto", "on") for row in cases),
        "Missing or invalid Q1_0 control",
    )
    forced = []
    for block in range(7):
        pair = sorted(
            (r for r in cases if r["block"] == block), key=lambda r: r["mode"]
        )
        require(len(pair) == 2, "Expected two loading modes")
        auto, on = pair
        require(
            auto["mode"] == "auto"
            and on["mode"] == "on"
            and auto["lazy_bytes"] == 0
            and on["lazy_bytes"] == payload
            and auto["exit"] == on["exit"] == 0
            and auto["stop"] is on["stop"] is None
            and all(
                auto[k] == on[k]
                for k in (
                    "scores_sha256",
                    "sequences",
                    "items",
                    "batches",
                    "decoded",
                    "scored",
                    "longest",
                )
            )
            and auto["sequences"] == (1 if block == 6 else 8)
            and auto["items"] == (24 if block == 6 else 212 if block == 0 else 211)
            and (
                block not in (0, 6)
                or q[f"force_on_{block}"]["max_abs_margin_change"] == 0
            ),
            "Different forced load result",
        )
        forced.append(
            {
                "group_id": block,
                "items": auto["items"],
                "sequences": auto["sequences"],
                "auto": auto["peak_kib"],
                "on": on["peak_kib"],
                "auto_loaded": auto["table_rss_kib"]["loaded"],
                "on_loaded": on["table_rss_kib"]["loaded"],
                "auto_table": auto["table_rss_kib"]["scored"],
                "on_table": on["table_rss_kib"]["scored"],
            }
        )
    return forced


def build():
    report = pinned(DATA / "comparisons.json")
    prior = pinned(DATA.parent / "winogrande-cache.json")
    verdicts = pinned(DATA / "verdicts.json")
    files = json.loads((HERE / "ple-files.json").read_bytes())
    rows = derive(report, verdicts, prior)
    meta = metrics(report, prior, files)
    for name, entry in zip(LABELS, meta, strict=True):
        entry["bits"] = rows[name]
        entry["correct"] = rows[name].count("1")
    q = report["reports"]["Q1_0"]
    table = files["tables"]["Q1_0"]
    forced = loading(
        q, pinned(DATA / "lazy.json"), table["bytes"] - table["header_bytes"]
    )
    require(
        [r["auto"] for r in forced[:6]] == meta[3]["peak_kib"], "Check the paired runs"
    )
    meta.append(
        {
            **meta[3],
            "id": "q1-on",
            "mode": "on",
            "peak_kib": [v["on"] for v in forced[:6]],
            "loaded_kib": [v["on_loaded"] for v in forced[:6]],
            "scored_kib": [v["on_table"] for v in forced[:6]],
        }
    )
    return {"sha": CSV_SHA, "items": ITEMS, "models": meta, "forced": forced}


def questions(doc):
    for i in range(ITEMS):
        row = {"row_id": i, "group_id": i % 6}
        for entry in doc["models"][:6]:
            row[entry["id"].replace("-", "_") + "_correct"] = entry["bits"][i] == "1"
        row["table_disagreement"] = len({e["bits"][i] for e in doc["models"][:4]}) == 2
        yield row


def summaries(doc):
    for a, b in itertools.combinations(doc["models"], 2):
        result = pair(a["bits"], b["bits"])
        yield {
            "from": a["id"],
            "to": b["id"],
            "items": ITEMS,
            "same_table": a["table"] == b["table"],
            "same_cache": a["cache"] == b["cache"],
            "from_correct": a["correct"],
            "to_correct": b["correct"],
            "changed": result["changed"],
            "gained": len(result["gained"]),
            "lost": len(result["lost"]),
            "disk_delta_bytes": b["pair_bytes"] - a["pair_bytes"],
            "peak_rss_delta_kib": max(b["peak_kib"]) - max(a["peak_kib"]),
        }


def memory(doc):
    for model in doc["models"]:
        for i, kib in enumerate(model["peak_kib"]):
            yield {
                "id": model["id"],
                "table": model["table"],
                "kv": model["cache"],
                "lazy_mode": model["mode"],
                "group_id": i,
                "items": 212 if i == 0 else 211,
                "pair_bytes": model["pair_bytes"],
                "peak_rss_kib": kib,
                "table_loaded_kib": model.get("loaded_kib", [None] * 6)[i],
                "table_scored_kib": model.get("scored_kib", [None] * 6)[i],
            }


def encode(rows):
    buf = io.StringIO()
    data = list(rows)
    writer = csv.DictWriter(buf, list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return buf.getvalue().encode()


def save(write, parquet=False):
    doc = build()
    data = (
        "const PleAnswers="
        + json.dumps(doc, separators=(",", ":"), sort_keys=True, allow_nan=False)
        + ";\n"
    )
    data += "if(typeof module!=='undefined') module.exports=PleAnswers;\n"
    outputs = {
        WEB / "answers.js": data.encode(),
        WEB / "pairs.csv": encode(summaries(doc)),
        WEB / "rows.csv": encode(questions(doc)),
        WEB / "memory.csv": encode(memory(doc)),
    }
    for path, b in outputs.items():
        if write:
            path.write_bytes(b)
        require(b == path.read_bytes(), "Rebuild " + path.name)
    if parquet:
        import pyarrow as pa
        import pyarrow.parquet as pq

        dest = DATA.parent / "qwen4_ple_answers.parquet"
        rows = list(questions(doc))
        if write:
            pq.write_table(pa.Table.from_pylist(rows), dest, compression="zstd")
        require(pq.read_table(dest).to_pylist() == rows, "Different Parquet data")
    return doc


def b64(b):
    return base64.b64encode(b).decode("ascii")


def uri(path, mime):
    return "data:" + mime + ";base64," + b64(path.read_bytes())


def pin(body):
    return "'sha256-" + b64(hashlib.sha256(body.encode()).digest()) + "'"


def offline():
    template = (WEB / "index.html").read_text(encoding="utf-8")
    page = template.replace('<html lang="en">', '<html lang="en" data-offline>')
    page = page.replace("../../icon.svg", uri(DOCS / "icon.svg", "image/svg+xml"))
    page = page.replace(
        'href="../../index.html"', 'href="https://paul-cch.github.io/which-gguf/"'
    ).replace(
        'href="../index.html"',
        'href="https://paul-cch.github.io/which-gguf/qwen4-ple/"',
    )
    css = (WEB / "style.css").read_text(encoding="utf-8")
    licenses = [(ROOT / "LICENSE").read_text(encoding="utf-8")]
    for font in ["inter", "plex"]:
        css = css.replace(
            f"../../fonts/{font}.woff2",
            uri(DOCS / "fonts" / (font + ".woff2"), "font/woff2"),
        )
        licenses.append(
            (DOCS / "fonts" / (font.upper() + "-LICENSE.txt")).read_text(
                encoding="utf-8"
            )
        )
    page = page.replace(
        "</footer>",
        '</footer><details class="wrap"><summary>Source and font licenses</summary><pre tabindex="0">'
        + html.escape("\n\n".join(licenses))
        + "</pre></details>",
    )
    page = page.replace(
        '<link rel="stylesheet" href="style.css">', f"<style>{css}</style>"
    )
    scripts = re.findall(r'<script defer src="([\w./-]+\.js)"></script>', page)
    require(
        scripts
        == ["../../kv-choices/questions.js", "answers.js", "compare.js", "app.js"],
        "Check scripts",
    )
    js = "\n".join((WEB / name).read_text(encoding="utf-8") for name in scripts)
    require("</script" not in js.lower(), "Unexpected terminator")
    page = re.sub(r'\s*<script defer src="[\w./-]+\.js"></script>', "", page)
    page = page.replace("</body>", f"<script>{js}</script>\n</body>")
    policy = (
        f"default-src 'none'; script-src {pin(js)}; style-src {pin(css)}; img-src data:; font-src data:; "
        "connect-src 'none'; base-uri 'none'; form-action 'none'"
    )
    page = re.sub(
        '(?<=http-equiv="Content-Security-Policy" content=")[^"]+', policy, page
    )
    for name in ["rows.csv", "pairs.csv", "memory.csv"]:
        page = page.replace(
            'href="' + name + '"', 'href="' + uri(WEB / name, "text/csv") + '"'
        )
    require(
        policy in page and 'src="../' not in page and 'href="../' not in page,
        "External resource",
    )
    return page.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Regenerate answers.js and three CSV files"
    )
    parser.add_argument(
        "--parquet",
        action="store_true",
        help="Also check or rebuild the Parquet table using PyArrow",
    )
    parser.add_argument("--offline", type=Path)
    args = parser.parse_args()
    doc = save(args.write, args.parquet)
    if args.offline:
        with args.offline.open("xb") as f:
            f.write(offline())
    print(
        "Checks passed for 35 PLE runs, 7 matched loading controls, 7 matched F16 scores, 1,267 rows and 21 pairs."
    )
    for entry in doc["models"]:
        print(
            entry["id"],
            entry["correct"],
            round(max(entry["peak_kib"]) / 2**20, 3),
            "GiB",
        )


if __name__ == "__main__":
    main()
