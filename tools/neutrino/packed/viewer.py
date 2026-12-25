"""Rebuild the offline Linux CPU comparison from both sets of measured plans."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import itertools
import json
import re
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = runpy.run_path(str(HERE.parent / "viewer.py"))
ROOT, DOCS, DATA = (SHARED[k] for k in ("ROOT", "DOCS", "DATA"))
one, uri, CREDIT = (SHARED[k] for k in ("one", "uri", "CREDIT"))
WEB = DOCS / "neutrino-cpu"
KV = ("f16", "q8_0", "q4_0")
CONTEXTS = tuple(2048 << n for n in range(7))
EXPECTED = set(itertools.product(CONTEXTS, KV, KV))
MIB = 2**20


def measurements(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def read(folder):
    rows = {}
    for value in measurements(folder / "cpu-fit.csv"):
        plan = {
            k.removesuffix("_MiB"): v if k in {"key", "value"} else int(v)
            for k, v in value.items()
        }
        key = plan["tokens"], plan["key"], plan["value"]
        delta = plan["self"] - sum(plan[k] for k in ("model", "context", "compute"))
        if key in rows or not 0 <= delta <= 2 or plan["compute"] <= 0:
            raise ValueError(f"{key}: duplicate or invalid CLI estimate")
        rows[key] = plan
    if set(rows) != EXPECTED:
        raise ValueError("Check CLI contexts and formats.")
    exact = {}
    for value in measurements(folder / "cpu-one-output.csv"):
        key = int(value["tokens"]), value["K"], value["V"]
        model, context, compute, total = (
            int(value[s + "_bytes"]) for s in ("model", "context", "compute", "total")
        )
        if (
            key in exact
            or min(model, context, compute) <= 0
            or model + context + compute != total
            or rows[key]["model"] != model // MIB
            or rows[key]["context"] != context // MIB
        ):
            raise ValueError(f"{key}: CLI and C API disagree or invalid byte count")
        exact[key] = context
    if set(exact) != EXPECTED:
        raise ValueError("Incomplete C API plans.")
    return list(rows.values()), exact


def samples():
    packed, a = read(DATA / "packed")
    stock, b = read(DATA)
    if a != b:
        raise ValueError("Check the matched context allocations.")
    timing = runpy.run_path(str(HERE / "timing.py"))
    pairs, steps = timing["timing"]()
    if steps != (DATA / "packed/timing/steps.csv").read_bytes():
        raise ValueError("Run timing.py to check the four timed pairs.")
    data = json.dumps(
        {"packed": packed, "stock": stock, "timing": pairs},
        separators=(",", ":"),
        allow_nan=False,
    )
    if "<" in data or ">" in data:
        raise ValueError("Unexpected content in plans")
    return (
        f"/* From data/neutrino-2 and data/neutrino-2/packed. {CREDIT}. */\n"
        f"const CpuRows = {data};\n"
        'if (typeof module !== "undefined") module.exports = CpuRows;\n'
    ).encode()


def offline():
    page = (WEB / "index.html").read_text(encoding="utf-8")
    page = one(
        page, 'href="../index.html"', 'href="https://paul-cch.github.io/which-gguf/"'
    )
    logo = uri(DOCS / "icon.svg", "image/svg+xml")
    for attr in ("href", "src"):
        page = one(page, f'{attr}="../icon.svg"', f'{attr}="{logo}"')
    page = re.sub('  <meta (?:property="og:|name="twitter:).*?\n', "", page)
    page = re.sub(
        r'<a id="offline"[^>]+>.*?</a>', '<span class="mono">Offline copy</span>', page
    )
    for name in ("../style.css", "cpu.css"):
        style = (WEB / name).read_text(encoding="utf-8")
        for font in ("inter", "plex"):
            rel = "fonts/" + font + ".woff2"
            style = style.replace(rel, uri(DOCS / rel, "font/woff2"))
        page = one(
            page,
            f'<link rel="stylesheet" href="{name}">',
            "<style>" + style + "</style>",
        )
    code = []
    for name in ("rows.js", "cpu.js"):
        page = one(page, f'<script defer src="{name}"></script>', "")
        code.append((WEB / name).read_text(encoding="utf-8"))
    script = "\n;\n".join(code)
    if "</script" in script.lower() or re.search(r'(?:src|href)="(?:\.\./|\./)', page):
        raise ValueError("Check offline content.")
    licenses = [
        ROOT / "LICENSE",
        DOCS / "fonts/INTER-LICENSE.txt",
        DOCS / "fonts/PLEX-LICENSE.txt",
        HERE.parent / "LICENSE",
        DATA / "CHANGES.txt",
        DATA / "packed/CHANGES.txt",
        DATA / "NOTICE",
        DATA / "LICENSE.md",
        DATA / "LICENSE-APACHE-2.0.txt",
    ]
    notices = "\n\n".join(x.read_text(encoding="utf-8") for x in licenses)
    page = one(
        page,
        "</main>",
        "<details><summary>Licenses and attribution</summary>"
        '<pre style="white-space:pre-wrap;overflow-wrap:anywhere">'
        + html.escape(notices)
        + "</pre></details>\n</main>",
    )
    page = one(page, "</body>", "<script>" + script + "</script>\n</body>")
    return page.encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", type=Path, help="New single HTML file")
    parser.add_argument("--write", action="store_true", help="Regenerate rows.js")
    args = parser.parse_args()
    file = WEB / "rows.js"
    generated = samples()
    if args.write:
        file.write_bytes(generated)
    if file.read_bytes() != generated:
        parser.error("rows.js differs. Check the original tables.")
    print(CREDIT)
    print("Both sets of 63 CPU plans match the byte counts for weights and context.")
    if args.offline:
        payload = offline()
        with args.offline.open("xb") as f:
            f.write(payload)
        print(hashlib.sha256(payload).hexdigest(), args.offline.name, len(payload))
