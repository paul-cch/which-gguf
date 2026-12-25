"""Rebuild the Neutrino-2 memory viewer from the checked-in CLI output."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/neutrino-2"
DOCS = ROOT / "docs"
WEB = DOCS / "neutrino-2"
EXAMPLES = ("mac", "macExperts", "macLong", "vk", "vkExperts", "vkCache")
CREDIT = "Powered by Neutrino, Fermion Research"


def samples():
    paths = {k: json.loads((DATA / (k + ".json")).read_bytes()) for k in EXAMPLES}
    rows = []
    with (DATA / "cpu-fit.csv").open(newline="", encoding="utf-8") as f:
        for record in csv.DictReader(f):
            rows.append(
                {
                    k.removesuffix("_MiB"): v if k in ("key", "value") else int(v)
                    for k, v in record.items()
                }
            )
    if (
        len(rows) != 63
        or len({(i["key"], i["value"], i["tokens"]) for i in rows}) != 63
    ):
        raise ValueError("Check the CPU plans.")
    raw = json.dumps(
        {"plans": paths, "cpu": rows},
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    if "<" in raw or ">" in raw:
        raise ValueError("Unexpected content in samples.")
    return (
        f"/* Generated from data/neutrino-2. {CREDIT}. */\n"
        f"const FitExamples = {raw};\n"
        'if (typeof module !== "undefined") module.exports = FitExamples;\n'
    )


def one(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Check markup around {old!r}.")
    return text.replace(old, new)


def uri(file, mime):
    return (
        "data:"
        + mime
        + ";base64,"
        + base64.b64encode(file.read_bytes()).decode("ascii")
    )


def offline():
    page = (WEB / "index.html").read_text(encoding="utf-8")
    page = one(
        page, 'href="../index.html"', 'href="https://paul-cch.github.io/which-gguf/"'
    )
    page = one(
        page, 'href="../icon.svg"', f'href="{uri(DOCS / "icon.svg", "image/svg+xml")}"'
    )
    page = one(
        page, 'src="../icon.svg"', f'src="{uri(DOCS / "icon.svg", "image/svg+xml")}"'
    )
    page = re.sub('  <meta (?:property="og:|name="twitter:).*?\n', "", page)
    page = re.sub(r'<a id="offline-link"[^>]+>[^<]+</a>', "Offline copy", page)
    for name in ("../style.css", "fit.css"):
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
    for name in ("../device/report.js", "samples.js", "plan.js", "fit.js"):
        page = one(page, f'<script defer src="{name}"></script>', "")
        code.append((WEB / name).read_text(encoding="utf-8"))
    script = "\n;\n".join(code)
    if "</script" in script.lower() or re.search(r'(?:src|href)="(?:\.\./|\./)', page):
        raise ValueError("Check offline content.")
    licenses = [
        ROOT / "LICENSE",
        DOCS / "fonts/INTER-LICENSE.txt",
        DOCS / "fonts/PLEX-LICENSE.txt",
        DATA / "CHANGES.txt",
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", type=Path, help="New single HTML file")
    parser.add_argument("--write", action="store_true", help="Regenerate samples.js")
    a = parser.parse_args()
    file = WEB / "samples.js"
    generated = samples().encode("utf-8")
    if a.write:
        file.write_bytes(generated)
    if file.read_bytes() != generated:
        parser.error("samples.js differs. Check the source tables.")
    print(CREDIT)
    print("Six offload reports and 63 CPU plans match.")
    if a.offline:
        payload = offline()
        with a.offline.open("xb") as f:
            f.write(payload)
        print(
            hashlib.sha256(payload).hexdigest(), a.offline.name, len(payload), "bytes"
        )


if __name__ == "__main__":
    main()
