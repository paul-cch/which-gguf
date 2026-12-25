"""Pack the verified snapshot into an offline HTML reader and a Parquet ZIP."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOCS = ROOT / "docs"
WEB = DOCS / "data"


def b64(data):
    return base64.b64encode(data).decode("ascii")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def csp(text):
    return "'sha256-" + b64(hashlib.sha256(text.encode()).digest()) + "'"


def swap(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old[:80]!r}")
    return text.replace(old, new)


def source(name):
    return (WEB / name).read_text(encoding="utf-8")


def notices():
    paths = [ROOT / "LICENSE", ROOT / "data/LICENSE.md", WEB / "notices.txt"]
    paths.extend(sorted((DOCS / "fonts").glob("*-LICENSE.txt")))
    return "\n\n".join(f.read_text(encoding="utf-8") for f in paths).encode()


def tables():
    prefix = "globalThis.GGUF_DATA = "
    text = source("catalog.js").strip()
    if not text.startswith(prefix) or not text.endswith(";"):
        raise ValueError("Check catalog.js")
    meta = json.loads(text[len(prefix) : -1])
    raw = {}
    for entry in meta["tables"]:
        key, name = entry["id"], entry["path"]
        if not re.fullmatch(r"\w+", key) or not re.fullmatch(
            r"data/[\w-]+\.parquet", name
        ):
            raise ValueError("Unexpected table name")
        file = ROOT / name
        if file.is_symlink() or file.resolve() != file or name in raw:
            raise ValueError(name)
        data = file.read_bytes()
        if len(data) != entry["size"] or digest(data) != entry["sha256"]:
            raise ValueError(f"Rebuild from the snapshot matching {name}")
        raw[name] = data
    return meta, raw


def offline(meta, raw):
    page = source("index.html")
    style = source("style.css")
    names = ("catalog", "filters", "app")
    js = "\n".join(source(name + ".js") for name in names)
    if "</script" in js.lower() or "</style" in style.lower():
        raise ValueError("Unexpected closing tag")
    for item in names:
        page = swap(page, f'  <script defer src="{item}.js"></script>\n', "")
    for name in ("inter", "plex"):
        path = "fonts/" + name + ".woff2"
        style = swap(
            style,
            "../" + path,
            "data:font/woff2;base64," + b64((DOCS / path).read_bytes()),
        )
    page = swap(
        page, '<link rel="stylesheet" href="style.css">', f"<style>{style}</style>"
    )
    page = swap(page, "script-src 'self'", "script-src " + csp(js))
    page = swap(page, "style-src 'self'", "style-src " + csp(style))
    page = swap(page, "worker-src 'self'", "worker-src blob:")
    page = swap(page, "font-src 'self'", "font-src data:")
    page = swap(page, "img-src 'self' data:", "img-src data:")
    page = swap(
        page,
        "connect-src https://raw.githubusercontent.com/paul-cch/which-gguf/",
        "connect-src 'none'",
    )
    page = page.replace(
        "../icon.svg",
        "data:image/svg+xml;base64," + b64((DOCS / "icon.svg").read_bytes()),
    )
    page = swap(
        page, 'href="../index.html"', 'href="https://paul-cch.github.io/which-gguf/"'
    )
    page = swap(page, 'href="notices.txt"', 'href="#licenses"')
    page = swap(page, "<title>GGUF", "<title>Offline GGUF")
    contents = {"packed": (WEB / "reader.js").read_bytes(), "credits": notices()}
    for item in meta["tables"]:
        contents["file-" + item["id"]] = raw[item["path"]]
    blocks = [
        f'<script type="application/octet-stream" id="{key}">{b64(value)}</script>'
        for key, value in contents.items()
    ]
    return swap(
        page, "</body>", "\n".join([*blocks, "<script>" + js + "</script>", "</body>"])
    ).encode()


def examples():
    # Build exactly the same six queries that the copy button presents.
    return subprocess.check_output(
        [
            "node",
            "-e",
            """
require('./catalog.js');
require('./filters.js');
for (const sample of TableQuery.presets) {
  console.log('-- '+sample.label+'\\n-- '+sample.note+'\\n'+TableQuery.sql(sample,true)+'\\n');
}
""",
        ],
        cwd=WEB,
    )


def checks(files):
    return "".join(
        f"{digest(content)}  {name}\n" for name, content in sorted(files.items())
    ).encode()


def summary(meta):
    buffer = io.StringIO(newline="")
    cols = ["id", "group", "title", "rows", "size", "split", "path", "sha256", "detail"]
    output = csv.DictWriter(
        buffer, fieldnames=cols, lineterminator="\n", extrasaction="ignore"
    )
    output.writeheader()
    output.writerows(meta["tables"])
    return buffer.getvalue().encode()


def archive(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, value in sorted(files.items()):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, value, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    return buf.getvalue()


def bundle(dest):
    meta, raw = tables()
    views = "".join(
        f'CREATE OR REPLACE TEMP VIEW "{item["id"]}" AS SELECT * FROM '
        f"read_parquet('{item['path']}');\n"
        for item in meta["tables"]
    ).encode()
    common = {
        "manifest.json": (
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
        ).encode(),
        "tables.csv": summary(meta),
        "queries.sql": examples(),
        "views.sql": views,
        "README.md": (HERE / "README.md").read_bytes(),
        "LICENSE.txt": (ROOT / "LICENSE").read_bytes(),
        "data/LICENSE.md": (ROOT / "data/LICENSE.md").read_bytes(),
    }
    inside = {**raw, **common}
    inside["SHA256SUMS"] = checks(inside)
    release = {k: v for k, v in common.items() if "/" not in k}
    release.update(
        {
            "which-gguf-data.zip": archive(inside),
            "gguf-data.html": offline(meta, raw),
            "notices.txt": notices(),
        }
    )
    release["SHA256SUMS"] = checks(release)
    dest.mkdir(parents=True, exist_ok=False)
    for name, content in release.items():
        with (dest / name).open("xb") as file:
            file.write(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="New directory for the downloadable files"
    )
    bundle(parser.parse_args().output)
