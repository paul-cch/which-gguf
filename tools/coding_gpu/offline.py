"""Bundle the discrete-GPU comparison, without model weights or benchmark scores."""

import argparse
import base64
import gzip
import hashlib
import html
import json
import re
from pathlib import Path
from urllib.parse import urljoin

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
PAGE = DOCS / "coding-models/split"
URL = "https://paul-cch.github.io/which-gguf/coding-models/split/"


def data_uri(file, mime):
    return f"data:{mime};base64," + base64.b64encode(file.read_bytes()).decode()


def csp_hash(text):
    digest = hashlib.sha256(text.encode()).digest()
    return "'sha256-" + base64.b64encode(digest).decode() + "'"


def bundle(cache=False):
    folder = DOCS / "coding-models/cache" if cache else PAGE
    link = URL.replace("/split/", "/cache/") if cache else URL
    page = (folder / "index.html").read_text(encoding="utf-8")
    if cache:
        page = re.sub(r'\s*<a id="offline"[^>]+>Save offline</a>', "", page)
    page = page.replace("../../icon.svg", data_uri(DOCS / "icon.svg", "image/svg+xml"))
    css_files = re.findall(r'<link rel="stylesheet" href="([^"]+)">', page)
    js_files = re.findall(r'<script defer src="([^"]+)"></script>', page)
    if cache:
        if css_files != ["../../style.css", "cache.css"] or js_files != [
            "logs.js",
            "cache.js",
        ]:
            raise ValueError("Check cache page resources")
    elif css_files != ["../../style.css", "split.css"] or js_files != [
        "../../engine.js",
        "../ranking.js",
        "split.js",
        "app.js",
    ]:
        raise ValueError("Check resource order and paths")
    css = "\n".join((folder / f).read_text(encoding="utf-8") for f in css_files)
    js = "\n".join((folder / f).read_text(encoding="utf-8") for f in js_files)
    licenses = [(ROOT / "LICENSE").read_text(encoding="utf-8")]
    for font in ["inter", "plex"]:
        path = f"fonts/{font}.woff2"
        css = css.replace(path, data_uri(DOCS / path, "font/woff2"))
        licenses.append(
            (DOCS / f"fonts/{font.upper()}-LICENSE.txt").read_text(encoding="utf-8")
        )
    if "</script" in js.lower() or "</style" in css.lower():
        raise ValueError("Unexpected terminator")
    page = re.sub(r'\s*<link rel="stylesheet" href="[^"]+">', "", page)
    page = re.sub(r'\s*<script defer src="[^"]+"></script>', "", page)
    page = re.sub(
        r'href="(\.\./[^"]*)"',
        lambda m: f'href="{urljoin(link, m[1])}"',
        page,
    )
    connect = "'none'" if cache else "https://huggingface.co"
    policy = (
        f"default-src 'none'; script-src {csp_hash(js)}; style-src {csp_hash(css)}; "
        f"img-src data:; font-src data:; connect-src {connect}; "
        "base-uri 'none'; form-action 'none'"
    )
    page = re.sub(
        '(?<=http-equiv="Content-Security-Policy" content=")[^"]+', policy, page
    )
    page = page.replace("</head>", f"<style>{css}</style>\n</head>")
    data = []
    tables = (
        []
        if cache
        else [("plans", "../plans.json"), ("placements", "placements.json.gz")]
    )
    for name, path in tables:
        raw = (PAGE / path).read_bytes()
        if path.endswith(".gz"):
            raw = gzip.decompress(raw)
        if hashlib.sha256(raw).hexdigest() not in js or b"<" in raw or b"\r" in raw:
            raise ValueError("Stale or unsafe memory index")
        json.loads(raw)
        data.append(
            f'<script type="application/json" id="embedded-{name}">{raw.decode()}</script>'
        )
    terms = html.escape("\n\n".join(licenses))
    page = page.replace(
        "</body>",
        '<details class="wrap"><summary>Software and font licenses</summary>'
        f"<pre>{terms}</pre></details>\n"
        + "\n".join(data)
        + f"\n<script>{js}</script>\n</body>",
    )
    if (
        policy not in page
        or (not cache and "embedded-placements" not in page)
        or re.search(r'(?:href|src)="\.\.', page)
        or re.search(r'url\([\'"]?(?!data:)[a-zA-Z/]', css)
    ):
        raise ValueError("Check offline content")
    return page.encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cache", action="store_true", help="Bundle the KV log inspector")
    args = cli.parse_args()
    target = args.output
    data = bundle(args.cache)
    with target.open("xb") as f:
        f.write(data)
    print(hashlib.sha256(data).hexdigest(), target.name)
