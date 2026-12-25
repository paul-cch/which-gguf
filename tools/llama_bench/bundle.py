"""Rebuild the public sample script and the single-file llama-bench reader."""

import argparse
import base64
import hashlib
import html
import json
import re
from pathlib import Path
from urllib.parse import urljoin

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
PAGE = DOCS / "llama-bench"
SITE = "https://paul-cch.github.io/which-gguf/llama-bench/"
PAPA = "d2009fd09efaec312e3174c4b6c91ea9b6bf7896cab171de79794d535cb1910a"
LICENSE = "99aa68e4b42758b09828a46515f70369e5463458ab7a990189f641af2b8d9b4e"


def encode(raw):
    return base64.b64encode(raw).decode("ascii")


def uri(mime, path):
    return "data:" + mime + ";base64," + encode(path.read_bytes())


def pin(text):
    return "'sha256-" + encode(hashlib.sha256(text.encode()).digest()) + "'"


def script():
    plans = json.loads((DOCS / "coding-models/plans.json").read_bytes())
    keys = sorted(
        src["repo"] + ":" + build["quant"]
        for src in plans["sources"]
        for build in src["variants"]
    )
    if len(set(keys)) != 70 or len(keys) != 70:
        raise ValueError("Check coding model coverage")
    sample = json.loads((PAGE / "example.json").read_bytes())
    payload = json.dumps({"sample": sample, "keys": keys}, separators=(",", ":"))
    if "<" in payload or ">" in payload or len(sample) != 6:
        raise ValueError("Unexpected sample data")
    return (
        "/* Public benchmark sample and local model keys. Rebuild with tools/llama_bench/bundle.py */\n"
        "const SpeedData = " + payload + ";\n"
    )


def bundle():
    for name, check in [
        ("papaparse.min.js", PAPA),
        ("PAPAPARSE-LICENSE.txt", LICENSE),
    ]:
        if hashlib.sha256((PAGE / name).read_bytes()).hexdigest() != check:
            raise ValueError("Check Papa Parse 5.7.2")
    if (PAGE / "example.js").read_text(encoding="utf-8") != script():
        raise ValueError("Run --refresh to update example.js")
    page = (PAGE / "index.html").read_text(encoding="utf-8")
    page = re.sub(r'\s*<a class="outline" id="offline"[^>]+>Save offline</a>', "", page)
    page = page.replace("../icon.svg", uri("image/svg+xml", DOCS / "icon.svg"))
    page = page.replace(
        'href="example.json" download',
        'href="'
        + uri("application/json", PAGE / "example.json")
        + '" download="example.json"',
    )
    page = re.sub(
        r'href="(\.\./[^"]+)"',
        lambda m: f'href="{urljoin(SITE, m[1])}"',
        page,
    )
    scripts = re.findall(r'<script defer src="([^"]+)"></script>', page)
    if scripts != [
        "papaparse.min.js",
        "../engine.js",
        "../coding-models/ranking.js",
        "example.js",
        "bench.js",
        "tasks.js",
        "app.js",
    ]:
        raise ValueError("Check the list of scripts")
    js = "\n;\n".join((PAGE / f).read_text(encoding="utf-8") for f in scripts)
    css = (PAGE / "bench.css").read_text(encoding="utf-8")
    licenses = [
        (ROOT / "LICENSE").read_text(),
        (PAGE / "PAPAPARSE-LICENSE.txt").read_text(),
    ]
    for font in ["inter", "plex"]:
        name = f"fonts/{font}.woff2"
        css = css.replace("../" + name, uri("font/woff2", DOCS / name))
        licenses.append((DOCS / f"fonts/{font.upper()}-LICENSE.txt").read_text())
    if "</script" in js.lower() or "</style" in css.lower() or "../fonts/" in css:
        raise ValueError("Check embedded assets")
    policy = (
        f"default-src 'none'; script-src {pin(js)}; style-src {pin(css)}; "
        "connect-src https://huggingface.co; font-src data:; img-src data:; "
        "base-uri 'none'; form-action 'none'"
    )
    page = re.sub(
        r'<meta http-equiv="Content-Security-Policy" content="[^"]+">',
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">',
        page,
    )
    page = re.sub(r'\s*<script defer src="[^"]+"></script>', "", page)
    page = page.replace(
        '<link rel="stylesheet" href="bench.css">', "<style>" + css + "</style>"
    )
    terms = html.escape("\n\n".join(licenses))
    page = page.replace(
        "</body>",
        '<details class="instructions"><summary>Software and font licenses</summary>'
        f"<pre>{terms}</pre></details>\n<script>{js}</script>\n</body>",
    )
    if (
        policy not in page
        or re.search(r'(?:href|src)="\.\.', page)
        or "script defer" in page
    ):
        raise ValueError("Unexpected references in offline build")
    return page.encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--refresh", action="store_true", help="Update the sample and GGUF list"
    )
    args = cli.parse_args()
    if args.refresh:
        (PAGE / "example.js").write_text(script(), encoding="utf-8")
    result = bundle()
    with args.output.open("xb") as file:
        file.write(result)
    print(hashlib.sha256(result).hexdigest(), args.output.name)
