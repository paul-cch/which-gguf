"""Generate one offline HTML file from the tested Nano checker assets."""

from __future__ import annotations

import argparse
import base64
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs"
WEB = DOC / "mistral-5-nano"


def b64(data):
    return base64.b64encode(data).decode("ascii")


def embed(path, mime):
    return "data:" + mime + ";base64," + b64(path.read_bytes())


def csp(value):
    return "'sha256-" + b64(hashlib.sha256(value.encode()).digest()) + "'"


def build():
    raw = (WEB / "index.html").read_text()
    raw = raw.replace("../icon.svg", embed(DOC / "icon.svg", "image/svg+xml"))
    style = (WEB / "nano.css").read_text()
    for name in ("inter.woff2", "plex.woff2"):
        style = style.replace(
            "../fonts/" + name, embed(DOC / "fonts" / name, "font/woff2")
        )
    raw = raw.replace(
        '<link rel="stylesheet" href="nano.css">', "<style>" + style + "</style>"
    )
    body = []
    for name in ("checks", "plans"):
        data = (WEB / (name + ".json")).read_text().replace("<", "\\u003c")
        body.append(f'<script type="application/json" id="data-{name}">{data}</script>')
    scripts = []
    for name in ("nano.js", "app.js"):
        js = (WEB / name).read_text()
        if "</script" in js.lower():
            raise ValueError("Unexpected script end")
        raw = raw.replace(f'<script defer src="{name}"></script>', "")
        scripts.append(csp(js))
        body.append("<script>" + js + "</script>")
    for name in ("nemo-check.pyz", "nemo-template.zip"):
        blob = embed(WEB / name, "application/octet-stream")
        raw = raw.replace(f'href="{name}" download', f'href="{blob}" download="{name}"')
    notices = [
        ROOT / "LICENSE",
        DOC / "fonts/INTER-LICENSE.txt",
        DOC / "fonts/PLEX-LICENSE.txt",
    ]
    for path in notices:
        text = path.read_text().replace("<", "\\u003c")
        body.append(
            '<script type="text/plain" data-notice="'
            + path.name
            + '">'
            + text
            + "</script>"
        )
    raw = raw.replace("</body>", "\n".join(body) + "\n</body>")
    raw = raw.replace("script-src 'self'", "script-src " + " ".join(scripts))
    raw = raw.replace("connect-src 'self'", "connect-src 'none'")
    raw = raw.replace("style-src 'self'", "style-src " + csp(style))
    raw = raw.replace(
        "img-src 'self'; font-src 'self'", "img-src data:; font-src data:"
    )
    if raw.count('download="nemo-') != 4 or 'src="../' in raw or "script defer" in raw:
        raise ValueError("Missing or unexpected asset")
    return raw.encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "dist/mistral-5-nano.html")
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = build()
    with args.out.open("xb") as f:
        f.write(data)
    print(args.out.name, len(data), hashlib.sha256(data).hexdigest())
