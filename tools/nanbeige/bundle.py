"""Build the standalone calculator using the checked-in site and data."""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
PAGE = DOCS / "nanbeige"


def encoded(blob):
    return base64.b64encode(blob).decode("ascii")


def inline(name, mime):
    return f"data:{mime};base64,{encoded((DOCS / name).read_bytes())}"


def csp(value):
    return "'sha256-" + encoded(hashlib.sha256(value.encode("utf-8")).digest()) + "'"


def build():
    source = (PAGE / "index.html").read_text(encoding="utf-8")
    css = (PAGE / "style.css").read_text(encoding="utf-8")
    for font in ("inter", "plex"):
        path = f"fonts/{font}.woff2"
        css = css.replace("../" + path, inline(path, "font/woff2"))
    sources = re.findall(r'<script defer src="([^"]+)"></script>', source)
    if sources != ["../device/report.js", "plans.js", "core.js", "app.js"]:
        raise ValueError("Check script list and order")
    script = "\n".join((PAGE / name).read_text(encoding="utf-8") for name in sources)
    if "</script" in script.lower() or "</style" in css.lower():
        raise ValueError("Unexpected closing tag")
    source = re.sub(r'  <script defer src="[^"]+"></script>\n', "", source)
    source = source.replace("../icon.svg", inline("icon.svg", "image/svg+xml"))
    source = source.replace('<link rel="stylesheet" href="style.css">', f"<style>{css}</style>")
    source = source.replace("script-src 'self'", "script-src " + csp(script))
    source = source.replace("style-src 'self'", "style-src " + csp(css))
    notices = [ROOT / "LICENSE", ROOT / "data/LICENSE.md", *sorted((DOCS / "fonts").glob("*.txt"))]
    text = html.escape("\n\n".join(p.read_text(encoding="utf-8") for p in notices))
    return source.replace("</body>", f"<pre hidden>{text}</pre>\n<script>{script}</script>\n</body>")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    with cli.parse_args().output.open("x", encoding="utf-8", newline="\n") as out:
        out.write(build())
