"""Bundle the Puli split calculator as one local HTML file."""

import argparse
import base64
import hashlib
import html
import re
from pathlib import Path
from urllib.parse import urljoin

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs"
PAGE = DOCS / "loyal-puli-1-5/split"
LINK = "https://paul-cch.github.io/which-gguf/loyal-puli-1-5/split/"


def inline(path, mime):
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode()


def digest(text):
    value = hashlib.sha256(text.encode()).digest()
    return "'sha256-" + base64.b64encode(value).decode() + "'"


def build(dest):
    page = (PAGE / "index.html").read_text("utf-8")
    page = page.replace("../../icon.svg", inline(DOCS / "icon.svg", "image/svg+xml"))
    css = (PAGE / "split.css").read_text("utf-8")
    names = re.findall(r'<script defer src="([^"]+)"></script>', page)
    if names != ["../../device/report.js", "plans.js", "split.js", "app.js"]:
        raise ValueError("Check script order")
    js = "\n".join((PAGE / name).read_text("utf-8") for name in names)
    licenses = [ROOT / "LICENSE", ROOT / "data/LICENSE.md"]
    for font in ["inter", "plex"]:
        path = f"fonts/{font}.woff2"
        css = css.replace("../../" + path, inline(DOCS / path, "font/woff2"))
        licenses.append(DOCS / f"fonts/{font.upper()}-LICENSE.txt")
    if "</script" in js.lower() or "</style" in css.lower():
        raise ValueError("Unexpected terminator")
    page = re.sub(r'\s*<link rel="stylesheet" href="split.css">', "", page)
    page = re.sub(r'\s*<script defer src="[^"]+"></script>', "", page)
    page = re.sub(
        r'href="(\.\./[^"]*)"', lambda m: f'href="{urljoin(LINK, m[1])}"', page
    )
    policy = (
        f"default-src 'none'; script-src {digest(js)}; style-src {digest(css)}; "
        "img-src data:; font-src data:; connect-src 'none'; "
        "base-uri 'none'; form-action 'none'"
    )
    page = re.sub(
        '(?<=http-equiv="Content-Security-Policy" content=")[^"]+', policy, page
    )
    page = page.replace("</head>", f"<style>{css}</style>\n</head>")
    notices = html.escape("\n\n".join(f.read_text("utf-8") for f in licenses))
    page = page.replace("</footer>", f"<div hidden>{notices}</div></footer>")
    page = page.replace("</body>", f"<script>{js}</script>\n</body>")
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        f.write(page)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    build(cli.parse_args().out)
