"""Pack the Cascade 3 checker, plans, file list and font licenses in one HTML file."""

import argparse
import base64
import hashlib
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
APP = DOCS / "cascade-3"
HOME = "https://paul-cch.github.io/which-gguf/"


def data_url(path, mime):
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode()


def integrity(text):
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return "'sha256-" + base64.b64encode(digest).decode() + "'"


def build():
    page = (APP / "index.html").read_text(encoding="utf-8")
    page, links = re.subn(
        r'<a href="https://github.com/paul-cch/which-gguf/releases/download/'
        r'cascade-v1\.0/cascade-3\.html">Save the offline checker</a>',
        '<a href="#licenses">Offline edition and licenses</a>',
        page,
    )
    scripts = re.findall(r'<script defer src="([^"]+)"></script>', page)
    if scripts != ["data.js", "check.js", "app.js"] or links != 1:
        raise ValueError("Check page assets")
    page = re.sub(r'  <script defer src="[^"]+"></script>\n', "", page)
    page = page.replace('href="../index.html"', f'href="{HOME}"')
    page = page.replace("../icon.svg", data_url(DOCS / "icon.svg", "image/svg+xml"))
    css = (APP / "style.css").read_text(encoding="utf-8")
    for path in (DOCS / "fonts").glob("*.woff2"):
        css = css.replace("../fonts/" + path.name, data_url(path, "font/woff2"))
    code = "'use strict';\n" + "\n;\n".join(
        (APP / file).read_text(encoding="utf-8") for file in scripts
    )
    if "</script" in code.lower() or "</style" in css.lower():
        raise ValueError("Unexpected closing tag")
    files = [
        ROOT / "LICENSE",
        ROOT / "data/LICENSE.md",
        *sorted((DOCS / "fonts").glob("*.txt")),
    ]
    credits = "\n\n".join(p.read_text(encoding="utf-8") for p in files)
    page = page.replace(
        "</main>",
        '<details class="box" id="licenses"><summary>Offline edition and licenses</summary>'
        "<p>The file check and comparison run offline. External links open online.</p>"
        "<pre>" + html.escape(credits) + "</pre></details>\n</main>",
    )
    page = page.replace(
        '<link rel="stylesheet" href="style.css">', "<style>" + css + "</style>"
    )
    page = page.replace("</body>", "<script>" + code + "</script>\n</body>")
    policy = (
        f"default-src 'none'; script-src {integrity(code)}; style-src {integrity(css)}; "
        "connect-src 'none'; font-src data:; img-src data:; base-uri 'none'; form-action 'none'"
    )
    page, n = re.subn(
        r'(<meta http-equiv="Content-Security-Policy" content=")[^"]+(">)',
        lambda m: m[1] + policy + m[2],
        page,
    )
    if n != 1 or 'src="../' in page or 'href="../' in page or "url(../" in page:
        raise ValueError("Incomplete offline edition")
    return page


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    target = cli.parse_args().out
    result = build()
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(result)
    print(target.name, target.stat().st_size, "bytes")
