"""Bundle the Glimmer calculator, answer comparisons and licenses in one HTML file."""

import argparse
import base64
import hashlib
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
APP = DOCS / "muse-glimmer"
HOME = "https://paul-cch.github.io/which-gguf/"


def data_url(path, mime):
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode()


def content_hash(text):
    raw = hashlib.sha256(text.encode("utf-8")).digest()
    return "'sha256-" + base64.b64encode(raw).decode() + "'"


def build():
    page = (APP / "index.html").read_text(encoding="utf-8")
    page = page.replace(
        ' or <a href="https://github.com/paul-cch/which-gguf/releases/download/'
        'glimmer-v1.2/muse-glimmer.html">save the offline calculator</a>',
        " offline",
    )
    scripts = re.findall(r'<script defer src="([^"]+)"></script>', page)
    if scripts != ["../device/report.js", "plan.js", "app.js"]:
        raise ValueError("Check script list")
    page = re.sub(r'  <script defer src="[^"]+"></script>\n', "", page)
    page = page.replace('href="../index.html"', f'href="{HOME}"')
    page = page.replace(
        'href="../coding-models/index.html"', f'href="{HOME}coding-models/"'
    )
    page = page.replace("../icon.svg", data_url(DOCS / "icon.svg", "image/svg+xml"))
    css = (APP / "glimmer.css").read_text(encoding="utf-8")
    for path in (DOCS / "fonts").glob("*.woff2"):
        css = css.replace("../fonts/" + path.name, data_url(path, "font/woff2"))
    payload = {
        name: json.loads((APP / (name + ".json")).read_bytes())
        for name in ("scores", "plans")
    }
    if payload["scores"]["schema"] != 2 or payload["plans"]["schema"] != 1:
        raise ValueError("Unexpected data")
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    code = "window.GLIMMER_DATA=" + data + ";\n"
    code += "\n;\n".join((APP / n).read_text(encoding="utf-8") for n in scripts)
    if "</script" in code.lower() or "</style" in css.lower():
        raise ValueError("Unexpected closing tag")
    files = [
        ROOT / "LICENSE",
        ROOT / "data/LICENSE.md",
        *sorted((DOCS / "fonts").glob("*.txt")),
    ]
    credits = "\n\n".join(f.read_text(encoding="utf-8") for f in files)
    page = page.replace(
        "</main>",
        '<details class="section"><summary>Offline edition and licenses</summary>'
        "<p>The plans and scores are built in. External links open online.</p>"
        "<pre>" + html.escape(credits) + "</pre></details>\n</main>",
    )
    page = page.replace(
        '<link rel="stylesheet" href="glimmer.css">', "<style>" + css + "</style>"
    )
    page = page.replace("</body>", "<script>" + code + "</script>\n</body>")
    policy = (
        f"default-src 'none'; script-src {content_hash(code)}; style-src {content_hash(css)}; "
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
