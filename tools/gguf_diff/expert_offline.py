"""Make a self-contained expert timing viewer with both complete CSVs."""

import argparse
import base64
import hashlib
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
APP = DOCS / "expert-cpu"
BASE = "https://paul-cch.github.io/which-gguf/"


def data_url(file, mime):
    return f"data:{mime};base64," + base64.b64encode(file.read_bytes()).decode("ascii")


def build():
    page = (APP / "index.html").read_text(encoding="utf-8")
    style = (APP / "style.css").read_text(encoding="utf-8")
    for font in (DOCS / "fonts").glob("*.woff2"):
        style = style.replace("../fonts/" + font.name, data_url(font, "font/woff2"))
    page = page.replace(
        '<link rel="stylesheet" href="style.css">', "<style>" + style + "</style>"
    )
    page = page.replace("../icon.svg", data_url(DOCS / "icon.svg", "image/svg+xml"))
    page = page.replace('href="../', 'href="' + BASE)
    page = page.replace('href="timings.csv" ', "")
    licensed = [ROOT / "LICENSE", ROOT / "data/LICENSE.md"]
    licensed.extend(sorted((DOCS / "fonts").glob("*.txt")))
    content = "\n\n".join(f.read_text(encoding="utf-8") for f in licensed)
    page = page.replace(
        "</article>",
        "<details><summary>Viewer, data and font licenses</summary>"
        '<pre style="white-space:pre-wrap;overflow-wrap:anywhere">'
        + html.escape(content)
        + "</pre></details>\n  </article>",
    )
    scripts = re.findall(r'<script defer src="([^"]+)"></script>', page)
    if scripts != ["bench.js", "app.js"] or "../fonts/" in style:
        raise ValueError("Check dependencies")
    page = re.sub(r'  <script defer src="[^"]+"></script>\n', "", page)
    code = "\n;\n".join((APP / name).read_text(encoding="utf-8") for name in scripts)
    data = {}
    for key, name in (("pinned", "timings.csv"), ("runner", "runner.csv")):
        raw = (APP / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() not in code:
            raise ValueError("Unexpected timing log")
        data[key] = raw.decode("ascii")
    js = (
        "window.EXPERT_BUNDLE=" + json.dumps(data, separators=(",", ":")) + ";\n" + code
    )
    if "</script" in js.lower() or "</style" in style.lower():
        raise ValueError("Unexpected closing tag")
    page = page.replace("</body>", "<script>\n" + js + "\n</script>\n</body>")
    policy = (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "font-src data:; img-src data:; connect-src 'none'; base-uri 'none'; form-action 'none'"
    )
    return page.replace(
        "<head>",
        '<head>\n  <meta http-equiv="Content-Security-Policy" content="'
        + policy
        + '">',
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    path = parser.parse_args().out
    with path.open("x", encoding="utf-8", newline="\n") as dest:
        dest.write(build())
    print(path.name, path.stat().st_size, "bytes")
