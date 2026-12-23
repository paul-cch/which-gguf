"""Bundle the interactive picker, index and font licenses in one offline HTML file."""

import base64
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def uri(name, mime):
    blob = base64.b64encode((DOCS / name).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{blob}"


def build():
    page = (DOCS / "index.html").read_text(encoding="utf-8")
    page = re.sub(r'  <link rel="preload".*?\n', "", page)
    page = re.sub(r'  <script defer src="(?:engine|app)\.js"></script>\n', "", page)
    page = page.replace('"icon.svg"', f'"{uri("icon.svg", "image/svg+xml")}"')
    page = page.replace('class="brand" href="./"', 'class="brand" href="#"')
    css = (DOCS / "style.css").read_text(encoding="utf-8")
    for f in (DOCS / "fonts").glob("*.woff2"):
        name = f"fonts/{f.name}"
        css = css.replace(name, uri(name, "font/woff2"))
    page = page.replace('<link rel="stylesheet" href="style.css">', f"<style>{css}</style>")
    licenses = [ROOT / "LICENSE", ROOT / "data/LICENSE.md", *sorted((DOCS / "fonts").glob("*.txt"))]
    notices = "\n\n".join(f.read_text(encoding="utf-8") for f in licenses)
    catalog = (DOCS / "catalog.json").read_text(encoding="utf-8").replace("<", "\\u003c")
    script = f"window.OFFLINE_INDEX={catalog};\n"
    for name in ("engine.js", "app.js"):
        script += (DOCS / name).read_text(encoding="utf-8") + "\n"
    if "</script" in script.lower() or "</style" in css.lower():
        raise ValueError("Unexpected inline closing tag")
    return page.replace(
        "</body>",
        f'<pre hidden id="licenses">{html.escape(notices)}</pre>\n<script>{script}</script>\n</body>',
    )


if __name__ == "__main__":
    path = ROOT / "dist/which-gguf.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(build(), encoding="utf-8")
    print(path, path.stat().st_size, "bytes")
