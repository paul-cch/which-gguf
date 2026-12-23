"""Bundle the picker, inspector and vision calculator for offline use."""

import base64
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def encoded(name):
    return base64.b64encode((DOCS / name).read_bytes()).decode("ascii")


def uri(name, mime):
    return f"data:{mime};base64,{encoded(name)}"


def read(name):
    return (DOCS / name).read_text(encoding="utf-8")


def build(source):
    page = read(source)
    page = re.sub(r'  <link rel="preload".*?\n', "", page)
    scripts = re.findall(r'  <script defer src="([\w-]+\.js)"></script>', page)
    page = re.sub(r'  <script defer src="[\w-]+\.js"></script>\n', "", page)
    page = page.replace('"icon.svg"', f'"{uri("icon.svg", "image/svg+xml")}"')
    for sheet in re.findall(r'<link rel="stylesheet" href="([\w-]+\.css)">', page):
        css = read(sheet)
        for f in (DOCS / "fonts").glob("*.woff2"):
            name = f"fonts/{f.name}"
            css = css.replace(name, uri(name, "font/woff2"))
        if "</style" in css.lower():
            raise ValueError("Unexpected inline closing tag")
        page = page.replace(f'<link rel="stylesheet" href="{sheet}">', f"<style>{css}</style>")
    licenses = [ROOT / "LICENSE", ROOT / "data/LICENSE.md", *sorted((DOCS / "fonts").glob("*.txt"))]
    if source == "inspect.html":
        licenses.append(DOCS / "engine-licenses.txt")
        page = page.replace('href="./"', 'href="which-gguf.html"')
        wasm = encoded("planner.wasm")
        worker = (
            "self.bundledWasm=Uint8Array.from(atob('"
            + wasm
            + "'),c=>c.charCodeAt(0));\n"
            + read("planner.js")
            + "\n"
            + read("inspect-worker.js")
        )
        script = "window.inspectorWorker=" + json.dumps(worker).replace("<", "\\u003c") + ";\n"
    else:
        page = page.replace('href="./"', 'href="which-gguf.html"' if source == "vision.html" else 'href="#"')
        page = page.replace('href="inspect.html"', 'href="check-gguf.html"')
        catalog = read("catalog.json").replace("<", "\\u003c")
        vision = read("vision.json").replace("<", "\\u003c")
        script = f"window.OFFLINE_INDEX={catalog};\nwindow.OFFLINE_VISION={vision};\n"
        if source == "index.html":
            # Online guides are separate from the three offline calculators.
            page = re.sub(
                r'href="([a-z0-9-]+)/index.html([#a-z0-9-]*)"',
                r'href="https://paul-cch.github.io/which-gguf/\1/\2"',
                page,
            )
            types = read("tensor-types.json").replace("<", "\\u003c")
            script += f"window.OFFLINE_TYPES={types};\n"
    notices = "\n\n".join(f.read_text(encoding="utf-8") for f in licenses)
    for name in scripts:
        script += read(name) + "\n"
    if "</script" in script.lower():
        raise ValueError("Unexpected inline closing tag")
    return page.replace(
        "</body>",
        f'<pre hidden id="licenses">{html.escape(notices)}</pre>\n<script>{script}</script>\n</body>',
    )


if __name__ == "__main__":
    for name, source in (
        ("which-gguf.html", "index.html"),
        ("check-gguf.html", "inspect.html"),
        ("vision.html", "vision.html"),
    ):
        path = ROOT / "dist" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(build(source), encoding="utf-8")
        print(path, path.stat().st_size, "bytes")
