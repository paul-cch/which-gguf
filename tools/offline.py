"""Bundle the browser tools and their data for offline use."""

import base64
import gzip
import hashlib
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
    if name.endswith(".gz"):
        return gzip.decompress((DOCS / name).read_bytes()).decode("utf-8")
    return (DOCS / name).read_text(encoding="utf-8")


def build(source, *, kit=False):
    page = read(source)
    if source == "mac/index.html":
        home = "https://paul-cch.github.io/which-gguf/"
        page = (page.replace('"../icon.svg"', '"icon.svg"')
                .replace('href="../"', 'href="' + ('which-gguf.html' if kit else home) + '"')
                .replace('href="../device/index.html"', 'href="' + ('llama-memory.html' if kit else home + 'device/') + '"')
                .replace('src="../engine.js"', 'src="engine.js"')
                .replace('href="mac.css"', 'href="mac/mac.css"'))
    if source == "moe/layers/index.html":
        home = "https://paul-cch.github.io/which-gguf/"
        page = (page.replace('"../../icon.svg"', '"icon.svg"')
                .replace('href="../../"', 'href="' + ('which-gguf.html' if kit else home) + '"')
                .replace('href="../index.html"', 'href="' + ('moe.html' if kit else home + 'moe/') + '"')
                .replace('href="../../device/index.html"', 'href="' + ('llama-memory.html' if kit else home + 'device/') + '"')
                .replace('href="../../kv-cache/index.html"', 'href="' + ('kv-cache.html' if kit else home + 'kv-cache/') + '"')
                .replace('href="../ram-or-vram/index.html"', 'href="' + home + 'moe/ram-or-vram/"')
                .replace('src="../../device/report.js"', 'src="report.js"')
                .replace('href="../moe.css"', 'href="moe/moe.css"')
                .replace('href="layers.css"', 'href="moe/layers/layers.css"'))
    if source == "moe/index.html":
        home = "https://paul-cch.github.io/which-gguf/"
        if kit:
            page = page.replace('href="' + home + 'moe/layers/"', 'href="qwen4-experts.html"')
        page = (page.replace('"../icon.svg"', '"icon.svg"')
                .replace('<script defer src="../inspect-core.js"', '<script defer src="inspect-core.js"')
                .replace('href="../"', 'href="' + ('which-gguf.html' if kit else home) + '"')
                .replace('href="../device/index.html"', 'href="' + ('llama-memory.html' if kit else home + 'device/') + '"')
                .replace('href="ram-or-vram/index.html"', 'href="' + home + 'moe/ram-or-vram/"')
                .replace('href="moe.css"', 'href="moe/moe.css"'))
    if source == "context-length/index.html":
        home = "https://paul-cch.github.io/which-gguf/"
        page = (page.replace('"../icon.svg"', '"icon.svg"')
                .replace('<script defer src="../', '<script defer src="')
                .replace('href="../"', 'href="' + ('which-gguf.html' if kit else home) + '"')
                .replace('href="../inspect.html"', 'href="' + ('check-gguf.html' if kit else home + 'inspect.html') + '"')
                .replace('href="../kv-cache/index.html"', 'href="' + ('kv-cache.html' if kit else home + 'kv-cache/') + '"')
                .replace('href="../device/index.html"', 'href="' + ('llama-memory.html' if kit else home + 'device/') + '"')
                .replace('href="../muse-glimmer/index.html"', 'href="' + home + 'muse-glimmer/"')
                .replace('href="../style.css"', 'href="style.css"')
                .replace('href="length.css"', 'href="context-length/length.css"'))
    if source == "kv-cache/index.html":
        home = "https://paul-cch.github.io/which-gguf/"
        page = (page.replace('"../icon.svg"', '"icon.svg"')
                .replace('href="../"', 'href="' + ('which-gguf.html' if kit else home) + '"')
                .replace('href="../inspect.html"', 'href="' + ('check-gguf.html' if kit else home + 'inspect.html') + '"')
                .replace('href="../context-length/index.html"', 'href="' + ('context-length.html' if kit else home + 'context-length/') + '"')
                .replace('href="../qwen4-engram/index.html"', 'href="' + home + 'qwen4-engram/"')
                .replace('href="../kv-precision/index.html', 'href="' + home + 'kv-precision/')
                .replace('href="../cache-vs-weights/index.html', 'href="' + home + 'cache-vs-weights/')
                .replace('href="../style.css"', 'href="style.css"')
                .replace('href="cache.css"', 'href="kv-cache/cache.css"')
                .replace('href="large-cache.csv" download', 'href="large-cache.csv"')
                .replace('href="large-cache.csv"',
                         f'download="large-cache.csv" href="{uri("kv-cache/large-cache.csv", "text/csv")}"')
                .replace('href="cache-controls.csv" download',
                         f'download="cache-controls.csv" href="{uri("kv-cache/cache-controls.csv", "text/csv")}"')
                .replace('href="mixed-cache.csv" download', 'href="mixed-cache.csv"')
                .replace('href="mixed-cache.csv"',
                         f'download="mixed-cache.csv" href="{uri("kv-cache/mixed-cache.csv", "text/csv")}"'))
    if source == "mtp/index.html":
        page = (page.replace('"../icon.svg"', '"icon.svg"')
                .replace('href="../"', 'href="which-gguf.html"')
                .replace('href="../inspect.html"', 'href="check-gguf.html"')
                .replace('href="../mtp-speed/index.html"', 'href="https://paul-cch.github.io/which-gguf/mtp-speed/"')
                .replace('href="../loyal-6gb/index.html#mtp"', 'href="https://paul-cch.github.io/which-gguf/loyal-6gb/#mtp"')
                .replace('href="../style.css"', 'href="style.css"')
                .replace('href="mtp.css"', 'href="mtp/mtp.css"')
                .replace('script-src \'self\'', "script-src 'unsafe-inline'")
                .replace('style-src \'self\'', "style-src 'unsafe-inline'")
                .replace('connect-src \'self\'', "connect-src 'none'")
                .replace('font-src \'self\'', 'font-src data:')
                .replace('img-src \'self\'', 'img-src data:'))
    page = re.sub(r'  <link rel="preload".*?\n', "", page)
    script_tag = r'  <script defer src="((?:identify/)?[\w-]+\.js)"></script>'
    scripts = re.findall(script_tag, page)
    page = re.sub(script_tag + r"\n", "", page)
    page = page.replace('"icon.svg"', f'"{uri("icon.svg", "image/svg+xml")}"')
    for sheet in re.findall(r'<link rel="stylesheet" href="([\w/-]+\.css)">', page):
        css = read(sheet)
        for f in (DOCS / "fonts").glob("*.woff2"):
            name = f"fonts/{f.name}"
            css = css.replace("../" + name, name).replace(name, uri(name, "font/woff2"))
        if "</style" in css.lower():
            raise ValueError("Unexpected inline closing tag")
        page = page.replace(f'<link rel="stylesheet" href="{sheet}">', f"<style>{css}</style>")
    licenses = [ROOT / "LICENSE", ROOT / "data/LICENSE.md", *sorted((DOCS / "fonts").glob("*.txt"))]
    if source == "mac/index.html":
        scripts = [name if name == "engine.js" else "mac/" + name for name in scripts]
        catalog = read("catalog.json").replace("<", "\\u003c")
        metal = read("apple-metal.json.gz").replace("<", "\\u003c")
        script = f"window.OFFLINE_MAC=[{catalog},{metal}];\n"
    elif source == "moe/layers/index.html":
        scripts = ["device/report.js" if n == "report.js" else "moe/layers/" + n for n in scripts]
        script = "window.OFFLINE_EXPERTS=true;\n"
    elif source == "moe/index.html":
        scripts = [name if name == "inspect-core.js" else "moe/" + name for name in scripts]
        script = "window.OFFLINE_MOE='" + encoded("moe/plans.json.gz") + "';\n"
    elif source == "context-length/index.html":
        shared = {"engine.js", "hub-link.js", "inspect-core.js"}
        scripts = [name if name in shared else "context-length/" + name for name in scripts]
        catalog = read("catalog.json").replace("<", "\\u003c")
        plans = read("context-length/plans.json").replace("<", "\\u003c")
        script = f"window.OFFLINE_CONTEXT={{catalog:{catalog},data:{plans}}};\n"
    elif source == "kv-cache/index.html":
        scripts = ["kv-cache/" + name for name in scripts]
        catalog = read("catalog.json").replace("<", "\\u003c")
        mixed = read("kv-cache/memory.json").replace("<", "\\u003c")
        script = f"window.OFFLINE_KV={{catalog:{catalog},mixed:{mixed}}};\n"
    elif source == "mtp/index.html":
        scripts = ["mtp/" + name for name in scripts]
        script = "window.OFFLINE_MTP=" + read("mtp/plans.json").replace("<", "\\u003c") + ";\n"
    elif source == "inspect.html":
        licenses.append(DOCS / "engine-licenses.txt")
        page = page.replace('href="engine-licenses.txt"', 'href="#licenses"')
        page = page.replace('href="./"', 'href="which-gguf.html"')
        if kit:
            page = page.replace('href="https://paul-cch.github.io/which-gguf/device/"', 'href="llama-memory.html"')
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
            metal = read("apple-metal.json.gz").replace("<", "\\u003c")
            script += f"window.OFFLINE_METAL={metal};\n"
            files = json.dumps(read("identify/catalog.js")).replace("<", "\\u003c")
            script += f"window.OFFLINE_FILES={files};\n"
            page = page.replace('href="mtp/index.html"', 'href="mtp.html"')
            if kit:
                page = page.replace('href="nanbeige/index.html"', 'href="nanbeige.html"')
                page = page.replace('href="moe/replay/index.html"', 'href="moe-replay.html"')
                page = page.replace('href="mac/index.html"', 'href="mac.html"')
                page = page.replace('href="moe/index.html', 'href="moe.html')
                page = page.replace('href="context-length/index.html"', 'href="context-length.html"')
                page = page.replace('href="kv-cache/index.html"', 'href="kv-cache.html"')
                page = page.replace('href="device/index.html', 'href="llama-memory.html')
            # Other guides are separate from the offline calculators.
            page = re.sub(
                r'href="((?:[a-z0-9-]+/)+)(index\.html|[a-z0-9-]+\.html)(?=[?#"])',
                lambda m: 'href="https://paul-cch.github.io/which-gguf/'
                + m[1]
                + ("" if m[2] == "index.html" else m[2]),
                page,
            )
            types = read("tensor-types.json").replace("<", "\\u003c")
            script += f"window.OFFLINE_TYPES={types};\n"
    if kit:
        page = page.replace('href="https://paul-cch.github.io/which-gguf/nanbeige/"', 'href="nanbeige.html"')
        page = page.replace('href="https://paul-cch.github.io/which-gguf/moe/replay/"', 'href="moe-replay.html"')
    notices = "\n\n".join(f.read_text(encoding="utf-8") for f in licenses)
    if kit:
        script = "window.OFFLINE_KIT=true;\n" + script
    for name in scripts:
        script += read(name) + "\n"
    if "</script" in script.lower():
        raise ValueError("Unexpected inline closing tag")
    if source == "moe/layers/index.html":
        digest = base64.b64encode(hashlib.sha256(script.encode("utf-8")).digest()).decode("ascii")
        page = (page.replace("default-src 'self'", "default-src 'none'; font-src data:; img-src data:")
                .replace("script-src 'self'", f"script-src 'sha256-{digest}'"))
    visibility = "hidden "
    if source == "inspect.html":
        # The link also works when opened directly or with scripting disabled.
        visibility = ""
        page = page.replace(
            "</head>",
            "<style>#licenses:not(:target){display:none}#licenses{white-space:pre-wrap;"
            "overflow-wrap:anywhere;max-width:76ch;margin:2rem auto}</style>\n</head>",
        )
    return page.replace(
        "</body>",
        f'<pre {visibility}id="licenses">{html.escape(notices)}</pre>\n<script>{script}</script>\n</body>',
    )


if __name__ == "__main__":
    for name, source in (
        ("which-gguf.html", "index.html"),
        ("check-gguf.html", "inspect.html"),
        ("kv-cache.html", "kv-cache/index.html"),
        ("context-length.html", "context-length/index.html"),
        ("mac.html", "mac/index.html"),
        ("moe.html", "moe/index.html"),
        ("qwen4-experts.html", "moe/layers/index.html"),
        ("mtp.html", "mtp/index.html"),
        ("vision.html", "vision.html"),
    ):
        path = ROOT / "dist" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(build(source), encoding="utf-8")
        print(path, path.stat().st_size, "bytes")
