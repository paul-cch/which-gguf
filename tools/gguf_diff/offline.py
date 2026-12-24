"""Bundle GGUF Diff, tensor index, local file reader and their licenses in one HTML file."""

import argparse
import base64
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
APP = DOCS / "gguf-diff"


def b64(data):
    return base64.b64encode(data).decode("ascii")


def build():
    source = (APP / "index.html").read_text()
    page = re.sub(r'  <link rel="preload".*?\n', "", source)
    page = page.replace("Local file or Hub URL", "Open local file")
    css = (APP / "compare.css").read_text()
    for f in (DOCS / "fonts").glob("*.woff2"):
        css = css.replace(
            "../fonts/" + f.name, "data:font/woff2;base64," + b64(f.read_bytes())
        )
    page = page.replace(
        '<link rel="stylesheet" href="compare.css">', "<style>" + css + "</style>"
    )
    page = page.replace(
        '"../icon.svg"',
        '"data:image/svg+xml;base64,' + b64((DOCS / "icon.svg").read_bytes()) + '"',
    )
    page = page.replace('href="../"', 'href="https://paul-cch.github.io/which-gguf/"')
    page = page.replace('href="../engine-licenses.txt"', 'href="#licenses"')
    page = page.replace(
        "Opening the 1.86 MB tensor index…", "Opening the offline tensor index…"
    )
    page = page.replace(
        "For public Hugging Face links the browser contacts the Hub when you ask it to open the repository or read file prefixes.",
        "This offline edition reads local files and its built-in catalog. Use the online edition to check new public Hugging Face files.",
    )
    files = [
        ROOT / "LICENSE",
        ROOT / "data/LICENSE.md",
        DOCS / "engine-licenses.txt",
        *sorted((DOCS / "fonts").glob("*.txt")),
    ]
    licenses = "\n\n".join(f.read_text() for f in files)
    page = page.replace(
        "</main>",
        '<details class="guide" id="licenses"><summary>Licenses for the offline viewer</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'
        + html.escape(licenses)
        + "</pre></details>\n</main>",
    )
    scripts = re.findall(r'<script defer src="([^"]+)"></script>', source)
    if scripts != ["../inspect-core.js", "diff.js", "flow.js", "app.js"]:
        raise ValueError("Check script list")
    page = re.sub(r'  <script defer src="[^"]+"></script>\n', "", page)
    worker = (
        "self.bundledWasm=Uint8Array.from(atob('"
        + b64((APP / "reader.wasm").read_bytes())
        + "'),x=>x.charCodeAt(0));\n"
        + (APP / "reader.js").read_text()
        + "\n"
        + (APP / "worker.js").read_text()
    )
    payload = {
        "worker": b64(worker.encode()),
        "index": b64((APP / "layouts.bin").read_bytes()),
    }
    code = "window.DIFF_BUNDLE=" + json.dumps(payload, separators=(",", ":")) + ";\n"
    code += "\n;\n".join((APP / name).read_text() for name in scripts)
    if "</script" in code.lower() or "</style" in css.lower():
        raise ValueError("Unexpected closing tag")
    page = page.replace("</body>", "<script>\n" + code + "\n</script>\n</body>")
    policy = "default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'unsafe-inline'; worker-src blob:; font-src data:; img-src data: blob:; connect-src 'none'; base-uri 'none'; form-action 'none'"
    return page.replace(
        "<head>",
        '<head>\n  <meta http-equiv="Content-Security-Policy" content="'
        + policy
        + '">',
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    target = cli.parse_args().out
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(build())
    print(target.name, target.stat().st_size, "bytes")
