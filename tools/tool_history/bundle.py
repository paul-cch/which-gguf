"""Build a self-contained HTML page and a dependency-free Node CLI."""

import argparse
import base64
import gzip
import hashlib
import html
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOCS = ROOT / "docs"
WEB = DOCS / "tool-calls"
HOME = "https://paul-cch.github.io/which-gguf/"


def base64text(data):
    return base64.b64encode(data).decode("ascii")


def script_hash(text):
    return "'sha256-" + base64text(hashlib.sha256(text.encode()).digest()) + "'"


def swap(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old[:80]!r}")
    return text.replace(old, new)


def encoded_wasm():
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", filename="", mtime=0) as writer:
        writer.write((WEB / "engine.wasm").read_bytes())
    return base64text(out.getvalue())


def source(name):
    return (WEB / name).read_text(encoding="utf-8")


def notices(fonts):
    paths = [ROOT / "LICENSE", WEB / "notices.txt", DOCS / "kv-lab/engine-licenses.txt"]
    if fonts:
        paths.extend(sorted((DOCS / "fonts").glob("*-LICENSE.txt")))
    return "\n\n".join(f.read_text(encoding="utf-8") for f in paths)


def node():
    cli = (HERE / "check.cjs").read_text(encoding="utf-8")
    start = cli.index("async function resources()")
    end = cli.index("const usage =")
    body = "\n".join(
        [
            "// Bundled by bundle.py. All embedded code comes from docs/tool-calls.",
            "void " + json.dumps(notices(False)) + ";",
            "async function resources() {",
            "  const module = {exports:{}};",
            source("data.js"),
            source("check.js"),
            source("engine.js"),
            "  return {api:ToolReplay, data:ToolCases, loader:LoadHistory,",
            "    bytes:()=>require('node:zlib').gunzipSync(Buffer.from('"
            + encoded_wasm()
            + "','base64'))};",
            "}",
            "",
        ]
    )
    return cli[:start] + body + cli[end:]


def offline():
    worker = source("worker.js")
    worker = worker[worker.index("let engineInstance") :]
    worker = "\n".join(
        [
            "'use strict';",
            source("check.js"),
            source("engine.js"),
            "async function loadWasm() {",
            "  const bytes = Uint8Array.from(atob('"
            + encoded_wasm()
            + "'), c => c.charCodeAt(0));",
            "  const raw = new Response(bytes).body.pipeThrough(new DecompressionStream('gzip'));",
            "  return new Uint8Array(await new Response(raw).arrayBuffer());",
            "}",
            worker,
        ]
    )
    js = "\n".join([source("data.js"), source("check.js"), source("app.js")])
    js = swap(
        js,
        "return new Worker('./worker.js');",
        """
    const source = 'const ToolCases=' + JSON.stringify(ToolCases) + ';\\n' + """
        + json.dumps(worker)
        + """;
    const url = URL.createObjectURL(new Blob([source], {type:'text/javascript'}));
    try { return new Worker(url); } finally { URL.revokeObjectURL(url); }
    """,
    )
    style = source("style.css")
    for name in ("inter", "plex"):
        path = "fonts/" + name + ".woff2"
        style = swap(
            style,
            "../" + path,
            "data:font/woff2;base64," + base64text((DOCS / path).read_bytes()),
        )
    if "</script" in js.lower() or "</style" in style.lower():
        raise ValueError("Unexpected closing tag in inline content")
    page = source("index.html")
    for name in ("data", "check", "app"):
        page = swap(page, f'  <script defer src="{name}.js"></script>\n', "")
    page = swap(
        page, '<link rel="stylesheet" href="style.css">', "<style>" + style + "</style>"
    )
    page = swap(page, "script-src 'self'", "script-src " + script_hash(js))
    page = swap(page, "style-src 'self'", "style-src " + script_hash(style))
    page = swap(page, "worker-src 'self'", "worker-src blob:")
    page = swap(page, "font-src 'self'", "font-src data:")
    page = swap(page, "img-src 'self' data:", "img-src data:")
    page = swap(page, "connect-src 'self'", "connect-src 'none'")
    page = page.replace(
        "../icon.svg",
        "data:image/svg+xml;base64," + base64text((DOCS / "icon.svg").read_bytes()),
    )
    page = page.replace('href="../index.html"', f'href="{HOME}"')
    page = swap(page, 'href="notices.txt"', 'href="#licenses"')
    page = swap(page, 'href="../kv-lab/engine-licenses.txt"', 'href="#licenses"')
    page = swap(page, "Offline version ↓", "Get another copy ↓")
    legal = (
        '<details class="wrap meta" id="licenses"><summary>Licenses for the offline file</summary><pre>'
        + html.escape(notices(True))
        + "</pre></details>"
    )
    return swap(page, "</body>", legal + "\n<script>" + js + "</script>\n</body>")


def standalone_probe():
    source_text = (HERE / "probe.py").read_text(encoding="utf-8")
    cases = json.loads((HERE / "cases.json").read_bytes())
    payload = json.dumps(cases, ensure_ascii=False, separators=(",", ":"))
    return swap(
        source_text,
        'json.loads((Path(__file__).parent / "cases.json").read_bytes())',
        f"json.loads({payload!r})",
    ).replace("from pathlib import Path\n", "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="A new output directory")
    folder = parser.parse_args().directory
    artifacts = {
        "check-tools.cjs": node(),
        "tool-calls.html": offline(),
        "probe.py": standalone_probe(),
    }
    folder.mkdir()
    for name, body in artifacts.items():
        raw = body.encode()
        (folder / name).write_bytes(raw)
        print(hashlib.sha256(raw).hexdigest(), name, len(raw))


if __name__ == "__main__":
    main()
