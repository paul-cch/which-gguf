"""Build the standalone Linux checker or a single offline HTML file."""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DOCS = ROOT / "docs"
PAGE = DOCS / "glimmer-8gb"
sys.path.insert(0, str(HERE))
import fit


def checker(dest):
    contents = {
        "__main__.py": b"import fit\nfit.main()\n",
        "fit.py": (HERE / "fit.py").read_bytes(),
        "which_gguf_device.py": (ROOT / "which_gguf_device.py").read_bytes(),
        "layout.bin": fit.layout(),
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
        "data-LICENSE.md": (ROOT / "data/LICENSE.md").read_bytes(),
    }
    with zipfile.ZipFile(dest, "x") as archive:
        for path, data in contents.items():
            entry = zipfile.ZipInfo(path)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)


def b64(data):
    return base64.b64encode(data).decode("ascii")


def csp(value):
    return "'sha256-" + b64(hashlib.sha256(value.encode("utf-8")).digest()) + "'"


def offline():
    source = (PAGE / "index.html").read_text(encoding="utf-8")
    css = (PAGE / "style.css").read_text(encoding="utf-8")
    for font in ["plex", "inter"]:
        path = f"fonts/{font}.woff2"
        css = css.replace(
            "../" + path, "data:font/woff2;base64," + b64((DOCS / path).read_bytes())
        )
    scripts = re.findall(r'<script defer src="([^"]+)"></script>', source)
    if scripts != ["plans.js", "core.js", "app.js"]:
        raise ValueError("Check script list and order.")
    code = "\n".join((PAGE / name).read_text(encoding="utf-8") for name in scripts)
    if "</script" in code.lower() or "</style" in css.lower():
        raise ValueError("Unexpected closing tag.")
    source = re.sub(r'  <script defer src="[^"]+"></script>\n', "", source)
    source = source.replace(
        "../icon.svg",
        "data:image/svg+xml;base64," + b64((DOCS / "icon.svg").read_bytes()),
    )
    source = source.replace(
        '<link rel="stylesheet" href="style.css">', f"<style>{css}</style>"
    )
    source = source.replace("script-src 'self'", "script-src " + csp(code)).replace(
        "style-src 'self'", "style-src " + csp(css)
    )
    notices = [
        ROOT / "LICENSE",
        ROOT / "data/LICENSE.md",
        *sorted((DOCS / "fonts").glob("*.txt")),
    ]
    text = html.escape("\n\n".join(p.read_text(encoding="utf-8") for p in notices))
    return source.replace(
        "</body>", f"<pre hidden>{text}</pre>\n<script>{code}</script>\n</body>"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=["checker", "offline"])
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.kind == "checker":
        checker(args.output)
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(offline())
    print(hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output.name)
