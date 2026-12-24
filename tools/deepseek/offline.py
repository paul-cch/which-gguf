"""Bundle a calculator as a single offline file with a restrictive CSP."""

import argparse
import base64
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs"
WEB = DOC / "deepseek-v4-1-flash"


def single(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one instance of {old}")
    return text.replace(old, new)


def uri(path, mime):
    return (
        "data:"
        + mime
        + ";base64,"
        + base64.b64encode(path.read_bytes()).decode("ascii")
    )


def csp(code):
    return (
        "'sha256-"
        + base64.b64encode(hashlib.sha256(code.encode()).digest()).decode("ascii")
        + "'"
    )


def bundle(web=WEB):
    styles, scripts = {
        "mtp-speed": ("speed.css", ("timings.js", "example.js", "app.js")),
    }.get(web.name, ("style.css", ("plans.js", "planner.js", "app.js")))
    page = (web / "index.html").read_text()
    page = page.replace("../icon.svg", uri(DOC / "icon.svg", "image/svg+xml"))
    page = page.replace('href="../"', 'href="https://paul-cch.github.io/which-gguf/"')
    css = (web / styles).read_text()
    for name in ("inter.woff2", "plex.woff2"):
        css = single(css, "../fonts/" + name, uri(DOC / "fonts" / name, "font/woff2"))
    page = single(
        page, f'<link rel="stylesheet" href="{styles}">', "<style>" + css + "</style>"
    )
    code = []
    for name in scripts:
        script = (web / name).read_text()
        if "</script" in script.lower():
            raise ValueError("Unexpected script end")
        code.append(script)
        page = single(page, f'<script defer src="{name}"></script>', "")
    licenses = [
        ROOT / "LICENSE",
        DOC / "fonts/INTER-LICENSE.txt",
        DOC / "fonts/PLEX-LICENSE.txt",
    ]
    notices = "\n\n".join(f.read_text() for f in licenses).replace("--", "- -")
    embedded = (
        "\n".join("<script>" + s + "</script>" for s in code)
        + "\n<!--\n"
        + notices
        + "\n-->\n"
    )
    page = single(page, "</body>", embedded + "</body>")
    policy = (
        "default-src 'none'; script-src "
        + " ".join(map(csp, code))
        + "; style-src "
        + csp(css)
        + "; img-src data:; font-src data:; base-uri 'none'; form-action 'none'; connect-src 'none'"
    )
    page, n = re.subn(
        r'(<meta http-equiv="Content-Security-Policy" content=")[^"]+',
        lambda m: m[1] + policy,
        page,
    )
    if n != 1 or 'src="../' in page or 'href="../' in page:
        raise ValueError("Unexpected page dependency")
    return page.encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument(
        "--page",
        choices=(WEB.name, "nemotron-dory-2", "mtp-speed"),
        default=WEB.name,
        help="Calculator directory in docs (default: DeepSeek)",
    )
    args = cli.parse_args()
    buf = bundle(DOC / args.page)
    with args.out.open("xb") as f:
        f.write(buf)
    print(hashlib.sha256(buf).hexdigest(), len(buf), "bytes")
