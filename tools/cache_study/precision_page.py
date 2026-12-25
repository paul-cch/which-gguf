"""Bundle the KV precision viewer and three CSVs for use without a connection."""

import argparse
import base64
import hashlib
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
PAGE = DOCS / "kv-precision"
HOME = "https://paul-cch.github.io/which-gguf/"


def data_uri(file, mime):
    body = base64.b64encode(file.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{body}"


def inline_hash(text):
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return "'sha256-" + base64.b64encode(digest).decode("ascii") + "'"


def offline():
    template = (PAGE / "index.html").read_text(encoding="utf-8")
    page = template.replace('<html lang="en">', '<html lang="en" data-offline>')
    page = page.replace("../icon.svg", data_uri(DOCS / "icon.svg", "image/svg+xml"))
    page = page.replace('href="../', 'href="' + HOME)
    page = re.sub('  <meta (?:property="og:|name="twitter:).*?\n', "", page)
    page = re.sub(
        r'<a id="offline"[^>]+>.*?</a>',
        "<span>Offline copy</span>",
        page,
    )
    css = (PAGE / "study.css").read_text(encoding="utf-8")
    licenses = [ROOT / "LICENSE"]
    for font in ["inter", "plex"]:
        src = f"../fonts/{font}.woff2"
        css = css.replace(src, data_uri(PAGE / src, "font/woff2"))
        licenses.append(DOCS / "fonts" / f"{font.upper()}-LICENSE.txt")
    notices = html.escape("\n\n".join(f.read_text(encoding="utf-8") for f in licenses))
    page = page.replace(
        "</main>",
        '<details class="notices"><summary>Software and font licenses</summary>'
        f"<pre>{notices}</pre></details>\n  </main>",
    )
    page = page.replace(
        '<link rel="stylesheet" href="study.css">', f"<style>{css}</style>"
    )
    tags = r'<script defer src="([\w-]+\.js)"></script>'
    names = re.findall(tags, page)
    if names != ["data.js", "study.js", "winogrande.js", "choices.js", "view.js"]:
        raise ValueError("Check viewer script order")
    js = "\n;\n".join((PAGE / name).read_text(encoding="utf-8") for name in names)
    if "</script" in js.lower() or "</style" in css.lower():
        raise ValueError("Unexpected inline content")
    page = re.sub(tags, "", page)
    for name in ("windows.csv", "passages.csv", "winogrande.csv"):
        key = f'href="{name}"'
        if key not in page:
            raise ValueError(f"Missing download link for {name}")
        page = page.replace(key, 'href="' + data_uri(PAGE / name, "text/csv") + '"')
    page = page.replace("</body>", f"<script>{js}</script>\n</body>")
    styles = re.findall(r"<style>(.*?)</style>", page, flags=re.DOTALL)
    if len(styles) != 2 or styles[0] != css:
        raise ValueError("Expected the main stylesheet and a no-script fallback")
    policy = (
        f"default-src 'none'; script-src {inline_hash(js)}; "
        f"style-src {' '.join(map(inline_hash, styles))}; "
        "img-src data:; font-src data:; connect-src 'none'; "
        "base-uri 'none'; form-action 'none'"
    )
    page = page.replace(
        '<meta charset="utf-8">',
        '<meta charset="utf-8">\n  '
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">',
    )
    if policy not in page or re.search(r'(?:src|href)="(?!data:|https://|#)', page):
        raise ValueError("Check offline resources")
    return page.encode("utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--offline", type=Path, required=True, help="New HTML file")
    dest = cli.parse_args().offline
    payload = offline()
    with dest.open("xb") as f:
        f.write(payload)
    print(hashlib.sha256(payload).hexdigest(), dest.name, len(payload))
