"""Bundle the Qwen4 batching comparison with its data and no question text."""

import argparse
import html
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from choices_page import DOCS, data_uri, inline_hash, require

PAGE = DOCS / "kv-choices/batch"


def offline():
    template = (PAGE / "index.html").read_text(encoding="utf-8")
    page = template.replace(
        "../../icon.svg", data_uri(DOCS / "icon.svg", "image/svg+xml")
    )
    css = (PAGE / "style.css").read_text(encoding="utf-8")
    licenses = []
    for font in ["inter", "plex"]:
        src = f"../../fonts/{font}.woff2"
        css = css.replace(src, data_uri(DOCS / "fonts" / f"{font}.woff2", "font/woff2"))
        licenses.append(
            (DOCS / "fonts" / f"{font.upper()}-LICENSE.txt").read_text(encoding="utf-8")
        )
    license_text = html.escape("\n\n".join(licenses))
    page = page.replace(
        "</footer>",
        '</footer><details class="wrap"><summary>Font licenses</summary>'
        f"<pre>{license_text}</pre></details>",
    )
    page = page.replace(
        '<link rel="stylesheet" href="style.css">', f"<style>{css}</style>"
    )
    pattern = r'<script defer src="([^"]+)"></script>'
    names = re.findall(pattern, page)
    require(names == ["../questions.js", "data.js", "batch.js"], "Check script order")
    js = "\n".join((PAGE / name).read_text(encoding="utf-8") for name in names)
    require("</script" not in js.lower(), "Unexpected script terminator")
    page = re.sub(pattern, "", page).replace("</body>", f"<script>{js}</script></body>")
    policy = (
        f"default-src 'none'; script-src {inline_hash(js)}; style-src {inline_hash(css)}; "
        "img-src data:; font-src data:; connect-src 'none'; base-uri 'none'; form-action 'none'"
    )
    page = re.sub(
        '(?<=http-equiv="Content-Security-Policy" content=")[^"]+', policy, page
    )
    page = page.replace(
        'href="choices.csv"',
        'href="' + data_uri(PAGE / "choices.csv", "text/csv") + '"',
    )
    require(
        policy in page and 'src="../' not in page and 'href="../' not in page,
        "External resource",
    )
    return page.encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    with parser.parse_args().out.open("xb") as target:
        target.write(offline())
