"""Make one self-contained, network-disabled viewer with embedded license text."""

import argparse
import hashlib
import html
import re
import sys
from pathlib import Path
from urllib.parse import urljoin

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

from bundle import DOCS, LICENSE, PAGE, PAPA, ROOT, pin, uri
from pair import RESULTS
from sources import WEB, check, sources


def single():
    for name, digest in [
        ("papaparse.min.js", PAPA),
        ("PAPAPARSE-LICENSE.txt", LICENSE),
    ]:
        check(hashlib.sha256((PAGE / name).read_bytes()).hexdigest() == digest)
    page = (WEB / "index.html").read_text(encoding="utf-8")
    page, n = re.subn(
        r'\s*<a class="outline" id="offline"[^>]+>Save offline</a>', "", page
    )
    check(n == 1)
    page = page.replace("../../icon.svg", uri("image/svg+xml", DOCS / "icon.svg"))
    page = re.sub(
        r'href="(\.\./[^"]+)"',
        lambda m: f'href="{urljoin(RESULTS, m[1])}"',
        page,
    )
    assets = re.findall(r'<script defer src="([^"]+)"></script>', page)
    check(
        assets
        == [
            "../papaparse.min.js",
            "../bench.js",
            "data.js",
            "core.js",
            "local.js",
            "view.js",
        ]
    )
    js = "\n;\n".join((WEB / f).read_text(encoding="utf-8") for f in assets)
    css = (WEB / "style.css").read_text(encoding="utf-8")
    notices = [
        (
            "Benchmark measurements and comparisons · Creative Commons Attribution 4.0\n"
            "https://creativecommons.org/licenses/by/4.0/\n"
            "Which GGUF? selected and matched runs, normalized labels and recalculated "
            "statistics where original timings were available. Original datasets follow.\n"
        ),
        *(
            f"{item['title']} by {item['author']}\n{item['homepage']}\n{item['source']}"
            for item in sources().values()
        ),
        (ROOT / "LICENSE").read_text(encoding="utf-8"),
        (PAGE / "PAPAPARSE-LICENSE.txt").read_text(encoding="utf-8"),
    ]
    for name in ("inter", "plex"):
        path = f"fonts/{name}.woff2"
        css = css.replace("../../" + path, uri("font/woff2", DOCS / path))
        notices.append(
            (DOCS / f"fonts/{name.upper()}-LICENSE.txt").read_text(encoding="utf-8")
        )
    check(
        "</script" not in js.lower()
        and "</style" not in css.lower()
        and "../fonts/" not in css
    )
    policy = (
        f"default-src 'none'; script-src {pin(js)}; style-src {pin(css)}; "
        "img-src data:; font-src data:; connect-src 'none'; object-src 'none'; "
        "base-uri 'none'; form-action 'none'"
    )
    page = re.sub(
        r'<meta http-equiv="Content-Security-Policy" content="[^"]+">',
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">',
        page,
    )
    page = re.sub(r'\s*<script defer src="[^"]+"></script>', "", page)
    page = page.replace(
        '<link rel="stylesheet" href="style.css">', "<style>" + css + "</style>"
    )
    licenses = html.escape("\n\n".join(notices))
    page = page.replace(
        "</body>",
        '<details class="card terms"><summary>Data, software and font licenses</summary>'
        f'<pre tabindex="0">{licenses}</pre></details>\n<script>{js}</script>\n</body>',
    )
    check(
        policy in page
        and "script defer" not in page
        and "<style>" in page
        and "<script>" in page
    )
    check(not re.search(r'(?:href|src)="\.\.', page), "Unexpected relative link")
    return page.encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("output", type=Path)
    target = cli.parse_args().output
    result = single()
    with target.open("xb") as file:
        file.write(result)
    print(
        f"{target.name} · {len(result):,} bytes · SHA-256 {hashlib.sha256(result).hexdigest()}"
    )
