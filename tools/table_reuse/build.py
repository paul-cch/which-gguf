"""Bundle the checker and picker for offline use. No network or weight files."""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs/reuse"
HERE = Path(__file__).resolve().parent
PROOF = ROOT / "data/gguf-table-proof.json"
if __package__:
    from ..identity import build as identity
    from . import gguf_reuse
else:
    sys.path.insert(0, str(ROOT))
    from tools.identity import build as identity
    from tools.table_reuse import gguf_reuse


def pack():
    page = (PAGE / "index.html").read_text(encoding="utf-8")
    style = (PAGE / "style.css").read_text(encoding="utf-8")
    for face in ("inter", "plex"):
        path = PAGE.parent / "fonts" / (face + ".woff2")
        style = identity.once(
            style,
            "../fonts/" + path.name,
            "data:font/woff2;base64," + identity.b64(path.read_bytes()),
        )
    page = identity.once(
        page, '<link rel="stylesheet" href="style.css">', "<style>" + style + "</style>"
    )
    icon = identity.b64((PAGE.parent / "icon.svg").read_bytes())
    page = page.replace("../icon.svg", "data:image/svg+xml;base64," + icon)
    page = identity.once(
        page, 'href="../index.html"', 'href="' + identity.ROOT_URL + '"'
    )
    page = identity.once(
        page,
        'href="../identify/hash-wasm-LICENSE.txt"',
        'href="' + identity.LICENSE_URL + '"',
    )
    page = identity.once(page, ">Save offline</a>", ">Latest copy</a>")
    page = identity.once(
        page,
        'href="switches.csv">Read all',
        'href="https://paul-cch.github.io/which-gguf/reuse/switches.csv">Read all',
    )
    for table in ("tables.csv", "switches.csv"):
        raw = identity.b64((PAGE / table).read_bytes())
        page = page.replace(
            'href="' + table + '" download',
            'href="data:text/csv;base64,' + raw + '" download="' + table + '"',
        )
    for file, pin in identity.VENDOR.items():
        if identity.sha((identity.PAGE / file).read_bytes()) != pin:
            raise ValueError("Check hash-wasm release")
    scripts = []
    for src in (
        "../identify/sha256.umd.min.js",
        "../identify/read.js",
        "catalog.js",
        "core.js",
        "app.js",
    ):
        code = (PAGE / src).read_text(encoding="utf-8")
        if "</script" in code.lower():
            raise ValueError("Unexpected embedded script tag")
        scripts.append(code)
        page = identity.once(page, '<script defer src="' + src + '"></script>', "")
    bundle = "\n".join("<script>" + code + "</script>" for code in scripts)
    licenses = [ROOT / "LICENSE", identity.PAGE / "hash-wasm-LICENSE.txt"]
    licenses.extend(
        PAGE.parent / "fonts" / name
        for name in ("INTER-LICENSE.txt", "PLEX-LICENSE.txt")
    )
    notes = "\n\n".join(f.read_text(encoding="utf-8") for f in licenses)
    page = identity.once(
        page,
        "</body>",
        bundle + "\n<!--\n" + notes.replace("--", "- -") + "\n-->\n</body>",
    )
    policy = "default-src 'none'; script-src 'wasm-unsafe-eval' " + " ".join(
        map(identity.csp, scripts)
    )
    policy += "; style-src " + identity.csp(style)
    policy += "; font-src data:; img-src data:; connect-src 'none'; base-uri 'none'; form-action 'none'; object-src 'none'"
    page, n = re.subn(
        r'(<meta http-equiv="Content-Security-Policy" content=")[^"]+',
        lambda m: m[1] + policy,
        page,
    )
    if n != 1 or 'src="../' in page or 'href="../' in page:
        raise ValueError("Unsafe or incomplete offline package")
    return page.encode("utf-8")


def build(dest):
    index, _ = gguf_reuse.load()
    if index["flags"] != gguf_reuse.FLAGS.split():
        raise ValueError("Different CPU flags")
    dest.mkdir(parents=True, exist_ok=True)
    kit = dest / "gguf-reuse.pyz"
    html = dest / "gguf-reuse.html"
    if kit.exists() or html.exists():
        raise ValueError("Use a new output directory")
    body = pack()
    members = {
        "__main__.py": HERE / "gguf_reuse.py",
        "catalog.js": PAGE / "catalog.js",
        "gguf-table-proof.json": PROOF,
        "LICENSE": ROOT / "LICENSE",
    }
    with zipfile.ZipFile(kit, "x") as archive:
        for name, path in members.items():
            entry = zipfile.ZipInfo(name)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, path.read_bytes())
    html.write_bytes(body)
    for artifact in (html, kit):
        print(identity.sha(artifact.read_bytes()), artifact.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
