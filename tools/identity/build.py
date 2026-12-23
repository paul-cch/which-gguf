"""Bundle the same snapshot as a static site, self-contained HTML and Python zipapp."""

import argparse
import base64
import hashlib
import json
import re
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
PAGE = BASE / "docs/identify"
DATA = BASE / "data"
ROOT_URL = "https://paul-cch.github.io/which-gguf/"
LICENSE_URL = "https://github.com/paul-cch/which-gguf/blob/main/docs/identify/hash-wasm-LICENSE.txt"
VENDOR = {
    "sha256.umd.min.js": "0ab0ba5a8242ca02d4403e08a60b9308cb7322a175c3a5c3071c595fad1e65de",
    "hash-wasm-LICENSE.txt": "c14dea172f72f2714284a0ac2ab1b00b5352a01409d58255a46227ffc541debd",
}


def b64(buf):
    return base64.b64encode(buf).decode("ascii")


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def csp(text):
    return "'sha256-" + b64(hashlib.sha256(text.encode()).digest()) + "'"


def once(text, key, new):
    if text.count(key) != 1:
        raise ValueError(f"Unexpected page structure at {key!r}")
    return text.replace(key, new)


def html(catalog):
    page = (PAGE / "index.html").read_text(encoding="utf-8")
    style = (PAGE / "style.css").read_text(encoding="utf-8")
    for name in ("inter", "plex"):
        path = PAGE.parent / "fonts" / (name + ".woff2")
        style = once(
            style,
            "../fonts/" + path.name,
            "data:font/woff2;base64," + b64(path.read_bytes()),
        )
    page = once(
        page, '<link rel="stylesheet" href="style.css">', "<style>" + style + "</style>"
    )
    icon = b64((PAGE.parent / "icon.svg").read_bytes())
    page = page.replace("../icon.svg", "data:image/svg+xml;base64," + icon)
    page = page.replace('href="../', 'href="' + ROOT_URL)
    page = page.replace('href="hash-wasm-LICENSE.txt"', 'href="' + LICENSE_URL + '"')
    page = once(page, "Save offline\n", "Latest release\n")
    page = once(page, "Reading the local index…", "Opening offline copy…")
    for filename, pin in VENDOR.items():
        if sha((PAGE / filename).read_bytes()) != pin:
            raise ValueError("Unexpected hash-wasm build")
    lib = (PAGE / "sha256.umd.min.js").read_bytes()
    scripts = [
        lib.decode("utf-8"),
        (PAGE / "read.js").read_text(encoding="utf-8"),
        (PAGE / "lookup.js").read_text(encoding="utf-8"),
        catalog,
        (PAGE / "app.js").read_text(encoding="utf-8"),
    ]
    if any("</script" in source.lower() for source in scripts):
        raise ValueError("Embedded script tag")
    for filename in (
        "app.js",
        "read.js",
        "sha256.umd.min.js",
        "lookup.js",
        "catalog.js",
    ):
        page = once(page, '<script defer src="' + filename + '"></script>', "")
    bundle = "\n".join("<script>" + code + "</script>" for code in scripts)
    licenses = [
        (PAGE / "hash-wasm-LICENSE.txt").read_text(encoding="utf-8"),
        (BASE / "LICENSE").read_text(encoding="utf-8"),
    ]
    for name in ("INTER-LICENSE.txt", "PLEX-LICENSE.txt"):
        licenses.append((PAGE.parent / "fonts" / name).read_text(encoding="utf-8"))
    bundle += "\n<!--\n" + "\n\n".join(licenses).replace("--", "- -") + "\n-->\n"
    page = once(page, "</body>", bundle + "</body>")
    policy = "default-src 'none'; script-src 'wasm-unsafe-eval' " + " ".join(
        map(csp, scripts)
    )
    policy += "; style-src " + csp(style)
    policy += "; font-src data:; img-src data:; connect-src 'none'; base-uri 'none'; form-action 'none'; object-src 'none'"
    page, n = re.subn(
        r'(<meta http-equiv="Content-Security-Policy" content=")[^"]+',
        lambda m: m[1] + policy,
        page,
    )
    if n != 1 or 'src="../' in page or 'href="../' in page:
        raise ValueError("Offline page still needs a local asset")
    return page.encode("utf-8")


def build(out, source):
    out.mkdir(parents=True, exist_ok=True)
    file = PAGE / "catalog.js"
    summary = (DATA / "identity-summary.json").read_bytes()
    pins = json.loads(summary)
    for pin, name in (
        ("parquet_sha256", "gguf_files.parquet"),
        ("ollama_sha256", "ollama_layers.parquet"),
    ):
        if sha((DATA / name).read_bytes()) != pins[pin]:
            raise ValueError("Table mismatch")
    if source:
        compressed = source.read_bytes()
    else:
        compressed = base64.b64decode(
            file.read_text(encoding="ascii").split('"')[1], validate=True
        )
    if sha(compressed) != pins["catalog_sha256"]:
        raise ValueError("Unexpected index")
    catalog = 'window.ggufData="' + b64(compressed) + '";\n'
    if source:
        file.write_text(catalog, encoding="ascii")
    elif file.read_text(encoding="ascii") != catalog:
        raise ValueError("Unexpected catalog wrapper")
    (out / "gguf-id.html").write_bytes(html(catalog))
    with zipfile.ZipFile(out / "gguf-id.pyz", "w") as archive:
        for name, buf in [
            ("__main__.py", Path(__file__).with_name("gguf_id.py").read_bytes()),
            ("identity-summary.json", summary),
            ("digests.json.gz", compressed),
            ("LICENSE", (BASE / "LICENSE").read_bytes()),
        ]:
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 23, 0, 0, 0))
            archive.writestr(
                info,
                buf,
                compress_type=zipfile.ZIP_STORED
                if name.endswith(".gz")
                else zipfile.ZIP_DEFLATED,
            )
    for name in ["gguf-id.html", "gguf-id.pyz"]:
        print(sha((out / name).read_bytes()), name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument(
        "--source",
        type=Path,
        help="Publish a fresh digests.json.gz into the static page",
    )
    args = cli.parse_args()
    build(args.out, args.source)
