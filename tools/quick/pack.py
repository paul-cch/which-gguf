"""Build the offline HTML and the unpacked Chromium extension. Standard library only."""

import argparse
import base64
import gzip
import hashlib
import html
import io
import json
from pathlib import Path
import zipfile

import loyal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOCS = ROOT / "docs"
SCRIPTS = ["engine.js", "hub-link.js", "inspect-core.js", "quick/loyal.js", "quick/matrix.js", "quick/share.js", "quick/app.js"]
NOTICES = ["LICENSE", "data/LICENSE.md", "docs/fonts/INTER-LICENSE.txt", "docs/fonts/PLEX-LICENSE.txt"]
INPUTS = [
    "catalog.json", "apple-metal.json.gz", "icon.svg", "fonts/inter.woff2", "fonts/plex.woff2",
    "quick/index.html", "quick/surface.js", "quick/quick.css", *SCRIPTS,
]


def encode(blob):
    return base64.b64encode(blob).decode("ascii")


def csp(text):
    return "'sha256-" + encode(hashlib.sha256(text.encode("utf-8")).digest()) + "'"


def offline(files):
    def read(name):
        return files[name].decode("utf-8")

    content = read("quick/index.html")
    css = read("quick/quick.css")
    for font in ["inter", "plex"]:
        path = "fonts/" + font + ".woff2"
        css = css.replace("../" + path, "data:font/woff2;base64," + encode(files[path]))
    content = content.replace("../icon.svg", "data:image/svg+xml;base64," + encode(files["icon.svg"]))
    surface = read("quick/surface.js")
    content = content.replace('<script src="surface.js"></script>', "<script>" + surface + "</script>")
    content = content.replace('<link rel="stylesheet" href="quick.css">', "<style>" + css + "</style>")
    code = []
    for name in SCRIPTS:
        rel = name.removeprefix("quick/") if name.startswith("quick/") else "../" + name
        source = '<script defer src="' + rel + '"></script>'
        if content.count(source) != 1:
            raise ValueError("Check script load order for " + name)
        content = content.replace(source, "")
        code.append(read(name))
    bundle = "\n;\n".join(code)
    if "</script" in bundle.lower() or "</style" in css.lower():
        raise ValueError("Embedded source contains an HTML end tag")
    policy = (f"default-src 'none'; script-src {csp(surface)} {csp(bundle)}; "
              f"style-src {csp(css)}; img-src data:; font-src data:; base-uri 'none'; form-action 'none'")
    header = '<meta http-equiv="Content-Security-Policy" content="' + policy + '">'
    content = content.replace('<meta charset="utf-8">', '<meta charset="utf-8">\n  ' + header)
    payload = []
    for key, blob in [
        ("catalog", gzip.compress(files["catalog.json"], compresslevel=9, mtime=0)),
        ("apple-metal", files["apple-metal.json.gz"]),
    ]:
        payload.append(f'<script type="application/octet-stream" id="offline-{key}">{encode(blob)}</script>')
    licenses = "\n\n".join((ROOT / path).read_text(encoding="utf-8") for path in NOTICES)
    payload.append('<template id="licenses"><pre>' + html.escape(licenses) + '</pre></template>')
    payload.append("<script>" + bundle + "</script>")
    content = content.replace("</body>", "\n".join(payload) + "\n</body>")
    return content.encode("utf-8")


def extension(files):
    manifest = json.loads((HERE / "manifest.json").read_bytes())
    if manifest["permissions"] != ["activeTab"] or set(manifest) != {
        "manifest_version", "name", "description", "version", "permissions", "action", "icons",
        "content_security_policy",
    }:
        raise ValueError("Check extension permissions")
    files = dict(files)
    for name in ("manifest.json", *manifest["icons"].values()):
        files[name] = (HERE / name).read_bytes()
    for path in NOTICES:
        files["licenses/" + Path(path).name] = (ROOT / path).read_bytes()
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name, blob in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, blob)
    return output.getvalue()


def build():
    files = {path: (DOCS / path).read_bytes() for path in INPUTS}
    core = hashlib.sha256(files["catalog.json"]).hexdigest()
    metal = json.loads(gzip.decompress(files["apple-metal.json.gz"]))
    if core != metal["catalog_sha256"] or files["quick/loyal.js"] != loyal.render().encode("utf-8"):
        raise ValueError("Memory plans differ from their sources")
    return {"gguf-quick.html": offline(files), "gguf-quick-chromium.zip": extension(files)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name, data in build().items():
        (args.out / name).write_bytes(data)
        print(hashlib.sha256(data).hexdigest(), name)
