"""Build the standalone three-code viewer and verify all bundled inputs."""

import argparse
import base64
import io
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pack_local
import retrieval

r = HERE.parents[2]
u = r / "docs/recall"
root = "https://paul-cch.github.io/which-gguf/"
release = "https://github.com/paul-cch/which-gguf/releases/download/three-codes-v1.0.0"


def inline(body):
    def uri(path, mime):
        return f"data:{mime};base64," + base64.b64encode(
            (r / "docs" / path).read_bytes()
        ).decode("ascii")

    css = (u / "recall.css").read_text()
    for f in ("inter", "plex"):
        name = "fonts/" + f + ".woff2"
        css = css.replace("../" + name, uri(name, "font/woff2"))
    doc = (
        body.replace('<html lang="en">', '<html lang="en" data-offline>')
        .replace("../icon.svg", uri("icon.svg", "image/svg+xml"))
        .replace(
            '<link rel="stylesheet" href="recall.css">', "<style>" + css + "</style>"
        )
    )
    scripts = ""
    for script in ("register.js", "trial.js", "counts.js"):
        code = (u / script).read_text()
        assert "</script" not in code
        doc = doc.replace(f'<script defer src="{script}"></script>', "")
        scripts += "<script>\n" + code + "\n</script>\n"
    doc = doc.replace("</body>", scripts + "</body>").replace(
        'href="../', 'href="' + root
    )
    doc = doc.replace(f'href="{release}/puli-', 'href="puli-').replace(
        f'href="{release}/three-codes.pyz"', 'href="three-codes.pyz"'
    )
    doc = doc.replace(
        f'<a class="button" id="offline" href="{release}/three-codes.zip">Download the offline kit</a>',
        f'<a class="button" id="offline" href="{root}recall/">Open online ↗</a>',
    )
    assert (
        'src="../' not in doc
        and 'src="http' not in doc
        and "<script defer" not in doc
        and "url('../" not in doc
    )
    return doc


def kit(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as dest:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo("three-codes/" + name)
            info.external_attr = 0o100644 << 16
            dest.writestr(
                info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=7
            )
    with zipfile.ZipFile(io.BytesIO(out.getvalue())) as zf:
        assert zf.testzip() is None and len(zf.namelist()) == len(files)
        for k, v in files.items():
            assert zf.read("three-codes/" + k) == v
    return out.getvalue()


def build():
    report = retrieval.check(json.loads((HERE / "retrieval.json").read_bytes()))
    files = {f"puli-{n}.txt": raw for n, raw in retrieval.prompts().items()}
    files["index.html"] = inline((u / "index.html").read_text()).encode()
    files["three-codes.pyz"] = pack_local.pack()
    files["LICENSE.txt"] = (r / "LICENSE").read_bytes()
    for name in ["INTER-LICENSE.txt", "PLEX-LICENSE.txt"]:
        files[name] = (r / "docs/fonts" / name).read_bytes()
    for name in ["retrieval.csv", "retrieval.json", "counts.csv"]:
        data = (u / name).read_bytes()
        retrieval.require(data == (HERE / name).read_bytes(), f"Different {name}")
        files[name] = data
    retrieval.require(
        files["retrieval.csv"] == retrieval.to_csv(report), "Updated score data"
    )
    return kit(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    target = parser.parse_args().out
    data = build()
    with target.open("xb") as f:
        f.write(data)
    print(retrieval.sha(data), target.name)
