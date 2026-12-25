"""Rebuild the offline browser tool or restore the public MCT1 traces from a checkout."""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DOCS = ROOT / "docs"
PAGE = DOCS / "moe/replay"
TOOLS = ROOT / "tools/moe/replay"
ENGINE = "6f1a1e9378ae8d4d59d75d26f577df789bb53f7c73cb31077ee864a3b4e2d487"
LICENSE = "9f913d9d6d80cb9d9d83354836d7ccfeff5d2ddcec35cd69c0175e58ded51b5a"
SITE = "https://paul-cch.github.io/which-gguf/"
sys.path.insert(0, str(HERE))
from make_trace import SPECS, combine, inspect, require, sha


def b64(b):
    return base64.b64encode(b).decode("ascii")


def dec(s):
    return base64.b64decode(s, validate=True)


def granite(raw, count):
    """The measured trace has a variable number of tokens in each lookup."""
    header = raw[:272]
    require(
        header[:4] == b"MCT1" and struct.unpack_from("<3I", header, 4) == (24, 8, 2),
        "Wrong Granite trace header",
    )
    saved = bytearray()
    at = 272
    require(count in (768, 2304), "Unexpected number of records")
    for i in range(count):
        layer, top, n = struct.unpack_from("<3I", raw, at)
        require(
            layer == i % 24 and top == 8 and n == (240 if i < 23 else 8),
            "Unexpected Granite lookup",
        )
        ids = struct.unpack_from(f"<{n}I", raw, at + 12)
        require(max(ids) < 32, "Bad Granite selection")
        saved.extend((layer, n // 8, *ids))
        at += 12 + 4 * n
    require(at == len(raw), "Wrong Granite trace size")
    return header, bytes(saved), []


def pack(item, raw):
    require(
        sha(raw) == item["sha256"] and len(raw) == item["bytes"],
        "Check the trace against the pinned file",
    )
    if item["id"] in ("granite", "granite-half"):
        header, ids, order = granite(raw, item["records"])
    else:
        layout = "inkling" if item["inkling"] else "qwen4"
        pos = 400 if item["inkling"] else 416
        header = raw[:pos]
        order = SPECS[layout][2]
        require(
            combine(header, raw[pos:], layout, 256) == raw,
            "Bad CPU trace header or records",
        )
        ids = inspect(raw[pos:], layout, 256)
    return dict(item, header=b64(header), ids=b64(ids), order=order)


def expand(sample):
    data = bytearray(dec(sample["header"]))
    order = sample["order"]
    ids = dec(sample["ids"])
    cursor = 0
    for i in range(sample["records"]):
        if order:
            layer = order[i % len(order)]
            n = 8
        else:
            layer = ids[cursor]
            n = 8 * ids[cursor + 1]
            cursor += 2
        data.extend(struct.pack(f"<{n + 3}I", layer, 8, n, *ids[cursor : cursor + n]))
        cursor += n
    require(
        cursor == len(ids)
        and len(data) == sample["bytes"]
        and sha(data) == sample["sha256"],
        "Changed example",
    )
    return bytes(data)


def encode(manifest, inputs):
    binary = (PAGE / "engine.wasm").read_bytes()
    require(sha(binary) == ENGINE, "Different engine")
    samples = []
    for item in manifest["examples"]:
        key = item["id"]
        require(re.fullmatch(r"[a-z0-9-]+", key), "Invalid identifier")
        sample = pack(item, inputs[key])
        require(expand(sample) == inputs[key], "Packing changed the trace")
        samples.append(sample)
    obj = {
        "wasm": b64(binary),
        "log": manifest["runs"][0]["observed"],
        "samples": samples,
    }
    js = json.dumps(
        obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    return (
        "const CACHE_EXAMPLES="
        + js
        + ";\n"
        + "if(typeof module!=='undefined') module.exports=CACHE_EXAMPLES;\n"
    ).encode()


def read():
    raw = (PAGE / "samples.js").read_bytes()
    body = (
        raw.split(b"\n", 1)[0].removeprefix(b"const CACHE_EXAMPLES=").removesuffix(b";")
    )
    obj = json.loads(body)
    return {entry["id"]: expand(entry) for entry in obj["samples"]}


def uri(path, mime):
    return "data:" + mime + ";base64," + b64(path.read_bytes())


def pin(text):
    return "'sha256-" + b64(hashlib.sha256(text.encode()).digest()) + "'"


def cli():
    """Package the same three CommonJS dependencies without an installer."""
    source = (HERE / "replay.cjs").read_text(encoding="utf-8")
    for filename in ("core.js", "worker.js", "samples.js"):
        token = f"require('../../../docs/moe/replay/{filename}')"
        require(source.count(token) == 1, "Changed CLI imports")
        module = (PAGE / filename).read_text(encoding="utf-8")
        source = source.replace(
            token,
            "(() => {\nconst module = {exports:{}};\n"
            + module
            + "\nreturn module.exports;\n})()",
        )
    notices = DOCS / "kv-lab/engine-licenses.txt"
    require(sha(notices.read_bytes()) == LICENSE, "Check engine notices")
    for path in (ROOT / "LICENSE", notices):
        for line in path.read_text(encoding="utf-8").splitlines():
            source += "// " + line + "\n"
    return source.encode()


def offline():
    template = (PAGE / "index.html").read_text(encoding="utf-8")
    text = template.replace('<html lang="en">', '<html lang="en" data-offline>')
    text = text.replace("../../icon.svg", uri(DOCS / "icon.svg", "image/svg+xml"))
    text = text.replace('href="../../index.html"', 'href="' + SITE + '"').replace(
        'href="../index.html"', 'href="' + SITE + 'moe/"'
    )
    css = (PAGE / "style.css").read_text(encoding="utf-8")
    license_path = DOCS / "kv-lab/engine-licenses.txt"
    require(sha(license_path.read_bytes()) == LICENSE, "Check engine notices")
    notices = [
        (ROOT / "LICENSE").read_text(encoding="utf-8"),
        license_path.read_text(encoding="utf-8"),
    ]
    for font in ["inter", "plex"]:
        css = css.replace(
            f"../../fonts/{font}.woff2",
            uri(DOCS / "fonts" / (font + ".woff2"), "font/woff2"),
        )
        notices.append(
            (DOCS / "fonts" / (font.upper() + "-LICENSE.txt")).read_text(
                encoding="utf-8"
            )
        )
    text = text.replace(
        'href="../../kv-lab/engine-licenses.txt" id="licenses"', 'href="#notices"'
    )
    text = text.replace(
        "</footer>",
        '</footer><details class="wrap" id="notices"><summary>Engine and font notices</summary><pre tabindex="0">'
        + html.escape("\n\n".join(notices))
        + "</pre></details>",
    )
    text = text.replace(
        '<link rel="stylesheet" href="style.css">', f"<style>{css}</style>"
    )
    scripts = re.findall(r'<script defer src="([\w-]+\.js)"></script>', text)
    require(
        scripts == ["core.js", "log.js", "samples.js", "worker.js", "app.js"],
        "Check script order",
    )
    js = "\n".join((PAGE / name).read_text(encoding="utf-8") for name in scripts)
    require("</script" not in js.lower(), "Unexpected terminator")
    text = re.sub(r'\s*<script defer src="[\w-]+\.js"></script>', "", text)
    text = text.replace("</body>", f"<script>{js}</script>\n</body>")
    policy = (
        f"default-src 'none'; script-src {pin(js)} 'wasm-unsafe-eval'; style-src {pin(css)}; "
        "img-src data:; font-src data:; worker-src blob:; connect-src 'none'; base-uri 'none'; form-action 'none'"
    )
    text = re.sub(
        '(?<=http-equiv="Content-Security-Policy" content=")[^"]+', policy, text
    )
    require(
        policy in text
        and 'src="../' not in text
        and 'href="../' not in text
        and "../../fonts/" not in css,
        "External resource",
    )
    return text.encode()


def write(path, data):
    with path.open("xb") as f:
        f.write(data)
    print(path.name, len(data), sha(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cli", type=Path, help="Write a self-contained Node.js program"
    )
    parser.add_argument("--offline", type=Path, help="Write a self-contained HTML file")
    parser.add_argument(
        "--extract", type=Path, help="Write the bundled MCT1 traces to a new directory"
    )
    parser.add_argument(
        "--from-traces",
        type=Path,
        help="Verify the example bundle against original MCT1 files",
    )
    args = parser.parse_args()
    info = json.loads((TOOLS / "measurements.json").read_bytes())
    inputs = (
        {
            s["id"]: (args.from_traces / (s["id"] + ".mct")).read_bytes()
            for s in info["examples"]
        }
        if args.from_traces
        else read()
    )
    data = encode(info, inputs)
    require(data == (PAGE / "samples.js").read_bytes(), "Examples differ")
    print(len(inputs), "verified traces")
    if args.extract:
        args.extract.mkdir()
        for key, raw in inputs.items():
            write(args.extract / (key + ".mct"), raw)
    if args.cli:
        write(args.cli, cli())
    if args.offline:
        write(args.offline, offline())


if __name__ == "__main__":
    main()
