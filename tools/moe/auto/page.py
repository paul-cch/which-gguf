"""Build the example picker and the single-file offline reader from recorded runs."""

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import re
import sys
import tarfile
from pathlib import Path
from urllib.parse import urljoin

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DOCS = ROOT / "docs"
PAGE = DOCS / "moe/auto"
DATA = ROOT / "data/moe-auto"
SITE = "https://paul-cch.github.io/which-gguf/moe/auto/"
sys.path.insert(0, str(ROOT))
import which_gguf_device as planner


def check(ok, message):
    if not ok:
        raise ValueError(message)


def b64(data):
    return base64.b64encode(data).decode("ascii")


def uri(path, mime):
    return "data:" + mime + ";base64," + b64(path.read_bytes())


def pin(text):
    return "'sha256-" + b64(hashlib.sha256(text.encode()).digest()) + "'"


def builds():
    with (ROOT / "data/moe-builds.csv").open(newline="", encoding="utf-8") as f:
        selected = {(r["repo"], r["quant"]) for r in csv.DictReader(f)}
    raw = planner.verify((ROOT / "data" / planner.PACK).read_bytes())
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as f:
        first = f.next()
        check(
            first and first.isfile() and first.name == "manifest.json", "Wrong archive"
        )
        records = json.load(f.extractfile(first))["builds"]
    out = sorted(
        [r["repo"], r["quant"], r["limit"], r["architecture"]]
        for r in records
        if (r["repo"], r["quant"]) in selected
    )
    check(len(out) == len(selected) == 614, "Build index changed")
    with (DATA / "plans.csv").open(newline="", encoding="utf-8") as f:
        rows = {r["build"]: r for r in csv.DictReader(f)}
    check(
        len(rows) == 614
        and sum(r["changed_bytes"] == "1" for r in rows.values()) == 73,
        "Rounding study changed",
    )
    for row in out:
        r = rows[row[0] + ":" + row[1]]
        check(r["architecture"] == row[3], "Wrong architecture")
        row.extend(
            int(r[k]) if r[k] else None
            for k in (
                "request_bytes",
                "after_device_context_bytes",
                "rounded_device_context_bytes",
            )
        )
    return out


def samples():
    hardware = json.loads((DATA / "field-reports.json").read_bytes())
    check(len({h["id"] for h in hardware}) == len(hardware) == 8, "Missing source")
    for h in hardware:
        check(
            re.fullmatch(
                r"https://huggingface\.co/unsloth/[\w.-]+/discussions/\d+#[0-9a-f]{24}",
                h["source"],
            ),
            "Check report URL",
        )
    examples = {
        k: (DATA / (k + ".json")).read_text(encoding="utf-8")
        for k in ("inkling", "unplaced", "qwen", "nemo")
    }
    examples["fixture"] = (DATA / "fixture.jsonl").read_text(encoding="utf-8")
    bundle = json.dumps(
        {"builds": builds(), "examples": examples, "hardware": hardware},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    check(
        not re.search(
            r"(?i)</script|/tmp/|/(?:home|Users)/|hf_[a-z0-9]{20,}|Bearer ", bundle
        ),
        "Unexpected input",
    )
    return (
        "// Generated with tools/moe/auto/page.py\nconst ExpertSamples = "
        + bundle
        + ";\n"
        "if (typeof module !== 'undefined') module.exports=ExpertSamples;\n"
    )


def offline():
    template = (PAGE / "index.html").read_text(encoding="utf-8")
    text = template.replace("../../icon.svg", uri(DOCS / "icon.svg", "image/svg+xml"))
    text = re.sub(
        r'href="(\.\./[^"]*)"', lambda m: 'href="' + urljoin(SITE, m[1]) + '"', text
    )
    css = (PAGE / "style.css").read_text(encoding="utf-8")
    notices = [
        (ROOT / "LICENSE").read_text(encoding="utf-8"),
        (ROOT / "data/LICENSE.md").read_text(encoding="utf-8"),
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
    text = re.sub(
        r'<a id="offline" href="[^"]+">Use offline</a>',
        '<a href="#notices">Licenses</a>',
        text,
    )
    text = text.replace(
        "</footer>",
        '</footer><details class="wrap" id="notices"><summary>Licenses and notices</summary><pre tabindex="0">'
        + html.escape("\n\n".join(notices))
        + "</pre></details>",
    )
    text = text.replace(
        '<link rel="stylesheet" href="style.css">', f"<style>{css}</style>"
    )
    files = re.findall(r'<script defer src="([^"]+)"></script>', text)
    check(
        files == ["../../device/report.js", "reader.js", "samples.js", "app.js"],
        "Check scripts",
    )
    js = "\n".join((PAGE / name).read_text(encoding="utf-8") for name in files)
    check("</script" not in js.lower(), "Unexpected terminator")
    text = re.sub(r'\s*<script defer src="[^"]+"></script>', "", text)
    text = text.replace("</body>", f"<script>{js}</script>\n</body>")
    policy = (
        f"default-src 'none'; script-src {pin(js)}; style-src {pin(css)}; "
        "img-src data:; font-src data:; connect-src 'none'; base-uri 'none'; form-action 'none'"
    )
    text = re.sub(
        '(?<=http-equiv="Content-Security-Policy" content=")[^"]+', policy, text
    )
    check(
        policy in text
        and 'src="../' not in text
        and 'href="../' not in text
        and "../../fonts/" not in css,
        "Offline page still needs external files",
    )
    return text.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="update generated samples.js"
    )
    parser.add_argument("--offline", type=Path)
    args = parser.parse_args()
    expected = samples().encode()
    file = PAGE / "samples.js"
    if args.write:
        file.write_bytes(expected)
    check(file.read_bytes() == expected, "Regenerate samples.js with --write")
    if args.offline:
        payload = offline()
        with args.offline.open("xb") as f:
            f.write(payload)
        print(len(payload), hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
