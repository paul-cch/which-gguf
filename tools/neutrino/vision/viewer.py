"""Verify the stored image requests and rebuild the gallery or an offline HTML copy."""

import argparse
import base64
import hashlib
import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DOCS = ROOT / "docs"
WEB = DOCS / "neutrino-cpu/vision"
REPORT = ROOT / "data/neutrino-2/vision.json"
HOME = "https://paul-cch.github.io/which-gguf/"
sys.path.insert(0, str(HERE))
import image


def check(condition, message):
    if not condition:
        raise ValueError(message)


def uri(path, mime):
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def source():
    data = json.loads(REPORT.read_bytes())
    spec = json.loads(image.fixture("cases.json"))
    out = image.report_header(2)
    for name in set(out) - {"results"}:
        check(out[name] == data[name], "Check report " + name)
    check(data["image_count"] == 16 and len(data["results"]) == 20, "Incomplete report")
    correct = 0
    alts = []
    for task, row in zip(image.cases(), data["results"], strict=True):
        name, prompt, picture, expected = task
        check(name == row["case"], "Unexpected case order")
        payload = image.payload(prompt, picture, 12)
        body = json.dumps(payload, separators=(",", ":")).encode()
        check(hashlib.sha256(body).hexdigest() == row["request_sha256"], f"Check request {name}")
        check(row["cached_tokens"] == 0, "A case used cached tokens")
        check(0 < row["output_tokens"] <= 12, "Invalid reply length")
        check(row["finish"] in ("stop", "length"), "Unexpected finish reason")
        if expected is not None:
            match = row["answer"].strip().casefold() == expected
            check(row["expected"] == expected and row["match"] == match, f"Check answer {name}")
            correct += match
            group = spec["images"][int(name) - 1]["task"]
            alts.append(
                {
                    "color": f"A {expected} square on white",
                    "shape": f"A black {expected} on white",
                    "digits": f"The digits {' '.join(expected)} in bold black type",
                    "bars": f"Four bars in blue, green, red and yellow. The {expected} bar is tallest.",
                }[group]
            )
        else:
            check(
                "match" not in row and "expected" not in row, "Text-only replies must be separate"
            )
        out["results"].append({k: v for k, v in row.items() if k != "request_sha256"})
    check(correct == data["correct"], "Wrong total")
    for group in range(4):
        rows = out["results"][4 * group : 4 * (group + 1)]
        check(len({r["input_tokens"] for r in rows}) == 1, "Prompt length changed within group")
        check(rows[0]["input_tokens"] > out["results"][16 + group]["input_tokens"], "Check images")
    out.update(prompts=spec["prompts"], alt=alts, correct=correct, image_count=16)
    out["inline"] = [uri(WEB / "cases" / row["file"], "image/png") for row in spec["images"]]
    return (
        "globalThis.N2Examples = " + json.dumps(out, sort_keys=True).replace("<", "\\u003c") + ";\n"
    )


def csp(value):
    encoded = base64.b64encode(hashlib.sha256(value.encode()).digest()).decode("ascii")
    return f"'sha256-{encoded}'"


def standalone():
    page = (WEB / "index.html").read_text(encoding="utf-8")
    page = page.replace('href="../../index.html"', f'href="{HOME}"')
    page = page.replace('href="../index.html"', f'href="{HOME}neutrino-cpu/"')
    page = re.sub(r'  <meta (?:property="og:|name="twitter:).*?\n', "", page)
    page = re.sub(r'<a id="offline"[^>]+>.*?</a>', "<span>Offline copy</span>", page)
    page = page.replace("../../icon.svg", uri(DOCS / "icon.svg", "image/svg+xml"))
    style = (WEB / "style.css").read_text(encoding="utf-8")
    for font in ["inter", "plex"]:
        src = f"fonts/{font}.woff2"
        style = style.replace("../../" + src, uri(DOCS / src, "font/woff2"))
    page = page.replace('<link rel="stylesheet" href="style.css">', f"<style>{style}</style>")
    code = source() + (WEB / "vision.js").read_text(encoding="utf-8")
    check("</script" not in code.lower(), "Unsafe script terminator")
    page = re.sub(r'  <script defer src="(?:vision|examples)\.js"></script>\n', "", page)
    page = page.replace("script-src 'self'", "script-src " + csp(code))
    page = page.replace("style-src 'self'", "style-src " + csp(style))
    page = page.replace("font-src 'self'", "font-src data:")
    notices = [ROOT / "LICENSE", *sorted((DOCS / "fonts").glob("*.txt"))]
    text = "\n\n".join(p.read_text(encoding="utf-8") for p in notices)
    licenses = '<details class="wrap licenses"><summary>Code and font licenses</summary><pre>'
    page = page.replace("</main>", licenses + html.escape(text) + "</pre></details>\n</main>")
    page = page.replace("</body>", f"<script>{code}</script>\n</body>")
    check(not re.search(r'\s(?:href|src)="(?!data:|#|https://)', page), "Check offline asset links")
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", type=Path, help="New HTML file with images, data, fonts and code"
    )
    parser.add_argument("--write", action="store_true", help="Update the generated examples.js")
    args = parser.parse_args()
    target = WEB / "examples.js"
    js = source().encode()
    if args.write:
        target.write_bytes(js)
    check(target.read_bytes() == js, "Published examples differ from the recorded answers")
    if args.offline:
        with args.offline.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(standalone())
    print("Verified 16 images, four controls, 20 request hashes and the gallery data.")


if __name__ == "__main__":
    main()
