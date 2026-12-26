"""Build the KV Choices examples and an optional single-file offline reader."""

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOCS = ROOT / "docs"
PAGE = DOCS / "kv-choices"
DATA = ROOT / "data"
REVISION = "cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4"
RESEARCH = "0fc5a157c4983865f92c119c5f13ada35e3f55659c461d2e1714232a5419b79a"
MIXED_SCORER = "0b3072838501f07bbcda12d3070d14c6df9189ce131bf15b9914fa3455c08586"
NAMES = {
    "unsloth/SmolLM2-135M-Instruct-GGUF": ("smol-135", "SmolLM2 135M"),
    "unsloth/gemma-3-270m-it-GGUF": ("gemma-270", "Gemma 3 270M"),
    "Qwen/Qwen2.5-0.5B-Instruct-GGUF": ("qwen25-05", "Qwen2.5 0.5B"),
    "unsloth/Qwen3-0.6B-GGUF": ("qwen3-06", "Qwen3 0.6B"),
    "unsloth/Qwen3.5-0.8B-GGUF": ("qwen35-08", "Qwen3.5 0.8B"),
    "unsloth/gemma-3-1b-it-GGUF": ("gemma-1", "Gemma 3 1B"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def research():
    """Reshape the published four-thread study. Preserve its paired rows verbatim."""
    path = DATA / "winogrande-cache.json"
    require(sha(path) == RESEARCH, "Check the Qwen4 source report")
    raw = read(path)
    manifest = HERE / "large_inputs.json"
    require(sha(manifest) == raw["manifest_sha256"], "Wrong large model manifest")
    model = read(manifest)["models"]["qwen4"]
    results = raw["results"]
    require(len(results) == 19 and not raw["omitted"], "Incomplete Qwen4 run")
    require(all(t["status"] == "ok" and t["exit"] == 0 for t in results), "Failed pass")
    counts = {"items": 1267, "decoded": 53111, "scored": 14200, "longest": 37}
    for row in raw["overall"][:3]:
        runs = [
            t for t in results if t["cache"] == row["cache"] and t["sequences"] == 8
        ]
        require(sorted(t["block"] for t in runs) == list(range(6)), "Missing group")
        for field, value in counts.items():
            combine = max if field == "longest" else sum
            require(combine(t[field] for t in runs) == value, "Token count mismatch")
    # wino.check_log verifies the vocabulary on every pass of this pinned build.
    report = {
        k: raw[k]
        for k in (
            "schema",
            "threads",
            "binary_sha256",
            "input_sha256",
            "overall",
            "blocks",
            "serial_f16",
        )
    }
    report.update(
        mode="full",
        runtime_revision=REVISION,
        counts=dict(vocabulary=248320, **counts),
        model_sha256=[f["sha256"] for f in model["files"]],
    )
    return {
        "id": "qwen4",
        "name": "Qwen4 35B A3B",
        "quant": model["quant"],
        "repo": model["repo_id"],
        "revision": model["revision"],
        "report": report,
        "file": path.name,
        "digest": sha(path),
    }


def samples():
    result = [research()]
    spec = read(HERE / "choices-models.json")
    files = set((DATA / "kv-choices").glob("*.json"))
    glimmer = read(HERE / "large_inputs.json")["models"]["glimmer"]
    glimmer_path = DATA / "kv-choices/glimmer.json"
    files.remove(glimmer_path)
    glimmer_report = read(glimmer_path)
    require(
        glimmer_report["schema"] == 1
        and glimmer_report["mode"] == "full"
        and glimmer_report["threads"] == 4
        and glimmer_report["counts"]["items"] == 1267
        and glimmer_report["model_sha256"] == [x["sha256"] for x in glimmer["files"]],
        "Check the Glimmer weight and run",
    )
    result.append(
        dict(
            id="glimmer",
            name="Muse Glimmer 1.5 30B",
            quant=glimmer["quant"],
            repo=glimmer["repo_id"],
            revision=glimmer["revision"],
            file="kv-choices/glimmer.json",
            digest=sha(glimmer_path),
            report=glimmer_report,
        )
    )
    for repo, (key, name) in NAMES.items():
        for quant in ("Q4_K_M", "Q3_K_M"):
            (model,) = [
                m for m in spec["models"] if m["repo"] == repo and m["quant"] == quant
            ]
            slug = f"{key}-{quant[:2].lower()}"
            path = DATA / "kv-choices" / (slug + ".json")
            require(path in files, f"Missing report for {slug}")
            files.remove(path)
            report = read(path)
            require(
                report["schema"] == 1
                and report["model_sha256"] == [model["sha256"]]
                and report["counts"] == model["counts"]
                and report["threads"] == spec["threads"]
                and report["mode"] == "full",
                "Report and model do not match",
            )
            result.append(
                {
                    "id": slug,
                    "name": name,
                    "quant": quant,
                    "repo": repo,
                    "revision": model["revision"],
                    "report": report,
                    "file": path.relative_to(DATA).as_posix(),
                    "digest": sha(path),
                }
            )
    # Each mixed report has its own F16 pass on exactly the same weight file.
    # Group totals are useful controls, but cannot prove identical choices.
    for original in tuple(result):
        slug = "mixed-" + original["id"]
        path = DATA / "kv-choices" / (slug + ".json")
        require(path in files, f"Missing mixed report for {slug}")
        files.remove(path)
        doc = read(path)
        prior = original["report"]
        require(
            doc["schema"] == 2
            and doc["mode"] == "full"
            and doc["model_sha256"] == prior["model_sha256"]
            and doc["counts"] == prior["counts"]
            and doc["threads"] == prior["threads"],
            f"Different run settings for {slug}",
        )
        result.append(
            dict(
                original,
                id=slug,
                report=doc,
                file=path.relative_to(DATA).as_posix(),
                digest=sha(path),
            )
        )
    mixed = DATA / "kv-choices/quick-mixed.json"
    files.remove(mixed)
    (quick,) = files
    require(
        quick.name == "quick.json" and read(quick)["mode"] == "quick",
        "Unexpected input file",
    )
    (smol,) = [entry for entry in result if entry["id"] == "smol-135-q4"]
    require(
        read(quick)["model_sha256"] == smol["report"]["model_sha256"],
        "Wrong quick example",
    )
    result.append(
        dict(
            smol,
            id="quick",
            report=read(quick),
            file="kv-choices/quick.json",
            digest=sha(quick),
        )
    )
    report = read(mixed)
    require(
        report["mode"] == "quick"
        and report["schema"] == 2
        and report["model_sha256"] == read(quick)["model_sha256"]
        and report["counts"] == read(quick)["counts"],
        "Wrong mixed setup check",
    )
    result.append(
        dict(
            smol,
            id="quick-mixed",
            report=report,
            file="kv-choices/quick-mixed.json",
            digest=sha(mixed),
        )
    )
    for sample in result:
        report = sample["report"]
        scorer = MIXED_SCORER if report["schema"] == 2 else spec["scorer_sha256"]
        require(
            report["binary_sha256"] == scorer
            and report["runtime_revision"] == REVISION
            and report["input_sha256"] == spec["inputs"],
            "Changed runtime, scorer or input",
        )
        require(re.fullmatch(r"[a-z0-9-]+", sample["id"]), "Bad sample identifier")
    return result


def table(examples):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "id",
            "mode",
            "repo",
            "revision",
            "weight",
            "threads",
            "cache",
            "reference",
            "items",
            "correct",
            "ref_correct",
            "changed",
            "gained",
            "lost",
            "both_correct",
            "both_wrong",
            "ties",
            "serial_f16_changed_of_24",
            "report_sha256",
            "kv_mib",
            "reference_kv_mib",
        ]
    )
    for example in examples:
        report = example["report"]
        rows = report["overall"]
        for i, row in enumerate(rows[1:], 1):
            ref = rows[1 if i == 3 else 0]
            kept = row["correct"] - len(row["gained"])
            wrong = row["items"] - row["changed"] - kept
            buffers = report.get("kv_mib", {})
            writer.writerow(
                [
                    example["id"],
                    report["mode"],
                    example["repo"],
                    example["revision"],
                    example["quant"],
                    report["threads"],
                    row["cache"],
                    row["reference"],
                    row["items"],
                    row["correct"],
                    ref["correct"],
                    row["changed"],
                    len(row["gained"]),
                    len(row["lost"]),
                    kept,
                    wrong,
                    len(row["ties"]),
                    report.get("serial_f16", {}).get("changed", ""),
                    example["digest"],
                    *[
                        round(sum(buffers[k]), 2) if k in buffers else ""
                        for k in (row["cache"], row["reference"])
                    ],
                ]
            )
    return out.getvalue()


def data_uri(path, mime):
    body = base64.b64encode(path.read_bytes()).decode()
    return f"data:{mime};base64,{body}"


def inline_hash(text):
    digest = hashlib.sha256(text.encode()).digest()
    return "'sha256-" + base64.b64encode(digest).decode() + "'"


def offline():
    template = (PAGE / "index.html").read_text(encoding="utf-8")
    page = template.replace('<html lang="en">', '<html lang="en" data-offline>')
    page = page.replace("../icon.svg", data_uri(DOCS / "icon.svg", "image/svg+xml"))
    css = (PAGE / "style.css").read_text(encoding="utf-8")
    licenses = []
    for font in ["inter", "plex"]:
        src = f"../fonts/{font}.woff2"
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
    scripts = re.findall(r'<script defer src="([\w-]+\.js)"></script>', page)
    require(
        scripts == ["reader.js", "questions.js", "samples.js", "view.js"],
        "Check script order",
    )
    js = "\n".join((PAGE / name).read_text(encoding="utf-8") for name in scripts)
    require("</script" not in js.lower(), "Unexpected script terminator")
    page = re.sub(r'\s*<script defer src="[\w-]+\.js"></script>', "", page)
    page = page.replace("</body>", f"<script>{js}</script>\n</body>")
    policy = (
        f"default-src 'none'; script-src {inline_hash(js)}; style-src {inline_hash(css)}; "
        "img-src data:; font-src data:; connect-src 'none'; base-uri 'none'; form-action 'none'"
    )
    page = re.sub(
        '(?<=http-equiv="Content-Security-Policy" content=")[^"]+', policy, page
    )
    page = page.replace(
        'href="summary.csv"',
        'href="' + data_uri(PAGE / "summary.csv", "text/csv") + '"',
    )
    require(
        policy in page and 'src="../' not in page and 'href="../' not in page,
        "External resource",
    )
    return page.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="regenerate samples.js and summary.csv"
    )
    parser.add_argument(
        "--offline", type=Path, help="write a new self-contained HTML file"
    )
    args = parser.parse_args()
    examples = samples()
    compact = json.dumps(
        examples, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    )
    outputs = {
        "samples.js": "const ChoiceSamples = "
        + compact.replace("<", "\\u003c")
        + ";\n",
        "summary.csv": table(examples),
    }
    for name, text in outputs.items():
        path = PAGE / name
        if args.write:
            path.write_bytes(text.encode())
        require(path.read_bytes() == text.encode(), "Stale file " + name)
    if args.offline:
        payload = offline()
        with args.offline.open("xb") as target:
            target.write(payload)
    full = sum(e["report"]["mode"] == "full" for e in examples)
    print(f"{full} complete runs and {len(examples) - full} quick checks")


if __name__ == "__main__":
    main()
