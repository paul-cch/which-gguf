"""Verify the checked-in CPU measurements and build an offline llama-server slot planner."""

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOCS = ROOT / "docs"
WEB = DOCS / "context-length/slots"
DATA = ROOT / "data/server-slots"
SITE = "https://paul-cch.github.io/which-gguf/"
sys.path.insert(0, str(HERE))

import check_slots
import four_prompts as four
import probe_slots

check = check_slots.check


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def batches(setup):
    file = DATA / "four-prompts.json"
    rec = read(file)
    check(rec["build"] == setup["build"] and rec["commit"] == probe_slots.BUILD)
    check(rec["server_sha256"] == setup["runtime"]["llama-server"])
    check(rec["model_sha256"] == four.MODEL and rec["token_ids"] == four.TOKEN_IDS)
    check(
        rec["sources"]
        == {name: sha(HERE / name) for name in ("probe_slots.py", "four_prompts.py")}
    )
    check(sha(file) == setup["four_prompts"]["sha256"])
    check(setup["four_prompts"]["matching_runs"] == 2)
    rows = []
    measurements = rec["runs"]
    check(len(measurements) == 16)
    for workload, sizes in four.INPUTS.items():
        modes = []
        for mode, flags in four.MODES.items():
            n = len(rows) * 4 + len(modes)
            x = measurements[n]
            check(x["mode"] == mode and x["workload"] == workload)
            check(x["args"] == probe_slots.flags(flags) + ["--metrics"])
            check(x["inputs"] == sizes and x["reply"] == 16)
            check(x["unified"] == (mode != "separate"))
            window = 256 if mode in ("capped", "separate") else 1024
            check(window == x["slot"])
            metrics = x["metrics"]
            check(
                len(x["paused"]) == metrics["kv_preemptions_total"] == len(x["resumed"])
            )
            check(
                sum(y["tokens"] for y in x["paused"])
                == metrics["kv_preempted_tokens_total"]
            )
            check(
                x["resumed"]
                == [{"tokens": y["tokens"], "slot": y["slot"]} for y in x["paused"]]
            )
            check(all(y["busy"] == 4 for y in x["paused"]))
            status = x["status"]
            output = None
            if max(sizes) >= window:
                check(status == 400 and x["refused_input"] == max(sizes))
                check(x["error"] == "exceed_context_size_error")
            else:
                check(status == 200 and len(x["responses"]) == 4)
                check(sorted(r["id_slot"] for r in x["responses"]) == list(range(4)))
                outputs = set()
                for i, row in enumerate(x["responses"]):
                    check(row["tokens_evaluated"] == sizes[i] and row["index"] == i)
                    expected = min(16, window - sizes[i])
                    check(row["tokens_predicted"] == expected)
                    check(row["truncated"] == (sizes[i] + expected >= window))
                    outputs.add(expected)
                (output,) = outputs
            modes.append(
                {
                    "mode": mode,
                    "slot": window,
                    "code": status,
                    "output": output,
                    "pauses": metrics["kv_preemptions_total"],
                    "replayed": metrics["kv_preempted_tokens_total"],
                }
            )
        rows.append({"test": workload, "lengths": sizes, "modes": modes})
    return rows


def verify():
    setup = read(DATA / "setup.json")
    check(setup["build"] == 13638 and setup["revision"].startswith(probe_slots.BUILD))
    for file in ("probe_slots.py", "check_slots.py"):
        check(
            sha(HERE / file) == setup["sources"][file],
            "Source changed since measurement.",
        )
    for eg in setup["examples"]:
        check(check_slots.startup(eg["excerpt"]) == eg["log"])
        check(eg["api"] == dict(eg["log"], pool=None, unified=None, sequence=None))
    csv_text = io.StringIO(newline="")
    writer = csv.writer(csv_text, lineterminator="\n")
    fields = [
        "slots",
        "unified",
        "pool",
        "sequence",
        "train",
        "slot",
        "layers",
        "streams",
        "cells",
        "kv_mib",
        "state_mib",
        "props",
        "models",
    ]
    writer.writerow(
        ["model", "file_sha256", "setting", "flags", *fields, "slot_limits"]
    )
    items = []
    sizes = 0
    requests = []
    for model in setup["models"]:
        key, src = model["id"], model["model"]
        file = DATA / (key + ".json")
        check(sha(file) == model["report"])
        report = read(file)
        check(
            report["model_sha256"] == src["sha256"]
            and report["server_sha256"] == setup["runtime"]["llama-server"]
        )
        check(report["build"] == 13638 and report["commit"] == probe_slots.BUILD)
        check(probe_slots.FILES[src["sha256"]] == model["name"])
        cases = dict(probe_slots.CASES)
        if key == "smol-135":
            cases.update(probe_slots.SMALL)
        check([x["case"] for x in report["runs"]] == list(cases))
        rows = []
        for row in report["runs"]:
            case = cases[row["case"]]
            ctx, parallel, unified, cap = case
            check(row["args"] == probe_slots.flags(case))
            check(row["slot"] == row["models"] == row["props"])
            check(row["slot_sizes"] == [row["slot"]] * row["slots"])
            check(
                row["pool"]
                == row["sequence"] * row["streams"]
                == row["cells"] * row["streams"]
            )
            sizes += row["slots"]
            requests.extend(row["trials"])
            flags = " ".join(row["args"])
            # Put the program name first so spreadsheet readers see text.
            writer.writerow(
                [
                    model["name"],
                    src["sha256"],
                    row["case"],
                    "llama-server " + flags,
                    *[row[k] for k in fields],
                    "|".join(map(str, row["slot_sizes"])),
                ]
            )
            config = {
                "ctx": ctx,
                "slots": parallel or 4,
                "cap": cap or 0,
                "train": row["train"],
                "layout": "auto"
                if parallel is None
                else "shared"
                if unified
                else "split",
            }
            rows.append(
                {
                    "config": config,
                    "flags": flags,
                    "id": row["case"],
                    **{k: row[k] for k in fields[:6] + ["kv_mib", "state_mib"]},
                }
            )
        url = f"https://huggingface.co/{src['repo']}/blob/{src['revision']}/{quote(src['path'])}"
        items.append({"id": key, "name": model["name"], "rows": rows, "url": url})
    check(sum(len(item["rows"]) for item in items) == setup["checked"] == 48)
    check(sizes == setup["slots"] == 168 and len(requests) == setup["requests"] == 12)
    check(sum(x["status"] == 400 for x in requests) == 3)
    sample = {"models": items, "examples": setup["examples"], "batches": batches(setup)}
    body = json.dumps(sample, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "const SlotRuns = " + body.replace(
        "<", "\\u003c"
    ) + ";\n", csv_text.getvalue()


def replace(body, old, new):
    check(body.count(old) == 1, "Missing or duplicate reference " + old)
    return body.replace(old, new)


def embed(file, kind):
    return "data:" + kind + ";base64," + base64.b64encode(file.read_bytes()).decode()


def inline(html, name, content):
    digest = base64.b64encode(hashlib.sha256(content.encode()).digest()).decode()
    return replace(html, f"{name}-src 'self'", f"{name}-src 'sha256-{digest}'")


def offline():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    css = (WEB / "style.css").read_text(encoding="utf-8")
    for name in ("inter", "plex"):
        path = f"fonts/{name}.woff2"
        css = replace(css, "../../" + path, embed(DOCS / path, "font/woff2"))
    html = html.replace("../../icon.svg", embed(DOCS / "icon.svg", "image/svg+xml"))
    html = replace(
        html, '<link rel="stylesheet" href="style.css">', "<style>" + css + "</style>"
    )
    html = replace(html, "<body>", '<body data-offline="true">')
    parts = []
    for file in ("slots.js", "runs.js", "view.js"):
        html = replace(html, f'<script defer src="{file}"></script>', "")
        src = (WEB / file).read_text(encoding="utf-8")
        check("</script" not in src.lower(), "Unexpected script terminator.")
        parts.append(src)
    script = "\n" + "\n".join(parts) + "\n"
    html = replace(html, "</body>", "<script>" + script + "</script>\n</body>")
    html = inline(inline(html, "script", script), "style", css)
    for attr in ("img", "font"):
        html = replace(html, f"{attr}-src 'self' data:", f"{attr}-src data:")
    html = html.replace('href="../../', 'href="' + SITE)
    html = html.replace('href="../', 'href="' + SITE + "context-length/")
    check(
        not re.search(r'(?:href="\.\./|url\(\'\.\./)', html)
        and "connect-src 'none'" in html
    )
    licenses = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (
            ROOT / "LICENSE",
            DOCS / "fonts/INTER-LICENSE.txt",
            DOCS / "fonts/PLEX-LICENSE.txt",
        )
    )
    return html + "\n<!--\n" + licenses.replace("--", "- -") + "\n-->\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Update the bundled runs and CSV"
    )
    parser.add_argument("--offline", type=Path, help="Create a standalone HTML file")
    args = parser.parse_args()
    script, rows = verify()
    for path, text in [(WEB / "runs.js", script), (DATA / "server-slots.csv", rows)]:
        if args.write:
            path.write_bytes(text.encode())
        check(path.read_bytes() == text.encode(), "Refresh examples with --write.")
    if args.offline:
        html = offline()
        with args.offline.open("xb") as file:
            file.write(html.encode())
    print(
        "Verified 48 allocation checks, 168 slot reports, 12 single prompts and 16 four-prompt batches."
    )


if __name__ == "__main__":
    main()
