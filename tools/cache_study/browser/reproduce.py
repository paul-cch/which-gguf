"""Recheck KV Cache Lab examples locally with Emscripten or the Linux KV Choices kit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = HERE.parents[2] / "docs" / "kv-lab"
SOURCE = HERE / "sentences.tsv"
FORMATS = ("f16", "q8_0", "q4_0")
BIN = {
    "libggml-base.so.1": "f13ad3bc7c8a72c680c201ad41fd1dabf9fb5f3524dad4a3217905858bee3902",
    "libggml-cpu-haswell.so": "88af35e5682bad35af8e39fbba22ac25e156f634c6a7ca848bdf27c1557689af",
    "libggml.so.1": "82d16a3d9bb1e29b6d909d70741651369dc0b14d9663e5c4365b2d46387a3972",
    "libllama.so.1": "416ae1dd1c3fe31d4f9860a3c5507fefd4d8127c57793b331ac6ee3b1add552b",
    "wino-score": "0be2d6d056d76c2a2555376c5b0b3341de03fc4641f6ee9f4fc905c4387129ce",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pick(a, b):
    return "A" if a < b else "B" if a > b else "tie"


def read():
    raw = (SITE / "examples.js").read_text(encoding="utf-8")
    data = json.loads(raw.removeprefix("window.KV_EXAMPLES = ").removesuffix(";\n"))
    models = json.loads((HERE.parent / "choices-models.json").read_bytes())["models"][
        :2
    ]
    items = data["rows"]
    check(
        data["version"] == 1
        and len(items) == 64
        and data["sha256"] == [m["sha256"] for m in models],
        "Versions, models or item count changed",
    )
    with (SITE / "scores.csv").open(newline="", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    check(
        len(lines) == len(set(lines)) == 64 and len(csv_rows) == 384,
        "Missing or repeated inputs",
    )
    for n, item in enumerate(items):
        start, a, b, end = item["parts"]
        check(lines[n] == f"{start} {a}\t{start} {b}\t{end}", "Wrong input")
        tokens = item["tokens"]
        check(
            bytes.fromhex("".join(h for _, h in tokens)).decode() == " " + end,
            "Different ending",
        )
        for weight, model in enumerate(models):
            for k, fmt in enumerate(FORMATS):
                scores = csv_rows[6 * n + 3 * weight + k]
                check(
                    (scores["weight_format"], scores["kv_format"], int(scores["id"]))
                    == (model["quant"], fmt, n + 1),
                    "Wrong row",
                )
                check(
                    [scores[f] for f in ("opening", "choice_a", "choice_b", "ending")]
                    == item["parts"],
                    "Wrong text",
                )
                check(
                    int(scores["ending_tokens"]) == len(tokens)
                    and int(scores["context_bytes"]) == data["bytes"][k],
                    "Counts differ",
                )
                for backend in ("browser", "native"):
                    x = item[backend][weight][k]
                    check(
                        all(math.isfinite(v) and v >= 0 for v in x[:2]), "Invalid loss"
                    )
                    check(
                        [float(scores[backend + "_" + v + "_nll"]) for v in ("a", "b")]
                        == x[:2]
                        and scores[backend + "_pick"] == pick(*x[:2]),
                        "Wrong pick or total",
                    )
                    if backend == "browser":
                        check(
                            all(
                                len(x[side + 2]) == len(tokens)
                                and abs(sum(x[side + 2]) - x[side]) < 1e-8
                                for side in range(2)
                            ),
                            "Wrong token scores",
                        )
    return data


def native(model, kit, rows):
    base = kit.resolve() / "bin"
    for name, digest in BIN.items():
        p = base / name
        check(
            not p.is_symlink() and sha(p) == digest,
            "Check " + name + " against KV Choices 1.0",
        )
    env = {
        "LD_LIBRARY_PATH": str(base),
        "GGML_BACKEND_PATH": str(base / "libggml-cpu-haswell.so"),
        "PATH": "/usr/bin:/bin",
    }
    values = [[{} for _ in FORMATS] for _ in rows]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "inputs.tsv"
        path.write_bytes(
            b"".join(SOURCE.read_bytes().splitlines(keepends=True)[: len(rows)])
        )
        for k, fmt in enumerate(FORMATS):
            scores = Path(tmp) / (fmt + ".tsv")
            subprocess.run(
                [base / "wino-score", model, path, fmt, "1", "1", scores],
                env=env,
                cwd=tmp,
                capture_output=True,
                check=True,
                timeout=900,
            )
            with scores.open(newline="") as f:
                for s in csv.DictReader(f, delimiter="\t"):
                    i, j = int(s["item"]), int(s["choice"]) - 1
                    check(
                        0 <= i < len(rows) and j in (0, 1) and j not in values[i][k],
                        "Bad item or side",
                    )
                    check(
                        int(s["prefix"]) == rows[i]["prefix"][j]
                        and int(s["targets"]) == len(rows[i]["tokens"]),
                        "Token counts differ",
                    )
                    values[i][k][j] = float(s["nll"])
    return [[[r[0], r[1]] for r in group] for group in values]


def browser(model, engine, rows, index, context_bytes):
    from playwright.sync_api import sync_playwright

    base = "https://cache-lab.invalid/"

    def route(c):
        req = c.request
        if req.method == "GET" and req.url.startswith(base):
            name = req.url[len(base) :]
            if not name:
                return c.fulfill(content_type="text/html", body='<input type="file">')
            if name in ("worker.js", "core.js", "engine.js", "engine.wasm"):
                return c.fulfill(path=SITE / name)
        if req.url.startswith("blob:" + base):
            return c.continue_()
        return c.abort()

    with sync_playwright() as pw:
        app = getattr(pw, engine).launch()
        ctx = app.new_context(service_workers="block")
        ctx.route("**/*", route)
        page = ctx.new_page()
        page.goto(base)
        page.locator("input").set_input_files(model, timeout=60000)
        page.evaluate(
            """([index,rows])=>{
          const worker=new Worker('./worker.js');
          window.results=[];
          worker.onmessage=({data})=>{
            if(data.type==="failed") window.problem=data.reason;
            if(data.type==="scores") results.push(data.results);
            if(["scores","ready"].includes(data.type)){
              if(rows.length) worker.postMessage({type:'score',parts:rows.shift()});
              else{worker.terminate();window.done=true;}
            }
          };
          worker.onerror=()=>{window.problem="worker"};
          worker.postMessage({type:'load',index,file:document.querySelector("input").files[0]});
        }""",
            [index, [row["parts"] for row in rows]],
        )
        page.wait_for_function("window.done || window.problem", timeout=2400000)
        check(
            page.evaluate("window.done === true"),
            "Worker failed: " + str(page.evaluate("window.problem")),
        )
        values = page.evaluate("window.results")
        app.close()
    scored = []
    for group, item in zip(values, rows, strict=True):
        check([r["bytes"] for r in group] == context_bytes, "Wrong cache allocation")
        for r in group:
            check([s["prefix"] for s in r["sides"]] == item["prefix"], "Wrong prefix")
            for side in r["sides"]:
                check(
                    [[v["id"], v["hex"]] for v in side["tokens"]] == item["tokens"],
                    "Wrong target tokens",
                )
        scored.append([[side["nll"] for side in r["sides"]] for r in group])
    return scored


def compare(backend, rows, actual, index, strict):
    changed = 0
    peak = 0.0
    for item, measured in zip(rows, actual, strict=True):
        for pair, ref in zip(measured, item[backend][index], strict=True):
            check(
                len(pair) == 2 and all(math.isfinite(n) and n >= 0 for n in pair),
                "Invalid measured loss",
            )
            changed += pick(*pair) != pick(*ref[:2])
            peak = max(peak, *(abs(a - b) for a, b in zip(pair, ref[:2], strict=True)))
    print(
        backend,
        len(rows) * 3,
        "comparisons,",
        changed,
        "different picks, largest loss difference",
        peak,
    )
    if strict:
        check(not changed and peak < 1e-7, "Results differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--browser", choices=("chromium", "firefox", "webkit"))
    parser.add_argument("--native", type=Path, help="Extracted KV Choices directory")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require identical picks and loss differences below 1e-7",
    )
    args = parser.parse_args()
    if not 1 <= args.limit <= 64 or bool(args.model) != bool(
        args.native or args.browser
    ):
        parser.error("Choose 1–64 pairs and supply --model with --browser or --native")
    data = read()
    print("Verified 64 pairs and 384 cache comparisons in the saved files")
    if not args.model:
        return
    model = args.model.resolve()
    check(model.stat().st_size in (105454144, 93510208), "Unexpected model size")
    index = data["sha256"].index(sha(model))
    rows = data["rows"][: args.limit]
    if args.native:
        compare("native", rows, native(model, args.native, rows), index, args.strict)
    if args.browser:
        compare(
            "browser",
            rows,
            browser(model, args.browser, rows, index, data["bytes"]),
            index,
            args.strict,
        )


if __name__ == "__main__":
    main()
