"""Replay collected GGUF headers through the shipped offline browser planner."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from collect import ROOT, WORK
from playwright.sync_api import sync_playwright

# Include at least one build per architecture, then several common quantizations
# of the worked examples. The full run checks every build in the supplied index.
EXAMPLES = {
    "Qwen3.5-9B", "Qwen3-4B-Instruct-2507", "Qwen3.5-4B", "Llama-3.1-8B-Instruct",
    "gemma-4-12B-it", "gpt-oss-20b", "Qwen3-Coder-30B-A3B-Instruct", "Qwen3.5-35B-A3B",
    "gemma-4-31B-it", "Llama-3.3-70B-Instruct", "SmolLM2-135M-Instruct",
    "Qwen2.5-1.5B-Instruct", "LFM2.5-350M", "Qwen3.5-0.8B", "Llama-3.2-1B-Instruct",
    "gemma-3-270m-it",
}


def builds(index, full):
    chosen = {}
    seen = set()
    for source in index["sources"]:
        for quant in ["Q4_K_M", "UD-Q4_K_M", "Q4_0", "Q8_0", "UD-Q4_K_XL"]:
            v = next((v for v in source["variants"] if v["quant"] == quant), None)
            if v and v["architecture"] not in chosen:
                chosen[v["architecture"]] = (source, v)
                break
    for source in index["sources"]:
        for v in source["variants"]:
            chosen.setdefault(v["architecture"], (source, v))
    for source in index["sources"]:
        if source["name"] in EXAMPLES:
            for quant in ["Q4_K_M", "Q3_K_M", "Q8_0"]:
                v = next((v for v in source["variants"] if v["quant"] == quant), None)
                if v:
                    chosen.setdefault((source["name"], quant), (source, v))
    jobs = list(chosen.values())
    if full:
        jobs.extend((s, v) for s in index["sources"] for v in s["variants"])
    for source, v in jobs:
        key = (source["repo"], v["quant"])
        if key not in seen:
            seen.add(key)
            yield source, v


# Cache entries contain the original header and zeroed alignment padding.
# Pad to the same range length as the public URL workflow. This supplies zeros
# for libc's buffered read-ahead beyond the tensor directory, as in prepare().
RUN = """async sizes => {
    const files = Array.from(document.querySelector('#files').files);
    const limits = GGUFInput.remoteBudget(sizes.map(bytes => ({bytes})));
    const parts = await Promise.all(files.map(async (file,i) => {
        const bytes = new Uint8Array(limits[i]);
        bytes.set(new Uint8Array(await file.arrayBuffer()));
        return {size:sizes[i], bytes:bytes.buffer};
    }));
    const url = URL.createObjectURL(new Blob([window.inspectorWorker],{type:'text/javascript'}));
    const worker = new Worker(url);
    let timer;
    try {
        const response = await new Promise((resolve,reject) => {
            timer = setTimeout(() => reject(Error('Timed out')),60000);
            worker.onmessage = event => resolve(event.data);
            worker.onerror = event => reject(Error(event.message));
            worker.postMessage({parts}, parts.map(p => p.bytes));
        });
        if (response.error) return response;
        return GGUFInput.decodePlan(response.lines);
    } finally {
        clearTimeout(timer);
        worker.terminate();
        URL.revokeObjectURL(url);
    }
}"""


def inspect(page, variant, profiles):
    files = variant["files"]
    inputs = [WORK / "headers" / f["sha256"] for f in files]
    for i, path in enumerate(inputs):
        if path.stat().st_size > (256 * 1024 if i else 20 * 1024**2):
            return {"status": "header_too_large"}
    # The input's change handler is disabled to avoid a second worker.
    page.locator("#files").set_input_files(inputs)
    report = page.evaluate(RUN, [f["bytes"] for f in files])
    if report.get("error"):
        return {"status": "unsupported"}
    for key, name in [("architecture", "architecture"), ("layers", "layers"),
                      ("limit", "context_limit"), ("parameters", "parameters")]:
        if report[key] != variant[name]:
            raise ValueError(f"Different {key}")
    profile = profiles[variant["profile"]]
    expected = {(kv, int(n)): sizes for kv, ctx in profile.items() for n, sizes in ctx.items()}
    # This file covers the original, matching-format snapshot. The complete
    # mixed-format replay is checked against native templates in mtp/check_web.py.
    actual = {(p["kv"], p["ctx"]): [p["state"], p["compute"]]
              for p in report["plans"] if ":" not in p["kv"]}
    models = {p["model"] for p in report["plans"]}
    if len(models) != 1:
        raise ValueError("Weight buffers vary by context or cache")
    model = models.pop()
    return {
        "status": "ok" if expected == actual else "context_or_compute_difference",
        "plans": len(actual),
        "wasm_model_bytes": model,
        "linux_minus_wasm_bytes": variant["model_bytes"] - model,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--full", action="store_true", help="Check all indexed builds, sample first")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    index = json.loads((ROOT / "docs/catalog.json").read_text())
    jobs = list(builds(index, args.full))
    fields = ["repo", "revision", "quant", "architecture", "parts", "linux_model_bytes",
              "status", "plans", "wasm_model_bytes", "linux_minus_wasm_bytes"]
    total, same, failures = 0, 0, 0
    wasm = hashlib.sha256((ROOT / "docs/planner.wasm").read_bytes()).hexdigest()
    with sync_playwright() as pw, args.output.open("w", newline="") as out:
        browser = pw.chromium.launch()
        print("Chromium", browser.version, "Wasm SHA-256", wasm, file=sys.stderr, flush=True)
        page = browser.new_page(offline=True)
        page.goto((ROOT / "dist/check-gguf.html").as_uri())
        page.evaluate("document.querySelector('#files').onchange = null")
        writer = csv.DictWriter(out, fields, lineterminator="\n")
        writer.writeheader()
        for i, (s, v) in enumerate(jobs, 1):
            result = inspect(page, v, index["profiles"])
            row = {
                "repo": s["repo"], "revision": s["revision"], "quant": v["quant"],
                "architecture": v["architecture"], "parts": len(v["files"]),
                "linux_model_bytes": v["model_bytes"], **result,
            }
            writer.writerow(row)
            out.flush()
            if result["status"] == "ok":
                total += result["plans"]
                same += result["linux_minus_wasm_bytes"] == 0
            else:
                failures += 1
                print(s["repo"], v["quant"], result["status"], file=sys.stderr, flush=True)
            if i % 100 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} builds, {total} matching context and compute plans, "
                      f"{same} identical weight buffers, {failures} exceptions", flush=True)
        browser.close()
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
