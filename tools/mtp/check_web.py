"""Replay the metadata-only sizing archive in the offline Chromium inspector."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright
from snapshot import BIN, ROOT, device, identity, require, scan, snapshot

PAGE = ROOT / "dist/check-gguf.html"
# The file picker receives only the short, public template. Pass the logical
# lengths separately, just as the real worker receives a bounded prefix.
RUN = """async lengths => {
    const files = Array.from(document.querySelector('#files').files);
    const parts = await Promise.all(files.map(async (file,i) => {
        const size = lengths[i];
        const bytes = new Uint8Array(Math.min(size, file.size+65536));
        bytes.set(new Uint8Array(await file.arrayBuffer()));
        return {size,bytes:bytes.buffer};
    }));
    const url = URL.createObjectURL(new Blob([window.inspectorWorker],{type:'text/javascript'}));
    const worker = new Worker(url);
    let timer;
    try {
        const response = await new Promise((resolve,reject) => {
            timer = setTimeout(() => reject(Error('Timed out')),90000);
            worker.onmessage = event => resolve(event.data);
            worker.onerror = event => reject(Error(event.message));
            worker.postMessage({parts}, parts.map(p => p.bytes));
        });
        if (response.error) throw Error(response.error);
        const plan = GGUFInput.decodePlan(response.lines);
        const d = GGUFInput.decodeNextn(response.draft,plan.layers,lengths.reduce((x,y)=>x+y,0));
        return {plan,d};
    } finally {
        clearTimeout(timer);
        worker.terminate();
        URL.revokeObjectURL(url);
    }
}"""


def check(page, paths, build, expected, profile, weights):
    lengths = [x["header_bytes"] + x["payload_bytes"] for x in build["parts"]]
    page.locator("#files").set_input_files(
        [paths[x["template"]] for x in build["parts"]]
    )
    actual = page.evaluate(RUN, lengths)
    report = actual["d"]
    require(report is not None, "No directory report")
    for js, csv_key in (
        ("status", "status"),
        ("count", "nextn_layers"),
        ("tensors", "block_tensors"),
        ("bytes", "block_bytes"),
        ("ownEmbedding", "own_embedding"),
        ("ownNorm", "own_output_norm"),
        ("ownOutput", "own_output"),
    ):
        require(report[js] == expected[csv_key], f"Different directory field {js}")
    p = actual["plan"]
    require(
        p["layers"] == build["layers"]
        and p["architecture"] == build["architecture"]
        and p["limit"] == build["limit"],
        "Model metadata",
    )
    expected_plans = {
        (kv, int(n)): [weights, *parts]
        for kv, contexts in profile.items()
        for n, parts in contexts.items()
    }
    actual_plans = {
        (r["kv"], r["ctx"]): [r["model"], r["state"], r["compute"]] for r in p["plans"]
    }
    require(
        expected_plans == actual_plans,
        "Browser result differs from the original header run",
    )
    return len(actual_plans)


def main():
    os.umask(0o077)
    builds, data = snapshot()
    inventory = list(scan(builds, data))
    catalog = json.loads((ROOT / "docs/catalog.json").read_bytes())
    profiles = {
        (s["repo"], s["revision"], b["quant"]): catalog["profiles"][b["profile"]]
        for s in catalog["sources"]
        for b in s["variants"]
    }
    with (ROOT / "data/browser-checks.csv").open(newline="") as f:
        weights = {
            identity(b): int(b["wasm_model_bytes"])
            for b in csv.DictReader(f)
            if b["status"] == "ok"
        }
    require(set(weights) == set(profiles), "Browser baseline missing")
    info = {"archive": device.SHA256, "llama_cpp": catalog["llama_cpp"]}
    for name in ("planner.wasm", "planner.js", "inspect-worker.js", "inspect-core.js"):
        info[name] = hashlib.sha256((ROOT / "docs" / name).read_bytes()).hexdigest()
    info["checker"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with sync_playwright() as pw, tempfile.TemporaryDirectory(dir=BIN) as tmp:
        browser = pw.chromium.launch()
        info["chromium"] = browser.version
        key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16]
        cache = BIN / ("web-" + key)
        cache.mkdir(exist_ok=True, mode=0o700)
        page = browser.new_page(offline=True)
        page.goto(PAGE.as_uri())
        page.evaluate("document.querySelector('#files').onchange = null")
        paths = {}
        for i, (digest, value) in enumerate(data.items()):
            paths[digest] = Path(tmp) / f"{i}.gguf"
            paths[digest].write_bytes(value)
        # One of each architecture and status first, then all remaining builds.
        priority = {}
        for i, d in enumerate(inventory):
            priority.setdefault((d["architecture"], d["status"]), i)
        order = list(priority.values()) + [
            i for i in range(len(builds)) if i not in priority.values()
        ]
        total = 0
        for pos, i in enumerate(order, 1):
            b, d = builds[i], inventory[i]
            name = cache / f"{i}.json"
            tag = identity(b)
            if name.is_file():
                rec = json.loads(name.read_bytes())
                require(
                    tuple(rec["model"]) == tag and rec["status"] == d["status"],
                    "Wrong checkpoint",
                )
                size = rec["plans"]
            else:
                try:
                    size = check(page, paths, b, d, profiles[tag], weights[tag])
                except Exception:
                    print("Mismatch", *tag, flush=True)
                    raise
                rec = {"model": tag, "status": d["status"], "plans": size}
                work = name.with_suffix(".partial")
                work.write_text(json.dumps(rec))
                work.replace(name)
            total += size
            if pos == len(priority) or pos % 100 == 0 or pos == len(builds):
                print(
                    "Verified",
                    pos,
                    "of",
                    len(builds),
                    "builds and",
                    total,
                    "plans",
                    flush=True,
                )
        browser.close()
    require(total == catalog["counts"]["plans"], "Unexpected plan count")
    info.update(
        plans=total,
        builds=len(builds),
        embedded=sum(d["status"] == "embedded" for d in inventory),
    )
    (BIN / "web.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
