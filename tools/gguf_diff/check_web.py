"""Replay the zero-weight archive in a local browser and compare each tensor."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mtp"))
from snapshot import ROOT, device, identity, require, snapshot

SITE = ROOT / "docs/gguf-diff"
ORIGIN = "https://local.invalid"
ASSETS = ("worker.js", "reader.wasm", "reader.js", "layouts.bin", "diff.js")
INIT = """
async () => {
  const blob = await (await fetch('/layouts.bin')).blob();
  const data = await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).json();
  window.index = GGUFDelta.index(data);
  return window.index.builds.size;
}
"""
TRIAL = """
async ({key,parts}) => {
  const bytes = await Promise.all(parts.map(t=>fetch('/sample/'+t.id).then(r=>r.arrayBuffer())));
  const files = parts.map((p,i) => ({read:bytes[i].byteLength,bytes:p.size}));
  const worker = new Worker('/worker.js');
  const data = await new Promise((ok,fail)=>{
    const timer=setTimeout(()=>fail(Error('Reader timeout')),45000);
    worker.onmessage = event => {clearTimeout(timer);ok(event.data)};
    worker.onerror = () => {clearTimeout(timer);fail(Error('Reader failed'))};
    worker.postMessage(bytes,bytes);
  }).finally(()=>worker.terminate());
  if(data.error)throw Error(data.error);
  const measured=GGUFDelta.read(data.lines,files), ref=index.open(key);
  if(measured.arch!==ref.arch || measured.tensors.size!==ref.tensors.size || measured.payload!==ref.payload)throw Error('Different directory totals');
  const offsets=new Map();
  for(const [name,actual] of measured.tensors){
    const planned=ref.tensors.get(name);
    if(!planned || ['size','elements','type','part'].some(k=>planned[k]!==actual[k]) ||
        !planned.shape.every((n,i)=>n===actual.shape[i]))throw Error('Tensor mismatch');
    const diff=planned.offset-actual.offset;
    if(diff!==parts[actual.part-1].adjust)throw Error('Different offset within the payload');
    offsets.set(actual.part,diff);
  }
  return [measured.tensors.size,measured.payload];
}
"""


def run(args):
    os.umask(0o077)
    builds, data = snapshot()

    def rank(b):
        for i, term in enumerate(
            (
                "DeepSeek-V4.1-Flash",
                "NemoChonk",
                "Qwen4-35B",
                "Muse-Glimmer",
                "Qwen2.5-Coder-7B",
                "gemma-3-1b",
            )
        ):
            if term in b["repo"]:
                return i
        return 9

    first = {}
    for i, b in enumerate(builds):
        first.setdefault(rank(b), i)
        first.setdefault(b["architecture"], i)
    initial = list(dict.fromkeys(first.values()))
    order = (initial + [i for i in range(len(builds)) if i not in initial])[
        : args.limit
    ]
    assets = {
        name: hashlib.sha256((SITE / name).read_bytes()).hexdigest() for name in ASSETS
    }
    require(not args.out.exists(), "Use a new receipt path.")

    def serve(route):
        u = urlsplit(route.request.url)
        require(
            u.scheme == "https" and u.netloc == "local.invalid",
            "Unexpected network request",
        )
        key = u.path[1:]
        if not key:
            return route.fulfill(
                content_type="text/html",
                body='<!doctype html><script src="/diff.js"></script>',
            )
        if key in ASSETS:
            return route.fulfill(path=SITE / key)
        if key == "favicon.ico":
            return route.fulfill(status=204)
        require(key.startswith("sample/") and key[7:] in data, "Unexpected input")
        return route.fulfill(
            content_type="application/octet-stream", body=data[key[7:]]
        )

    rows = []
    began = time.monotonic()
    with sync_playwright() as pw:
        browser = getattr(pw, args.engine).launch()
        try:
            page = browser.new_page(service_workers="block")
            page.route("**/*", serve)
            page.goto(ORIGIN)
            require(page.evaluate(INIT) == len(builds), "Different build count")
            for i in order:
                b = builds[i]
                require(
                    shutil.disk_usage(args.out.parent).free > args.reserve_gib * 2**30,
                    "Disk reserve",
                )
                parts = []
                for p in b["parts"]:
                    # Files with no tensors may end anywhere in their final alignment block.
                    size = p["header_bytes"] + (
                        p["payload_bytes"] if p["tensors"] else 0
                    )
                    parts.append(
                        {
                            "id": p["template"],
                            "size": size,
                            "adjust": p["bytes"]
                            - p["payload_bytes"]
                            - p["header_bytes"],
                        }
                    )
                try:
                    n, size = page.evaluate(
                        TRIAL, {"key": b["repo"] + ":" + b["quant"], "parts": parts}
                    )
                except Exception:
                    print("Review", *identity(b), flush=True)
                    raise
                require(n == sum(p["tensors"] for p in b["parts"]), "Unexpected count")
                rows.append([i, n, size])
                if len(rows) % 200 == 0:
                    print("Checked", len(rows), "of", len(order), "builds", flush=True)
            version = browser.version
        finally:
            browser.close()
    require(
        all(
            hashlib.sha256((SITE / name).read_bytes()).hexdigest() == sha
            for name, sha in assets.items()
        ),
        "Files changed",
    )
    result = {
        "templates_sha256": device.SHA256,
        "assets": assets,
        "engine": args.engine,
        "version": version,
        "builds": len(rows),
        "tensors": sum(x[1] for x in rows),
        "totals_sha256": hashlib.sha256(json.dumps(sorted(rows)).encode()).hexdigest(),
    }
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(
        args.engine,
        version,
        len(rows),
        "builds",
        result["tensors"],
        "tensors in",
        round(time.monotonic() - began, 1),
        "seconds",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--limit", type=int)
    cli.add_argument(
        "--engine", choices=("chromium", "firefox", "webkit"), default="chromium"
    )
    cli.add_argument("--reserve-gib", type=int, default=1)
    run(cli.parse_args())
