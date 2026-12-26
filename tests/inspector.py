"""Run the offline WebAssembly inspector on a real model from the six CPU checks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "dist/check-gguf.html").as_uri()


def check(browser, file, case, width):
    context = browser.new_context(offline=True, viewport={"width": width, "height": 900})
    page = context.new_page()
    page.set_default_timeout(12000)
    requests, errors = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: requests.append(r.url))
    page.goto(PAGE)
    upload = page.locator("#files")
    upload.set_input_files({"name": "bad.gguf", "mimeType": "application/octet-stream", "buffer": b"X" * 50})
    expect(page.locator("#failure")).to_contain_text("GGUF")
    upload.set_input_files(file)
    page.wait_for_selector("#report:visible,#failure:visible", timeout=65000)
    assert page.locator("#report").is_visible(), page.locator("#failure").inner_text()
    expect(page.locator("#file-name")).to_have_text(file.name)
    expect(page.locator("#share-file")).to_be_hidden()
    expect(page.locator("#share-badge")).to_be_hidden()
    expect(page.locator("#share-table")).to_be_hidden()
    expect(page.locator("#alternatives")).to_be_hidden()
    assert file.name not in page.url
    assert page.locator("#map thead th:nth-child(2)").is_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#command").click()
    assert page.locator("#command-text").input_value().startswith("llama-cli -m ./" + file.name)
    with page.expect_download() as downloading:
        page.locator("#csv").click()
    rows = list(csv.DictReader(downloading.value.path().read_text().splitlines()))
    assert {r["planner"] for r in rows} == {"wasm"}
    row = next(
        r for r in rows
        if r["kv_type"] == case["cache"] and int(r["context_tokens"]) == case["context"]
    )
    assert [int(row[k]) for k in ("model_bytes", "context_bytes", "compute_bytes")] == case["loaded_bytes"]
    assert int(row["total_bytes"]) == sum(case["loaded_bytes"])
    formats = {"f16", "q8_0", "q4_0"}
    assert {(p["key_type"], p["value_type"]) for p in rows} == {
        (k, v) for k in formats for v in formats
    }
    assert all(
        p["kv_type"] == (p["key_type"] if p["key_type"] == p["value_type"]
                         else p["key_type"] + ":" + p["value_type"])
        for p in rows
    )
    page.locator("#try-mix").click()
    expect(page.locator("#active-plan")).to_contain_text("Q8 / Q4")
    assert " -ctk q8_0 -ctv q4_0 " in page.locator("#command-text").input_value()
    page.locator("#try-mix").click()
    expect(page.locator("#active-plan")).to_contain_text("F16")
    reverse = page.get_by_role("button", name="2K · Q4 keys, Q8 values", exact=False)
    reverse.click()
    expect(page.locator("#active-plan")).to_have_text("2K · Q4 / Q8 cache")
    assert " -ctk q4_0 -ctv q8_0 " in page.locator("#command-text").input_value()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#device-command").click()
    expect(page.locator("#command-box")).to_be_hidden()
    split = page.locator("#device-text")
    assert split.input_value().startswith("python3 -I which-gguf-device.pyz --file ./" + file.name)
    assert "--offline -c 2048 --kv q4_0/q8_0" in split.input_value()
    page.locator("#extension").click()
    assert split.input_value().startswith("hf gguf fit --file ./")
    assert split.input_value().endswith("--save fit.json")
    page.locator("#gpu-pick").check()
    assert split.input_value().endswith("--kv q4_0/q8_0 --pick --save fit.json")
    page.locator("#gpu-range").check()
    assert "--pick --gpu-layers 0.." in split.input_value()
    page.locator("#gpu-range").uncheck()
    page.locator("#gpu-pick").uncheck()
    page.locator("#memory").fill("1")
    page.locator("#memory").press("Tab")
    expect(page.locator("#reserve")).to_have_value("0.5")
    page.locator("#map .cell").first.click()
    expect(page.locator("#active-plan")).to_have_text("2K · F16 cache")
    assert "--kv f16" in split.input_value()
    page.locator("#reset").click()
    expect(split).to_have_value("")
    expect(page.locator("#device-box")).to_be_hidden()
    expect(page.locator("#report")).to_be_hidden()
    expect(page.locator("#file-name")).to_be_empty()
    expect(page.locator("#command-text")).to_have_value("")
    assert not errors, errors
    assert not [r for r in requests if r.startswith(("http:", "https:"))]
    print(browser.browser_type.name, browser.version, width, file.name, len(rows), "plans, checked", row["total_bytes"], "bytes", flush=True)
    context.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    cli.add_argument("--browser", choices=["chromium", "firefox", "webkit"], default="chromium")
    args = cli.parse_args()
    checks = json.loads((ROOT / "data/runtime-checks.json").read_text())
    case = next(c for c in checks if c["filename"] == args.file.name)
    with args.file.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == case["sha256"]
    with sync_playwright() as pw:
        browser = getattr(pw, args.browser).launch()
        for width in (1280, 360):
            check(browser, args.file.absolute(), case, width)
        browser.close()
