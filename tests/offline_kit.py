"""Follow the pages in an extracted offline download, without a network."""

import argparse
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PAGES = {
    "which-gguf", "mtp", "vision", "llama-memory", "check-gguf", "kv-cache", "context-length", "moe",
    "mac", "qwen4-experts", "nanbeige", "moe-replay",
}


def exercise(browser, folder, model):
    context = browser.new_context(offline=True, viewport={"width": 1140, "height": 865})
    external = []
    errors = []
    context.on("request", lambda r: external.append(urlparse(r.url).scheme))
    context.on("weberror", lambda e: errors.append(str(e.error)))
    p = context.new_page()
    p.set_default_timeout(30000)
    home = (folder / "which-gguf.html").as_uri()
    p.goto(home + "#repo=unsloth/Qwen4-35B-A3B-GGUF&quant=UD-Q4_K_M&ctx=16384&kv=q8_0")
    expect(p.locator("#tool")).to_be_visible()
    mac = p.locator('#guides a[href="mac.html"]').evaluate("a=>a.href")
    assert mac == (folder / "mac.html").as_uri()
    links = {}
    for key in ("vision", "mtp", "kv-cache", "context-length"):
        links[key] = p.locator("#add-" + key).evaluate("a=>a.href")
    for name in ("moe-replay", "nanbeige"):
        expected = (folder / f"{name}.html").as_uri()
        assert p.locator(f'#guides a[href="{name}.html"]').first.evaluate("a=>a.href") == expected
    p.locator("[data-action=files]").click()
    links["llama-memory"] = p.get_by_role(
        "link", name="Plan on your own hardware before downloading"
    ).evaluate("a=>a.href")
    for name, link in links.items():
        assert link.startswith((folder / f"{name}.html").as_uri() + "#")
        assert "Qwen4-35B-A3B-GGUF" in link and "UD-Q4_K_M" in link
        p.goto(link)
        if name == "mtp":
            expect(p.locator("#route")).to_have_text("Built in")
            expect(p.locator("#run")).to_contain_text("-c 16384 -ctk q8_0")
        elif name == "kv-cache":
            expect(p.locator("#kv-quant")).to_have_value("UD-Q4_K_M")
            expect(p.locator("#kv-ctx")).to_have_value("16384")
            expect(p.locator("#sizing button[aria-pressed=true]")).to_have_text("Q8 / Q8")
            expect(p.locator("#status-note")).to_contain_text("20 MiB")
            expect(p.locator("#sizing tbody tr")).to_have_count(9)
            assert p.locator("#open-build").evaluate("a=>a.href").startswith(home + "#")
            assert p.locator("#inspect").evaluate("a=>a.href").startswith(
                (folder / "check-gguf.html").as_uri() + "#"
            )
            actual = urlparse(p.locator("#context-guide").evaluate("a=>a.href"))
            sent = urlparse(links["context-length"])
            assert actual.path == sent.path
            assert parse_qs(actual.fragment) == parse_qs(sent.fragment)
        elif name == "context-length":
            expect(p.locator("#quant")).to_have_value("UD-Q4_K_M")
            expect(p.locator("#pair")).to_have_value("q8_0")
            expect(p.locator("#tokens")).to_have_value("16384")
            expect(p.locator("#mode")).to_have_value("chat")
            expect(p.locator("#compare tbody tr")).to_have_count(9)
            assert p.locator("#budget-link").evaluate("a=>a.href").startswith(
                (folder / "kv-cache.html").as_uri() + "#budget?"
            )
        elif name == "llama-memory":
            expect(p.locator("#quant")).to_have_value("UD-Q4_K_M")
            expect(p.locator("#ctx")).to_have_value("16384")
        else:
            expect(p.locator("#tool")).to_be_visible()
            assert "UD-Q4_K_M" in p.locator("#back").get_attribute("href")
        assert p.locator("a.brand").evaluate("a=>a.href") == home
    p.goto(home + "#repo=unsloth/Inkling-2-Mini-GGUF&quant=UD-IQ4_XS&device=gpu&memory=8&reserve=1")
    split = p.locator(".split-plan a").first.evaluate("a=>a.href")
    assert split.startswith((folder / "moe.html").as_uri() + "#")
    p.goto(split)
    expect(p.locator("#vram")).to_have_value("7")
    expect(p.locator("#allocation")).to_contain_text("4 GiB")
    expect(p.locator("#ram-note")).to_be_visible()
    shard = ("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/"
             "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf")
    p.fill("#query", shard + "?key=DO-NOT-SHARE")
    expect(p.locator(".match")).to_have_count(1)
    expect(p.locator(".match")).to_contain_text("2 parts")
    assert "DO-NOT-SHARE" not in p.url
    p.fill("#query", shard.replace("/main/", "/" + "f" * 40 + "/"))
    expect(p.locator(".match")).to_have_count(0)
    p.fill("#query", "")
    p.fill("#ram", "15.25")
    expect(p.locator("#ram-note")).to_be_hidden()
    p.select_option("#cache", "5120")
    device = p.locator("#device").evaluate("a=>a.href")
    assert device.startswith((folder / "llama-memory.html").as_uri() + "#")
    p.goto(device)
    expect(p.locator("#ram")).to_have_value("15.25")
    expect(p.locator("#steps [aria-pressed=true]")).to_have_text("5120")
    assert p.locator("#split-link").evaluate("a=>a.href").startswith((folder / "moe.html").as_uri() + "#")
    experts = (folder / "qwen4-experts.html").as_uri()
    assert p.locator('a[href="qwen4-experts.html"]').evaluate("a=>a.href") == experts
    for trace, rate, copied in [
        ("inkling-map", "89.56%", "43.11 GiB"),
        ("inkling-tides", "85.54%", "60.15 GiB"),
    ]:
        link = p.locator(f'a[href$="#trace={trace}"]').evaluate("a=>a.href")
        assert link == (folder / "moe-replay.html").as_uri() + "#trace=" + trace
        p.goto(link)
        expect(p.locator("#rate")).to_have_text(rate)
        expect(p.locator("#up")).to_have_text(copied)
        assert p.locator("a.brand").evaluate("a=>a.href") == home
        p.goto(device)
    p.goto((folder / "nanbeige.html").as_uri())
    expect(p.locator("#gpu")).to_contain_text("3,478 MiB")
    assert p.locator("a.brand").evaluate("a=>a.href") == home
    assert p.get_by_role("link", name="general report reader").evaluate("a=>a.href") == (
        folder / "llama-memory.html"
    ).as_uri()
    p.goto(experts)
    expect(p.locator("#calculator")).to_be_visible()
    expect(p.locator("#placement")).to_contain_text("host")
    assert p.locator("#device").evaluate("a=>a.href").startswith((folder / "llama-memory.html").as_uri())
    p.goto((folder / "moe.html").as_uri())
    assert p.locator('a[href="qwen4-experts.html"]').evaluate("a=>a.href") == experts
    p.goto(mac)
    expect(p.locator("#main")).to_be_visible()
    p.locator("#review").click()
    p.locator("#list a.item").first.click()
    expect(p.locator("#tool")).to_be_visible()
    expect(p.locator("#backend-note")).to_contain_text("Apple M3")
    assert p.url.startswith(home + "#") and "device=mac" in p.url
    p.goto(links["mtp"])
    p.locator("header a[href='check-gguf.html']").click()
    assert p.url == (folder / "check-gguf.html").as_uri()
    p.wait_for_function("typeof document.getElementById('files')?.onchange === 'function'")
    with p.expect_download() as downloaded:
        p.locator("#licenses-link").click()
    assert (ROOT / "docs/engine-licenses.txt").read_bytes() in downloaded.value.path().read_bytes()
    p.locator("#files").set_input_files(model)
    p.wait_for_selector("#report:visible,#failure:visible", timeout=90000)
    assert p.locator("#report").is_visible(), p.locator("#failure").inner_text()[:100]
    expect(p.locator("#share-file")).to_be_hidden()
    assert model.name not in p.url
    result = p.locator("#nextn-link").get_attribute("href")
    assert result == (folder / "mtp.html").as_uri() + "#lookup"
    p.goto(result)
    expect(p.locator("#selection")).to_be_hidden()
    expect(p.locator("#miss")).to_contain_text("private")
    p.locator("#query").fill("mtp-gemma-4-E2B-it-Q8_0.gguf")
    expect(p.locator("#route")).to_have_text("Separate file")
    expect(p.locator("#run")).to_contain_text("mtp-gemma-4-E2B-it-Q8_0.gguf")
    p.goto((folder / "check-gguf.html").as_uri() + "#licenses")
    expect(p.locator("#licenses")).to_be_visible()
    expect(p.locator("#licenses")).to_contain_text("The ggml authors")
    for name in PAGES:
        p.goto((folder / f"{name}.html").as_uri())
        urls = p.locator("a[href]").evaluate_all("items => items.map(a => a.href)")
        for url in urls:
            if urlparse(url).scheme == "file":
                assert url.split("#", 1)[0].split("?", 1)[0] in {
                    (folder / f"{tool}.html").as_uri() for tool in PAGES
                }, (name, url[:160])
    assert not errors, errors[:1]
    assert not set(external) & {"http", "https"}
    context.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="a complete supported GGUF")
    parser.add_argument("engines", nargs="*", default=["chromium"])
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="GGUF kit ") as dest:
        with zipfile.ZipFile(ROOT / "dist/which-gguf-offline.zip") as kit:
            assert set(kit.namelist()) == {f"which-gguf/{n}.html" for n in PAGES} | {
                "which-gguf/README.txt"
            }
            assert kit.testzip() is None
            kit.extractall(dest)
        with sync_playwright() as pw:
            for name in args.engines:
                assert name in ("chromium", "firefox", "webkit")
                browser = getattr(pw, name).launch()
                try:
                    exercise(browser, Path(dest) / "which-gguf", args.model.resolve())
                    print(name, "offline archive, local links and private GGUF passed")
                finally:
                    browser.close()


if __name__ == "__main__":
    main()
