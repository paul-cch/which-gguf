"""Run the offline MTP calculator in one or more Playwright browsers."""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

PAGE = (Path(__file__).resolve().parents[1] / "dist/mtp.html").as_uri()


def check(browser):
    context = browser.new_context(offline=True, viewport={"width": 1280, "height": 920})
    p = context.new_page()
    p.set_default_timeout(30000)
    errors, requests = [], []
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.on("request", lambda r: requests.append(r.url.split(":")[0]))
    p.goto(PAGE)

    def get(name):
        return p.locator("#" + name)

    expect(get("route")).to_have_text("Built in")
    expect(get("matches")).to_contain_text("2,185 builds")
    expect(get("coverage")).to_contain_text("84,720 CPU plans")
    expect(get("extra")).to_have_text("+85.8 MiB")
    expect(get("run")).to_contain_text("--spec-type draft-mtp")
    expect(get("bench")).to_contain_text("--embedded")
    for width in (1280, 716, 390, 320):
        p.set_viewport_size({"width": width, "height": 920})
        assert p.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
        assert p.evaluate("""() => {
            const fields=[...document.querySelectorAll('label input,label select')].filter(e=>e.offsetWidth);
            const boxes=fields.map(f=>f.getBoundingClientRect());
            return fields.every((f,i)=>{
                const b=boxes[i], parent=f.parentElement.getBoundingClientRect();
                return b.bottom <= parent.bottom+.5 && b.width>=75 && b.height>=36 && boxes.every((other,j)=>
                    i===j || b.right<=other.left || other.right<=b.left || b.bottom<=other.top || other.bottom<=b.top);
            });
        }"""), width
    get("quant").select_option("Q4_0")
    expect(get("route")).to_have_text("No match")
    expect(get("with-plans")).to_be_hidden()
    assert not get("run").text_content() and not get("bench").text_content()
    get("choices").locator("button").first.click()
    expect(get("route")).to_have_text("Built in")
    p.locator("[data-example=gemma]").click()
    expect(get("route")).to_have_text("Separate file")
    expect(get("extra")).to_have_text("+41.6 MiB")
    expect(get("on")).to_have_text("2.89 GiB")
    expect(get("trade")).to_contain_text("default sliding window")
    get("ctx").select_option("131072")
    expect(get("on")).to_have_text("3.48 GiB")
    get("ctx").select_option("32768")
    expect(get("ctx").locator("option")).to_have_count(7)
    get("draft").select_option(index=1)
    expect(get("run")).to_contain_text(" -md ")
    expect(get("bench")).to_contain_text("--plain")
    expect(get("bench")).to_contain_text("mtp-gemma-4-E2B-it-Q8_0.gguf")
    get("kv").select_option("q4_0")
    get("max").select_option("8")
    p.locator('[data-ctx="8192"]').click()
    expect(get("run")).to_contain_text("-c 8192 -ctk q4_0 -ctv q4_0")
    expect(get("run")).to_contain_text("--spec-draft-n-max 8")
    get("disable").click()
    assert (
        " -md " not in get("run").inner_text()
        and "draft-mtp" not in get("run").inner_text()
    )
    expect(get("test-speed")).to_be_hidden()
    expect(get("files").locator("li")).to_have_count(1)
    get("enable").click()
    expect(get("files").locator("li")).to_have_count(2)
    get("ram").fill("4")
    expect(get("fits")).to_contain_text("over")
    expect(get("bench-size")).to_contain_text("exceeds")
    get("reserve").fill("4")
    expect(get("reserve")).to_have_attribute("aria-invalid", "true")
    get("reserve").fill("0.5")
    expect(get("fits")).to_contain_text("spare")
    get("query").fill("not-in-pinned-table-444")
    expect(get("miss")).to_be_visible()
    expect(get("selection")).to_be_hidden()
    repo = "ggml-org/Qwen4-35B-A3B-GGUF"
    url = (
        "https://huggingface.co/"
        + repo
        + "/blob/{}/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
    )
    get("query").fill(url.format("a" * 40))
    expect(get("mismatch")).to_be_visible()
    expect(get("selection")).to_be_hidden()
    get("reset").click()
    p.locator("[data-example=qwen]").click()
    expect(get("files").locator("li")).to_have_count(2)
    get("query").fill(url.format("main"))
    expect(get("miss")).to_contain_text("tracks main")
    expect(get("files").locator("li")).to_have_count(4)
    expect(get("run")).to_contain_text("Q4_K_M-00001-of-00003.gguf")
    get("query").fill("unsloth/Qwen3.8-Flash-Next-GGUF")
    expect(get("warn")).to_contain_text("token_embd.weight")
    assert "-shared-" not in get("run").inner_text()
    get("query").fill("mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf")
    expect(get("miss")).to_contain_text("token_embd.weight")
    expect(get("selection")).to_be_hidden()
    draft = "mtp-gemma-4-E2B-it-Q8_0.gguf"
    get("query").fill(
        "https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/blob/main/" + draft
    )
    expect(get("matches")).to_contain_text("3 builds")
    expect(get("draft")).to_have_value(draft)
    expect(get("found-draft")).to_contain_text(draft)
    get("quant").select_option("BF16")
    expect(get("run")).to_contain_text(draft)
    get("draft").select_option(index=0)
    expect(get("query")).to_have_value("")
    expect(get("found-draft")).to_be_hidden()
    expect(get("run")).to_contain_text("mtp-gemma-4-E2B-it-Q4_0.gguf")
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors[:1]
    assert not set(requests) & {"http", "https"}
    context.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engines", nargs="*", default=["chromium"])
    for engine in parser.parse_args().engines:
        if engine not in ("chromium", "firefox", "webkit"):
            parser.error("Choose chromium, firefox or webkit")
        with sync_playwright() as pw:
            browser = getattr(pw, engine).launch()
            try:
                check(browser)
                print(
                    engine,
                    "offline MTP checks passed, including 320px and no web requests",
                )
            finally:
                browser.close()


if __name__ == "__main__":
    main()
