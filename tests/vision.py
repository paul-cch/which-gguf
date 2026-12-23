"""Check the offline picker, projector switch, cap, command and link back to text."""

from pathlib import Path
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import expect, sync_playwright

DIST = Path(__file__).resolve().parents[1] / "dist"
TEXT = (DIST / "which-gguf.html").as_uri()
VISION = (DIST / "vision.html").as_uri()


def exercise(browser, width):
    context = browser.new_context(offline=True, viewport={"width": width, "height": 840})
    page = context.new_page()
    page.set_default_timeout(12000)
    errors, requests = [], []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("request", lambda r: requests.append(r.url))
    page.goto(TEXT + "#repo=unsloth/Qwen4-35B-A3B-GGUF&quant=UD-Q3_K_XL&memory=32&reserve=2&ctx=32768")
    expect(page.locator("#add-vision")).to_be_visible()
    page.locator("#add-vision").click()
    expect(page.locator("#budget")).to_contain_text("29.97")
    assert urlparse(page.url).path.endswith("/vision.html")
    expect(page.locator("#files button")).to_have_count(5)
    page.locator("#files button").nth(1).click()
    expect(page.locator("#budget")).to_contain_text("Over budget")
    page.locator('[data-cap="256"]').click()
    expect(page.locator("#budget")).to_contain_text("Tight fit")
    page.locator("#details summary").click()
    command = page.locator("#command").inner_text()
    assert "hf download ggml-org/Qwen4-35B-A3B-GGUF" in command
    assert "--image-max-tokens 256" in command
    assert command.count(" --revision ") == 2
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    saved = parse_qs(urlparse(page.url).fragment)
    assert saved["cap"] == ["256"] and saved["memory"] == ["32"]
    page.locator(".hf-check summary").click()
    query = page.locator("#hf-plan").inner_text()
    assert query == (
        "hf gguf unsloth/Qwen4-35B-A3B-GGUF:UD-Q3_K_XL -m 32 --reserve 2 "
        f"-c 32K --kv f16 --vision --projector {saved['vision'][0]} --image-max-tokens 256"
    )
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.evaluate("window.copied = ''; Object.defineProperty(navigator, 'clipboard', {value: {writeText: s => window.copied = s}})")
    page.locator("#copy-hf").click()
    assert page.evaluate("window.copied") == query
    page.reload()
    expect(page.locator('[data-cap="256"]')).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#files button").nth(1)).to_have_attribute("aria-pressed", "true")
    page.locator("#back").click()
    expect(page.locator("#quant")).to_have_value("UD-Q3_K_XL")
    expect(page.locator("#memory")).to_have_value("32")
    expect(page.locator("#reserve")).to_have_value("2")
    page.goto(VISION + "#repo=unlisted/model&vision=bad")
    expect(page.locator("#notice")).to_contain_text("No vision file")
    page.locator("#repo").select_option("unsloth/gemma-4-26B-A4B-it-GGUF")
    page.locator('[data-cap="1024"]').click()
    assert " -b 1024 -ub 1024 " in page.locator("#command").text_content()
    assert not page.locator('[data-cap="2048"]').count()
    assert not errors, errors
    assert not [url for url in requests if url.startswith(("https:", "http:"))]
    print(width, "px, offline vision and text passed")
    context.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width in (320, 390, 1280):
            exercise(browser, width)
        browser.close()
