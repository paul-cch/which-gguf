"""Run with Playwright and Chromium after building the offline page."""

from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "dist/which-gguf.html").as_uri()


def exercise(browser, width):
    context = browser.new_context(viewport={"width": width, "height": 850}, offline=True)
    page = context.new_page()
    page.set_default_timeout(5000)
    errors = []
    requests = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: requests.append(r.url))
    page.goto(PAGE + "#guides")
    expect(page.locator("#tool")).to_be_visible()
    page.evaluate("document.fonts.ready")
    expect(page.locator("#guide-filter")).to_be_in_viewport()
    assert urlparse(page.url).fragment == "guides"
    page.locator("#guide-filter").fill("bookmark")
    page.locator('.guide-list a[href="#shortcut"]').click()
    expect(page.locator("#hf-bookmark")).to_be_visible()
    page.keyboard.press("Escape")
    page.goto(PAGE)
    expect(page.locator("#model-count")).to_have_text("115")
    expect(page.locator(".model[aria-current=true]")).to_contain_text("6.47 GiB")
    page.locator("#ctx").select_option("262144")
    expect(page.locator(".numbers")).to_contain_text("13.52")
    expect(page.locator(".status.over")).to_be_visible()
    page.locator("[data-kv=q8_0]").click()
    expect(page.locator(".numbers")).to_contain_text("9.77")
    expect(page.locator(".status.fits")).to_be_visible()
    page.locator("#example").click()
    expect(page.locator(".compare-item")).to_have_count(2)
    expect(page.locator(".measure")).to_have_text(["20.43 GiB", "6.75 GiB"])
    page.locator("#share").click()
    link = urlparse(page.locator("#share-link").input_value())
    assert link.netloc == "paulccg-which-gguf.static.hf.space"
    assert link.fragment.count("pin=") == 2
    with page.expect_download() as downloading:
        page.locator("[data-action=image]").click()
    assert downloading.value.path().read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    page.locator("[data-action=card]").click()
    expect(page.locator("#card-scope")).to_have_value("compare")
    expect(page.locator(".table-preview tbody tr")).to_have_count(2)
    markdown = page.locator("#card-markdown").input_value()
    assert "20.43" in markdown and "6.75" in markdown
    assert "memory=" not in markdown and "reserve=" not in markdown
    with page.expect_download() as downloading:
        page.locator("#save-table").click()
    assert downloading.value.path().read_text() == markdown + "\n"
    page.locator("#card-scope").select_option("file")
    expect(page.locator(".table-preview tbody tr")).to_have_count(1)
    page.keyboard.press("Escape")
    page.goto(PAGE + "#" + link.fragment)
    page.reload()
    expect(page.locator(".measure")).to_have_text(["20.43 GiB", "6.75 GiB"])
    page.locator("[data-kv=q8_0]").click()
    expect(page.locator(".measure")).to_have_text(["12.00 GiB", "4.87 GiB"])
    if width < 860:
        page.locator("[data-action=browse]").click()
    search = page.locator("#query")
    repo = "unsloth/Qwen4-35B-A3B-GGUF"
    search.fill(f"https://hf.co/{repo}/tree/{'f' * 40}")
    expect(page.locator("#models [data-repo]")).to_have_count(0)
    search.fill(f"https://hf.co/{repo}/tree/main/UD-Q4_K_M")
    expect(page.locator("#models [data-repo]")).to_contain_text("UD-Q4_K_M")
    search.fill(f"-hf {repo}:ud-q4_k_m")
    expect(page.locator("#models [data-repo]")).to_contain_text("UD-Q4_K_M")
    search.fill(
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/"
        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
    )
    expect(page.locator("#models [data-repo]")).to_contain_text("UD-Q4_K_M")
    page.locator("#models [data-sizes]").click()
    expect(page.locator(".saved-row")).to_contain_text("2 numbered parts")
    expect(page.locator(".file-hash")).to_have_count(2)
    page.keyboard.press("Escape")
    search.press("Enter")
    assert not page.locator(".right").evaluate("el => el.inert")
    expect(page.locator("#quant")).to_have_value("UD-Q4_K_M")
    expect(page.locator("#result")).to_contain_text("2 parts")
    page.locator("[data-action=files]").click()
    link = page.get_by_role("link", name="Plan on your own hardware before downloading").get_attribute("href")
    assert link.startswith("https://paul-cch.github.io/which-gguf/device/#")
    assert "repo=unsloth%2FQwen4-35B-A3B-GGUF&quant=UD-Q4_K_M" in link
    page.locator("[data-pinned='1']").click()
    cmd = page.locator("#dialog pre").inner_text()
    assert cmd.startswith("hf download unsloth/Qwen4-35B-A3B-GGUF ")
    assert "00002-of-00002.gguf --revision " in cmd
    assert " && llama-cli -m gguf-" in cmd
    page.locator(".hf-check summary").click()
    expect(page.locator("#hf-plan")).to_have_text(
        "hf gguf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M -m 16 --reserve 3 -c 128K --kv q8_0"
    )
    page.locator("#mix summary").click()
    expect(page.locator("#mix")).to_contain_text("IQ4_NL")
    expect(page.locator("#mix")).to_contain_text("912 tensors")
    assert page.locator("#dialog").evaluate("el => el.scrollWidth <= el.clientWidth")
    page.evaluate("Object.defineProperty(navigator,'clipboard',{value:undefined})")
    page.locator("[data-action=copy-detail]").click()
    expect(page.locator("#manual-copy")).to_have_value(cmd)
    page.keyboard.press("Escape")
    page.locator("#device").select_option("gpu")
    page.locator("[data-action=files]").click()
    expect(page.locator("#hf-plan")).to_have_count(0)
    page.keyboard.press("Escape")
    expect(page.locator("#backend-note")).to_contain_text("Rough GPU")
    expect(page.get_by_role("link", name="Check on your hardware", exact=True)).to_have_attribute("href", link)
    if int(page.input_value("#ctx")) <= 65536:
        split = page.locator("#backend-note a").last.get_attribute("href")
        assert split.startswith("https://paul-cch.github.io/which-gguf/moe/#")
        assert "Qwen4-35B-A3B-GGUF&quant=UD-Q4_K_M" in split
        assert "kv=q8_0" in split and "vram=" in split
    else:
        expect(page.locator("#backend-note a")).to_have_count(1)
    page.locator("#device").select_option("mac")
    expect(page.locator("#reserve")).to_have_value("4")
    page.locator(".brand").click()
    expect(page.locator("#device")).to_have_value("cpu")
    expect(page.locator("#comparison")).to_be_hidden()
    expect(page.locator(".nav-inspect:visible")).to_have_count(1)
    if width < 860:
        page.locator("[data-action=browse]").click()
    search.fill("https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/main/unlisted.gguf")
    expect(page.locator("#models .empty a")).to_have_text("Check this Hub link")
    search.fill("https://huggingface.co/example/model/resolve/main/new.gguf?download=true&token=omit")
    page.locator("#models .empty a").click()
    assert "token" not in page.url and "omit" not in page.url
    expect(page.locator("#url")).to_have_value("https://huggingface.co/example/model/blob/main/new.gguf")
    expect(page.locator("#matches")).to_be_hidden()
    page.locator("header .outline").click()
    expect(page.locator("#tool")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not [r for r in requests if r.startswith(("http:", "https:"))]
    assert not errors, errors
    context.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width in (1440, 390, 320):
            exercise(browser, width)
            print("Offline browser checks passed at", width, "px")
        browser.close()
