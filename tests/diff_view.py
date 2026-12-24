"""Follow the picker links and validate the same expert counts users see."""

import sys
import urllib.parse as url
from pathlib import Path

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1] / "docs"
site = "https://local.invalid/"
repo = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
pair = [repo + ":UD-Q3_K_XL", repo + ":UD-Q4_K_XL"]
params = url.urlencode({"repo": repo, "quant": "UD-Q3_K_XL", "pin": pair}, doseq=True)


def respond(route):
    u = url.urlsplit(route.request.url)
    if u.netloc == "huggingface.co" and u.path.endswith("/catalog.json"):
        return route.abort()
    assert u.netloc == "local.invalid"
    f = (root / u.path.lstrip("/")).resolve()
    if f.is_dir():
        f /= "index.html"
    assert f.is_relative_to(root) and f.is_file(), f.name
    route.fulfill(path=f)


def run(b, engine, width):
    errors = []
    page = b.new_page(viewport={"width": width, "height": 975}, service_workers="block")
    page.set_default_timeout(22000)
    page.route("**/*", respond)
    page.on("pageerror", lambda e: errors.append(type(e).__name__))

    def fits():
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

    try:
        page.goto(site + "#" + params)
        page.locator("#tool").wait_for()
        fits()

        def parsed(selector):
            tag = page.locator(selector + ' a[href^="gguf-diff/"]')
            href = tag.get_attribute("href")
            assert url.parse_qs(url.urlsplit(href).fragment) == {
                "a": [pair[0]],
                "b": [pair[1]],
            }
            return url.urljoin(site, href)

        pin_link = parsed("#comparison")
        assert page.locator('.guide-list a[href="gguf-diff/index.html"]').count() == 1
        page.locator('[data-action="files"]').first.click()
        assert parsed("#dialog") == pin_link
        assert "--keep-free 20" in page.locator("#dialog").text_content()
        page.goto(pin_link)
        page.locator("#experts").click()
        assert "120 of 1,043" in page.locator("#matched").text_content()
        assert "MXFP4 × 91" in page.locator("#group-summary").text_content()
        assert page.url.endswith("&group=experts")
        page.locator("#search").fill("gate_exps")
        assert page.locator("#matched").text_content().startswith("40 of ")
        assert "gate_exps" not in page.url
        page.reload()
        page.locator("#tool").wait_for()
        assert page.locator("#category").input_value() == "experts"
        assert page.locator("#matched").text_content().startswith("120 of ")
        page.locator("#swap").click()
        assert (
            "MXFP4 × 120"
            in page.locator("#group-summary .group-row").first.text_content()
        )
        page.locator("#clear").click()
        assert page.locator("#group-summary").is_hidden() and "group=" not in page.url
        fits()
        assert not errors, errors
        print(engine, width, "links and results matched")
    finally:
        page.close()


with sync_playwright() as pw:
    for engine in sys.argv[1:] or ["chromium"]:
        b = getattr(pw, engine).launch()
        try:
            for width in (320, 1280):
                run(b, engine, width)
        finally:
            b.close()
