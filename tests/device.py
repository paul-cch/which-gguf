"""Exercise the self-contained viewer without any network access."""

import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "dist/llama-memory.html").as_uri()
REPORT = json.loads((ROOT / "data/device-checks.json").read_text())["results"][0]["report"]
LOG = """User prompt and /private/test/secret.gguf
| memory breakdown [MiB] | total free self model context compute unaccounted |
| - CUDA0 (private hardware) | 7168 = 2900 + ( 600 = 500 + 50 + 50) + 3668 |
| - Host | 994 = 463 + 448 + 82 |
| - CPU_REPACK | 596 = 596 + 0 + 0 |
"""


def exercise(browser, width):
    context = browser.new_context(viewport={"width": width, "height": 900}, offline=True)
    page = context.new_page()
    page.set_default_timeout(5000)
    errors, requests = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: requests.append(r.url))
    page.goto(PAGE)
    expect(page.locator("#bars strong")).to_have_count(2)
    expect(page.locator("#subtitle")).to_contain_text("no physical GPU")
    expect(page.locator("#bars")).to_contain_text("330 MiB")
    expect(page.locator("#best")).to_contain_text("-ngl all")
    page.locator("#use-best").click()
    expect(page.locator("#use-best")).to_be_hidden()
    expect(page.locator("#bars")).to_contain_text("1,220 MiB")
    page.locator("#unified").check()
    expect(page.locator("#bars strong")).to_have_count(1)
    expect(page.locator("#vram")).to_be_hidden()
    expect(page.locator("#bars")).to_contain_text("1,603 MiB")
    page.locator("#ram").fill("1")
    expect(page.locator("#bars .over")).to_have_text("579 MiB over budget")
    page.locator("#unified").uncheck()
    page.locator("#cpu-example").click()
    expect(page.locator("#bars")).to_contain_text("1,590 MiB")
    expect(page.locator("#unified-label")).to_be_hidden()
    page.locator("#log").fill(LOG)
    page.locator("#read").click()
    expect(page.locator("#log")).to_have_value("")
    expect(page.locator("#rows tr")).to_have_count(3)
    expect(page.locator("#bars")).to_contain_text("600 MiB")
    expect(page.locator("#reading")).to_contain_text("596 MiB")
    with page.expect_download() as downloaded:
        page.locator("#csv").click()
    csv = downloaded.value.path().read_text()
    assert "private" not in csv and "secret" not in csv and len(csv.splitlines()) == 4
    assert "CPU_REPACK,596,0,0,596" in csv
    page.locator("#file").set_input_files({
        "name": "local.json", "mimeType": "application/json", "buffer": json.dumps(REPORT).encode(),
    })
    expect(page.locator("#heading")).to_have_text("Planned memory")
    expect(page.locator("#rows tr")).to_have_count(len(REPORT["runs"][0]["rows"]))
    page.locator("#log").fill("Host 463 448 82")
    page.locator("#read").click()
    expect(page.locator("#error")).to_be_visible()
    transfer = page.evaluate_handle(
        "text => {const t=new DataTransfer();t.items.add(new File([text],'secret.log'));return t}", LOG
    )
    page.dispatch_event(".controls", "drop", {"dataTransfer": transfer})
    expect(page.locator("#error")).to_be_hidden()
    expect(page.locator("#rows tr")).to_have_count(3)
    page.locator("#clear").click()
    expect(page.locator("#personal")).to_be_disabled()
    expect(page.locator("#example")).to_have_value("software")
    page.goto(PAGE + "#repo=unsloth/Qwen3.5-9B-GGUF&quant=Q4_K_M&ctx=32768&kv=q8_0")
    expect(page.locator("#plan")).to_be_visible()
    command = page.locator("#command")
    assert "--context 32k --kv q8_0 --gpu-layers 0,8,16,all --json" in command.input_value()
    page.locator("#kv").select_option("q8_0/q4_0")
    assert "--kv q8_0/q4_0" in command.input_value()
    page.locator("#sweep").select_option("none")
    page.locator("#plan summary").click()
    page.locator("#pyz").check()
    assert command.input_value().startswith("python3 -I which-gguf-device.pyz unsloth/Qwen3.5-9B-GGUF")
    assert "--gpu-layers 0 --device none --offline --json" in command.input_value()
    page.goto(PAGE + "#pick")
    expect(page.locator("#heading")).to_contain_text("Glimmer")
    expect(page.locator("#expert-count")).to_have_text("26")
    expect(page.locator("#best")).to_contain_text("-ngl 26")
    expect(page.locator("#bars")).to_contain_text("6,100 MiB")
    expect(page.locator("#bars")).to_contain_text("6,897 MiB")
    assert "--kv q8_0/q4_0 --ram 12 --vram 6" in command.input_value()
    page.locator("#next").click()
    expect(page.locator("#bars")).to_contain_text("6,306 MiB")
    expect(page.locator("#bars")).to_contain_text("162 MiB over")
    page.locator("#use-best").click()
    page.locator("#vram").fill("0")
    expect(page.locator("#copy")).to_be_disabled()
    expect(command).to_have_value("")
    page.locator("#vram").fill("5.75")
    assert "--ram 12 --vram 5.75" in command.input_value()
    page.locator("#unified").check()
    page.locator("#save-pick").check()
    assert "--unified 12" in command.input_value() and "--vram" not in command.input_value()
    assert command.input_value().endswith("--save fit.json")
    page.locator("#pick-budget").select_option("auto")
    assert "--pick" in command.input_value() and "--unified" not in command.input_value()
    page.locator("#save-pick").uncheck()
    page.locator("#pyz").uncheck()
    assert command.input_value().startswith('uvx --with "psutil>=5.9,<8"')
    page.goto(PAGE + "#repo=unsloth/Qwen3.5-9B-GGUF&quant=evil%3Brm&kv=secret&ctx=unsafe")
    expect(page.locator("#kv")).to_have_value("f16")
    assert "evil" not in command.input_value() and "unsafe" not in command.input_value()
    page.evaluate("Object.defineProperty(navigator,'clipboard',{value:undefined})")
    page.locator("#copy").click()
    expect(page.locator("#copy")).to_have_text("Selected for manual copy")
    assert command.evaluate("el => el.selectionEnd - el.selectionStart === el.value.length")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not [r for r in requests if r.startswith(("http:", "https:"))]
    assert not errors, errors
    context.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width in (1440, 390, 320):
            exercise(browser, width)
            print("Offline device check passed at", width, "px")
        browser.close()
