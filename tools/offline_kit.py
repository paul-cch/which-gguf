"""Bundle the browser tools together, including links between local pages."""

from __future__ import annotations

import zipfile

from device_site import render
from moe.replay.page import offline as replay
from nanbeige.bundle import build as nanbeige
from offline import ROOT, build

README = """Which GGUF? Offline browser tools

Extract the whole folder, then open which-gguf.html in a current desktop
browser. Keep the twelve HTML files together. No installation or server is
required.

1. which-gguf.html finds a model for your memory budget. Paste a public
   Hugging Face link, filename or -hf argument. Select File sizes and
   hashes to check the saved catalog even when there is no memory plan.
   Choose Share, then Model card for a Markdown memory table. You can
   include a single file, your comparison or all indexed builds in a repo.
2. check-gguf.html reads local GGUF headers. Select all parts together.
   This tool requires WebAssembly memory64. Choose Check GPU split for
   a command to use with a separate copy of which-gguf-device.pyz and
   llama-fit-params. Open the saved fit.json in llama-memory.html.
3. mtp.html checks for prediction weights and separate drafts.
4. vision.html compares image projectors.
5. llama-memory.html reads llama.cpp memory reports.
6. kv-cache.html compares key and value formats and their memory costs.
7. context-length.html finds the longest planned window for chat or scoring.
8. moe.html compares RAM and VRAM with the expert weights on the CPU.
9. mac.html compares different amounts of unified memory on Apple silicon.
10. qwen4-experts.html compares CPU expert layers on two reference devices.
11. nanbeige.html compares device layers and KV cache choices for Nanbeige 4.3.
12. moe-replay.html replays expert choices at different cache sizes. Try the
    two Inkling examples or open a llama.cpp MCT1 trace from your machine.

The calculators use a saved snapshot. Local files and logs stay on your
device. Choose the inspector's public URL option only when online. Model
downloads, external guides and shared links also require internet access.
The estimates describe buffer allocations. Leave room for other programs,
the runtime and your operating system.

Source and updates at https://github.com/paul-cch/which-gguf
License notices are embedded in each page.
"""


def pages():
    _, device = render()
    yield "which-gguf.html", build("index.html", kit=True)
    yield "check-gguf.html", build("inspect.html", kit=True)
    yield "mtp.html", build("mtp/index.html", kit=True)
    yield "vision.html", build("vision.html", kit=True)
    yield "kv-cache.html", build("kv-cache/index.html", kit=True)
    yield "context-length.html", build("context-length/index.html", kit=True)
    yield "moe.html", build("moe/index.html", kit=True)
    yield "mac.html", build("mac/index.html", kit=True)
    yield "qwen4-experts.html", build("moe/layers/index.html", kit=True)
    yield "nanbeige.html", nanbeige().replace(
        'href="https://paul-cch.github.io/which-gguf/"', 'href="which-gguf.html"'
    ).replace(
        'href="https://paul-cch.github.io/which-gguf/device/"', 'href="llama-memory.html"'
    )
    yield "moe-replay.html", replay().decode("utf-8").replace(
        'href="https://paul-cch.github.io/which-gguf/"', 'href="which-gguf.html"'
    ).replace(
        'href="https://paul-cch.github.io/which-gguf/moe/"', 'href="moe.html"'
    )
    yield "llama-memory.html", device.replace(
        'https://paul-cch.github.io/which-gguf/inspect.html', 'check-gguf.html'
    ).replace(
        'https://paul-cch.github.io/which-gguf/moe/layers/', 'qwen4-experts.html'
    ).replace(
        'href="https://paul-cch.github.io/which-gguf/moe/"', 'href="moe.html"'
    ).replace(
        'href="https://paul-cch.github.io/which-gguf/moe/replay/#', 'href="moe-replay.html#'
    ).replace(
        'href="https://paul-cch.github.io/which-gguf/nanbeige/"', 'href="nanbeige.html"'
    ).replace(
        'href="https://paulccg-which-gguf.static.hf.space/"', 'href="which-gguf.html"'
    ).replace(
        'href="https://huggingface.co/spaces/paulccg/which-gguf"',
        'href="which-gguf.html"',
    )
    yield "README.txt", README


def main():
    out = ROOT / "dist/which-gguf-offline.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w") as archive:
        for name, contents in pages():
            entry = zipfile.ZipInfo("which-gguf/" + name)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, contents.encode())
    print(out.name, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
