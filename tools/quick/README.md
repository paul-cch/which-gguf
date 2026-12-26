# Check a Hugging Face model before downloading it

[Open Quick check](https://paul-cch.github.io/which-gguf/quick/) and paste a public model or file link. The table shows up to eight context sizes and three KV cache formats for the same GGUF. You can also drag a link into the window.

Try `unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M` with **16 GiB RAM** and **3 GiB kept free**. At 128K, the F16 plan needs 20.43 GiB. Click **12.00** under Q8_0 and you have 1 GiB left after the reserve. Select **Details** to see how much goes to weights, context and work buffers.

[![Estimated CPU RAM at 128K for Qwen3 4B. F16 uses 20.43 GiB, Q8 uses 12.00 GiB and Q4 uses 7.50 GiB.](../../docs/quick/preview.png)](https://paul-cch.github.io/which-gguf/quick/)

## Offline file

Download [gguf-quick.html](https://github.com/paul-cch/which-gguf/releases/download/gguf-quick-v1.0.0/gguf-quick.html) and open it in a recent browser. The file includes the index, fonts and calculator. You can search and change settings offline. Opening the linked files, guides or full picker needs a connection.

To check the download on Linux, put [SHA256SUMS](https://github.com/paul-cch/which-gguf/releases/download/gguf-quick-v1.0.0/SHA256SUMS) in the same folder and run `sha256sum --check --ignore-missing SHA256SUMS`. Check that the output names the file you downloaded.

## Browser popup

Use this option if you often browse models in Chromium on a desktop. The popup uses the same snapshot as the HTML file.

1. Review the [manifest](manifest.json) and [popup code](../../docs/quick/app.js). Download [gguf-quick-chromium.zip](https://github.com/paul-cch/which-gguf/releases/download/gguf-quick-v1.0.0/gguf-quick-chromium.zip) and extract it to a folder you can keep.
2. Open `chrome://extensions`, turn on **Developer mode**, choose **Load unpacked** and select the folder containing `manifest.json`. If your browser blocks unpacked extensions, use the HTML file.
3. Open [Qwen3 4B on Hugging Face](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) and click **Which GGUF? Quick check** in the Extensions menu. Look for Q4_K_M and the 128K row. Try a link to part two of a split model to check the whole build.
4. To keep your device, RAM and reserve between visits, select **Details → Remember this hardware and reserve**. Clear the box to forget them. Remove the extension from `chrome://extensions` when you no longer need it.

The only requested permission is [activeTab](https://developer.chrome.com/docs/extensions/develop/concepts/activeTab). Clicking the icon gives the extension temporary access to the active tab. The popup reads its URL, drops the query and fragment, and compares the address to the bundled index. It does not read page content, modify the page, keep a list of visited URLs or run a background service. You can [check Chromium’s installation instructions](https://developer.chrome.com/docs/extensions/get-started/tutorial/hello-world#load-unpacked) or build the ZIP below.

## Share a plan

Choose a cell and click **Copy link**. The link includes the public repository, revision, build label, device, memory, reserve, context and cache type. Anyone with the link can see those settings. It omits the original search text and any query parameters on your input. Use public links only.

For a Hugging Face model card, use the link in Markdown. On sites that allow an iframe, choose **Share → Copy embed** and paste the HTML into the page. The embedded calculator loads its code and public data from GitHub Pages. It works at 320 pixels wide. **Files & command** opens the full picker. Loyal builds link to their own guides.

## How to read the table

- A check mark means the planned buffers fit in RAM after the reserve. Counts use the underlying bytes before rounding to GiB. **Largest fit** considers only the listed sizes. A dash means there is no plan for that combination.
- The number includes text model, context and work buffers. Allow extra room for runtime overhead, images, other applications and the operating system. [Check GPU placement separately](https://paul-cch.github.io/which-gguf/device/).
- A model page starts with an example build. A file link or `-hf owner/repo:label` selects the specified build. A filename can match several publishers. Select the repository to disambiguate it. A link to `main` uses the saved snapshot. For a pinned link, the revision must match.
- A memory estimate says nothing about answer quality or useful context length. [Compare actual answers with different KV formats](https://paul-cch.github.io/which-gguf/kv-choices/).

## Sources and build

The [main snapshot](../../GUIDE.md#method) from 23 December 2026 covers 2,185 builds. It supplies 46,032 CPU and 46,032 Apple M3 Metal plans. The M3 estimate includes a 2 MiB allowance for rounding the Metal and host totals. On 26 December we added 198 CPU plans from the [Loyal 6GB](../../docs/loyal-6gb/), [Puli](../puli/split/) and [Pack of Pups](../../docs/pack-of-pups/) checks. Nine additional builds have no M3 plans. Puli stops at its advertised 128K. Pack of Pups includes its entire lookup table, even when only some pages are resident.

The combined index contains 2,194 builds across 163 repositories. The 2,654 files include the parts of 201 split builds. [files.json](files.json) pins the additional files. The [data terms](../../data/LICENSE.md) and each model's license apply. The downloads contain no model weights.

From the repository root, use Python 3.11+ and a recent Node.js.

```sh
node --test tests/quick.test.js
python3 tools/quick/pack.py --out dist/quick
```

The build checks that [loyal.js](../../docs/quick/loyal.js) matches the saved CPU reports and that the Metal plans refer to the current catalog. To regenerate the CPU supplement after updating its inputs, run `python3 tools/quick/loyal.py` first. The ZIP includes the local scripts, data and license notices. Both downloads use the browser’s built-in gzip support.
