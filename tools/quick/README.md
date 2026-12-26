# Check a Hugging Face model before downloading it

[Open Quick check](https://paul-cch.github.io/which-gguf/quick/) and paste a public model or file link. The table shows up to eight context sizes and three KV cache formats for the same GGUF. You can also drag a link into the window.

Try `unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M` with **16 GiB RAM** and **3 GiB kept free**. At 128K, the F16 plan needs 20.43 GiB. Click **12.00** under Q8_0 and you have 1 GiB left after the reserve. Select **Details** to see how much goes to weights, context and work buffers.

[![Estimated CPU RAM at 128K for Qwen3 4B. F16 uses 20.43 GiB, Q8 uses 12.00 GiB and Q4 uses 7.50 GiB.](../../docs/quick/preview.png)](https://paul-cch.github.io/which-gguf/quick/)

## Offline file

Download [gguf-quick.html](https://github.com/paul-cch/which-gguf/releases/download/gguf-quick-v1.1.0/gguf-quick.html) and open it in a recent browser. The file includes the index, fonts and calculator. You can search and change settings offline. Opening the linked files, guides or full picker needs a connection.

To check the download on Linux, put [SHA256SUMS](https://github.com/paul-cch/which-gguf/releases/download/gguf-quick-v1.1.0/SHA256SUMS) in the same folder and run `sha256sum --check --ignore-missing SHA256SUMS`. Check that the output names the file you downloaded.

## Browser popup

Use this option if you often browse models in Chromium on a desktop. The popup uses the same snapshot as the HTML file.

1. Review the [manifest](manifest.json) and [popup code](../../docs/quick/app.js). Download [gguf-quick-chromium.zip](https://github.com/paul-cch/which-gguf/releases/download/gguf-quick-v1.1.0/gguf-quick-chromium.zip) and extract it to a folder you can keep.
2. Open `chrome://extensions`, turn on **Developer mode**, choose **Load unpacked** and select the folder containing `manifest.json`. If your browser blocks unpacked extensions, use the HTML file.
3. Open [Qwen3 4B on Hugging Face](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) and click **Which GGUF? Quick check** in the Extensions menu. Look for Q4_K_M and the 128K row. Try a link to part two of a split model to check the whole build.
4. To keep your device, RAM and reserve between visits, select **Details → Remember this hardware and reserve**. Clear the box to forget them. Remove the extension from `chrome://extensions` when you no longer need it.

The only requested permission is [activeTab](https://developer.chrome.com/docs/extensions/develop/concepts/activeTab). Clicking the icon gives the extension temporary access to the active tab. The popup reads its URL, drops the query and fragment, and compares the address to the bundled index. It does not read page content, modify the page, keep a list of visited URLs or run a background service. You can [check Chromium’s installation instructions](https://developer.chrome.com/docs/extensions/get-started/tutorial/hello-world#load-unpacked) or build the ZIP below.

## Share a plan

Select a cell and choose **Share**. Try the [128K Qwen3 example](https://paul-cch.github.io/which-gguf/quick/#repo=unsloth/Qwen3-4B-Instruct-2507-GGUF&quant=Q4_K_M&ctx=131072&memory=16&reserve=3&kv=q8_0&device=cpu&rev=a06e946bb6b655725eafa393f4a9745d460374c9).

- **Copy Markdown** gives you a table for a model card. It includes a link to the exact file revision, the runtime, any model credit and a link that reopens your settings. You can review it under **Preview the Markdown**.
- **Save PNG** writes a picture such as `Qwen3-4B-Instruct-2507-GGUF-Q4_K_M-CPU.png`. The picture shows which plans fit and marks the selected cell. [See the Qwen3 picture](https://github.com/paul-cch/which-gguf/releases/download/gguf-quick-v1.1.0/qwen3-4b.png).
- **Copy link** lets a reader change the settings. **Copy embed** gives you HTML for sites that allow an iframe. The embedded calculator loads its code and public data from GitHub Pages. It works at 320 pixels wide.

Use public model links only. The shared link includes the repository, revision, build label, device, memory, reserve, context and cache type. Anyone with the link can see those settings. The picture also shows your RAM and reserve. The exports leave out your original search and query parameters from pasted links.

## Compare the two Neutrino-2 files

At 8K with F16 cache, the CPU estimates are [5.51 GiB for Trellis](https://paul-cch.github.io/which-gguf/quick/#repo=paulccg/Neutrino-2-Trellis&quant=Trellis&ctx=8192&memory=16&reserve=3&kv=f16&device=cpu&rev=1ffaf9b3d2eb8e69c1c874052a2a0835ea418215) and [18.00 GiB for Q5_0](https://paul-cch.github.io/which-gguf/quick/#repo=paulccg/Neutrino-2-GGUF&quant=Q5_0&ctx=8192&memory=16&reserve=3&kv=f16&device=cpu&rev=8aaeaf1a9100830f8331da4108bc4924cbe7ecd7). Trellis needs the custom Linux AVX2 build. Q5_0 works in stock llama.cpp b13638. Choose **Compare both files** for all 126 plans, including different cache formats for keys and values. [See the Trellis picture](https://github.com/paul-cch/which-gguf/releases/download/gguf-quick-v1.1.0/neutrino-trellis.png).

Powered by Neutrino, Fermion Research.

## How to read the table

- A check mark means the planned buffers fit in RAM after the reserve. Counts use the underlying bytes before rounding to GiB. **Largest fit** considers only the listed sizes. A dash means there is no plan for that combination.
- The number includes text model, context and work buffers. Allow extra room for runtime overhead, images, other applications and the operating system. [Check GPU placement separately](https://paul-cch.github.io/which-gguf/device/).
- A model page starts with an example build. A file link or `-hf owner/repo:label` selects the specified build. A filename can match several publishers. Select the repository to disambiguate it. A link to `main` uses the saved snapshot. For a pinned link, the revision must match.
- A memory estimate says nothing about answer quality or useful context length. [Compare actual answers with different KV formats](https://paul-cch.github.io/which-gguf/kv-choices/).

## Sources and build

The [main snapshot](../../GUIDE.md#method) from 23 December 2026 covers 2,185 builds. It supplies 46,032 CPU and 46,032 Apple M3 Metal plans. The M3 estimate includes a 2 MiB allowance for rounding the Metal and host totals. On 26 December we added 198 CPU plans from the [Loyal 6GB](../../docs/loyal-6gb/), [Puli](../puli/split/) and [Pack of Pups](../../docs/pack-of-pups/) checks. These nine extra builds have CPU estimates only. Puli stops at its advertised 128K. Pack of Pups includes its entire lookup table, even when only some pages are resident.

Another 42 CPU estimates come from the [Neutrino-2 comparison](../../docs/neutrino-cpu/). Quick check uses the 21 matching key and value settings for each file. The CLI rounds the total down to a whole MiB. We add 1 MiB to cover that rounding and include it with the work buffers. These estimates cover text only.

The combined index contains 2,196 builds across 165 repositories. The 2,656 files include the parts of 201 split builds. [files.json](files.json) pins the additional files. The [data terms](../../data/LICENSE.md) and each model's license apply. The downloads contain no model weights.

From the repository root, use Python 3.11+ and a recent Node.js.

```sh
node --test tests/quick.test.js
python3 tools/quick/pack.py --out dist/quick
```

The build checks that [loyal.js](../../docs/quick/loyal.js) matches the saved CPU reports and that the Metal plans refer to the current catalog. To regenerate the CPU supplement after updating its inputs, run `python3 tools/quick/loyal.py` first. The ZIP includes the local scripts, data and license notices. Both downloads use the browser’s built-in gzip support.
