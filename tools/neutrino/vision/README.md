# Image input on Neutrino-2 Trellis

The [Inkling 2 Mini Q8_0 projector](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/blob/0bdc580634ceac4c4d921f452777bf44228de9af/mmproj-Inkling-2-Mini-Q8_0.gguf) worked with the [5.23 GB Trellis conversion](https://huggingface.co/paulccg/Neutrino-2-Trellis) of [Neutrino-2 by Fermion Research](https://huggingface.co/FermionResearch/Neutrino-2). It needs the **custom Linux CPU build**. If you have those weights already, the extra model file is 345,910,944 bytes.

[See all 16 pictures and the four text-only replies](https://paul-cch.github.io/which-gguf/neutrino-cpu/vision/) · [Get the small Python runner](https://github.com/paul-cch/which-gguf/releases/download/neutrino-vision-v1.0.0/neutrino-image.pyz) · [Raw results](../../../data/neutrino-2/vision.json)

Powered by Neutrino, Fermion Research

## Set up

Use Linux x86-64 on a CPU with AVX2, FMA, F16C and SSE4.2, glibc 2.34 or later, libstdc++, libgomp and Python 3.10+. Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) for the downloads. The Python runner uses the standard library. Check the [Fermion Community License 1.1](../../../data/neutrino-2/LICENSE.md) and [upstream attribution](../../../data/neutrino-2/NOTICE) before downloading. Keep private images on a computer you trust.

**If you already use Trellis**, open the extracted `neutrino-linux-avx2` directory. Skip this first block. Set `export MODEL=/path/to/Neutrino-2-Trellis.gguf` if the GGUF is elsewhere.

**For a fresh install**, start in an empty directory on a machine with room for both GGUFs (5.58 GB combined, rounded up), the programs and your normal workload. A machine that pages weights in from disk can be very slow. Check the CPU build before fetching the weights.

```sh
set -e
base=https://github.com/paul-cch/which-gguf/releases/download/neutrino-cpu-v1.0.0
curl -fLSs "$base/neutrino-linux-avx2.tar.gz" -o neutrino-linux-avx2.tar.gz
echo 'e312ec58e9b497160d05183deb51bad8f2deb74790af8ab40c334791da787f8b  neutrino-linux-avx2.tar.gz' | sha256sum -c -
tar -xzf neutrino-linux-avx2.tar.gz
cd neutrino-linux-avx2
./neutrino --version
hf download paulccg/Neutrino-2-Trellis Neutrino-2-Trellis.gguf --revision v1.0 --local-dir .
```

Get the Python runner and the original projector from ggml-org. If you have this exact projector already, skip the last line and pass `--projector /path/to/file.gguf` on each call.

```sh
set -e
release=https://github.com/paul-cch/which-gguf/releases/download/neutrino-vision-v1.0.0
curl -fLSs "$release/neutrino-image.pyz" -o neutrino-image.pyz
echo 'b362c002f6a278d934c506538486daedbe2840f3fb5ed35e2544094bcb4618bb  neutrino-image.pyz' | sha256sum -c -
hf download ggml-org/Inkling-2-Mini-GGUF mmproj-Inkling-2-Mini-Q8_0.gguf --revision 0bdc580634ceac4c4d921f452777bf44228de9af --local-dir .
```

## Run a picture

```sh
python3 -I neutrino-image.pyz --example 9
```

Example 9 contains the digits **583**. Each launch reads and verifies both GGUFs. Try `--check` for verification alone. Each launch uses a private Unix socket inside a temporary directory, sends image bytes directly to the local server and shuts it down on exit. The runner opens no TCP port and downloads nothing. The model never sees the path or filename.

Try a trusted local PNG or JPEG up to 8 MiB. Replace the filename and question as needed.

```sh
python3 -I neutrino-image.pyz ./photo.jpg 'What do you see?'
```

For example, `--threads 4 --max-tokens 64` changes the thread count and output limit for your own picture. Defaults are two threads and a 128-token reply limit. The bundled examples have fixed prompts and a 12-token limit. The runner expects the CPU package in the current folder unless you set `--bundle`. Use `--model` to override `MODEL`. You can inspect the complete [server arguments and request format](image.py).

## What did the pictures change?

The model returned the expected answer on **16 of 16** images. All 16 image replies stopped before the token cap.

| Task | Correct with an image | Without the image |
| --- | ---: | --- |
| Square color | 4/4 | `I don't have access to any image or visual context` (capped) |
| Black shape | 4/4 | `The user asks "What shape is shown?" but no` (capped) |
| Three digits | 4/4 | `The image you provided does not contain any visible digits. If` (capped) |
| Tallest bar | 4/4 | `I don't have access to a chart or image,` (capped) |

The gallery shows the exact replies, including any that reached the 12-token limit. Each no-image entry comes from **one separate call** with that group’s question. Those four calls have no target and contribute nothing to the image score.

We drew all 16 pictures at 192 × 192 pixels. We kept the wording fixed within each group of four and provided no choices, previous messages or filenames. Each group has four distinct answers. The first feasibility check used two colored circles. We chose the images, prompts, order, decoding settings and scoring rule for this set before running the 16 cases. The two pilot answers are excluded.

The test used a Linux x86-64 CPU, two threads, F16 keys and values, a 2,048-token context, a 256-token image cap and greedy decoding with seed 42. Every response reported zero cached tokens. We trimmed outer whitespace and ignored case. Extra punctuation counts as a miss. These are large digits, plain shapes and simple charts. This test says little about detailed documents or general vision quality. It covers the Trellis file with the specified projector and CPU build. We did not test the original Fermion runtime, CUDA or the separate Q5_0 conversion with this projector.

## Separate JPEG check

We also tried four small JPEGs from the [NASA Image and Video Library](https://images.nasa.gov/). We gave the model the same four choices each time. The Mars image is a printable map. Each picture ran in a fresh process with a 12-token reply limit. We kept these four calls separate from the 16 drawings.

| Original JPEG | Credit | Pixels | Reply |
| --- | --- | --- | --- |
| [Earth from Apollo 17](https://images-assets.nasa.gov/image/as17-148-22727/as17-148-22727~small.jpg) | NASA, Apollo 17 crew | 640 × 640 | `Earth` |
| [Near side of the Moon](https://images-assets.nasa.gov/image/PIA00302/PIA00302~small.jpg) | NASA/JPL/USGS | 640 × 640 | `Moon` |
| [Printable map of Mars](https://images-assets.nasa.gov/image/PIA02992/PIA02992~small.jpg) | NASA/JPL/USGS | 640 × 314 | `Mars` |
| [Saturn from Voyager 2](https://images-assets.nasa.gov/image/PIA01364/PIA01364~small.jpg) | NASA/JPL | 512 × 640 | `Saturn` |

To repeat one, save a linked JPEG as `object.jpg` in the CPU package directory. The [JPEG record](../../../data/neutrino-2/vision-jpeg.json) includes the source URLs, SHA-256 digests, exact replies and stop reasons.

```sh
python3 -I neutrino-image.pyz --json --max-tokens 12 ./object.jpg 'Which object is shown, Mars, Saturn, Earth or Moon? Reply with just one word.'
```

## Repeat the test

Choose an unused filename. The full set can take a long time on CPU.

```sh
python3 -I neutrino-image.pyz --suite --json > my-vision.json
```

Open [Compare your CPU run](https://paul-cch.github.io/which-gguf/neutrino-cpu/vision/#compare) or save [the offline HTML](https://github.com/paul-cch/which-gguf/releases/download/neutrino-vision-v1.0.0/neutrino-vision.html) and select the JSON. Both versions read it locally. The comparison checks the model, projector, CPU bundle and fixture digests recorded in the report, then checks the row order, prompt lengths and answer flags. You can also read the JSON directly. Output token counts include special tokens.

The [fixture manifest](../../../docs/neutrino-cpu/vision/cases/cases.json) records the prompts, expected answers and image hashes. The [result file](../../../data/neutrino-2/vision.json) contains the text, stop reasons and token counts reported by the server, plus SHA-256 for each compact JSON request body. It omits generated request IDs and machine paths.

To check the results without any model weights, run these commands from the project root or the extracted `neutrino-vision-source` directory. Use new paths for the two outputs.

```sh
python3 -I tools/neutrino/vision/test_image.py
python3 -I tools/neutrino/vision/viewer.py --offline check-vision.html
python3 -I tools/neutrino/vision/bundle.py check-image.pyz
sha256sum check-image.pyz
```

[`viewer.py`](viewer.py) rebuilds the request bodies and checks their hashes and every match flag. That verifies the published record without repeating inference. The runner bundles the supplied PNGs. To draw them again, use `python3 -I tools/neutrino/vision/pictures.py new-pictures` with Pillow 13.0.0, FreeType 2.14.3 and DejaVu Sans Bold. Other font or PNG builds can produce different bytes.

## Origin and terms

[Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini) published Inkling 2 Mini. The projector is from [ggml-org](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af). The [CPU package](https://github.com/paul-cch/which-gguf/tree/neutrino-cpu-v1.0.0/tools/neutrino/packed) combines llama.cpp with Daniel Oliveira’s packed decoder and our Linux AVX2 changes. This test adds no changes to the GGUFs.

The [Fermion Community License](../../../data/neutrino-2/LICENSE.md) governs Neutrino-2 and its derivatives, with registration and eligibility rules for commercial use and restrictions on using the materials, outputs and activations to train or improve other models. The [Apache 2.0 terms](../../../data/neutrino-2/LICENSE-APACHE-2.0.txt) apply to the original model. The Python tool and example drawings use the project’s [MIT license](../../../LICENSE). The tool archive contains no weights.
