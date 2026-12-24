# Can I reuse Unsloth’s IQ4_NL file with the ISTA DeepSeek builds?

Yes, for **DeepSeek V4.1 Flash 1214**. You can keep Unsloth’s standalone IQ4_NL file or part 5 of either UD-IQ1 build. Point llama.cpp at it with `--ple` and skip ISTA-DASLab’s 110.60 GB Engram download.

[Choose a build and get the command](https://paul-cch.github.io/which-gguf/coding-models/#memory=256&reserve=10&q=DeepSeek+GSQ&table=standalone) · [Compare IQ1_M and IQ1_S on coding tasks](https://paul-cch.github.io/which-gguf/coding-models/#memory=256&reserve=10&q=DeepSeek+GSQ&pair=ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF:IQ1_M) · [Check a file offline](table_check.py)

| ISTA-DASLab build | Fresh download | If you have the table | Files to fetch |
| --- | ---: | ---: | ---: |
| IQ1_S | 214.44 GB | 103.84 GB | 5 |
| IQ1_M | 231.63 GB | 121.04 GB | 5 |
| IQ2_XXS | 249.40 GB | 138.81 GB | 5 |

These are decimal GB. The new download still needs disk space. Leave room for temporary files. Reusing the table reduces the download and leaves the planned RAM unchanged.

## Pick the right file

For the three ISTA builds, download **all five numbered files**. Their part 5 contains main weights. Only the **Unsloth** files below provide the table on their own.

| Existing file | GGUF header | Split recorded in the header |
| --- | ---: | --- |
| [Unsloth standalone IQ4_NL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/d84dcdef7b153330554f89c54070152486b12b8f/engram/DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf_file) | 192 bytes | 1 of 1 |
| [Unsloth UD-IQ1_S part 5](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/d84dcdef7b153330554f89c54070152486b12b8f/UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00005-of-00005.gguf) or [UD-IQ1_M part 5](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/d84dcdef7b153330554f89c54070152486b12b8f/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00005-of-00005.gguf) | 192 bytes | 5 of 5 |
| [ISTA-DASLab IQ4_NL](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/blob/02631ea947c2548e52b520d72a8fe63d43804bf5/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf) | 320 bytes | 6 of 6 |

The two Unsloth part 5 files have the same whole-file SHA-256. The other headers differ. Each file contains a single `per_layer_token_embd.weight` tensor, 768,022,850 rows of 256 values in IQ4_NL. All **110,595,290,400 tensor bytes** match.

## Use it

In the [CPU picker](https://paul-cch.github.io/which-gguf/coding-models/#memory=256&reserve=10&q=DeepSeek+GSQ&table=standalone), enter your own memory budget, pick a build and choose the table you have. The Linux command checks the file with GNU `sha256sum` before requesting the five remaining files with `hf download`. Edit the first line if you moved the table. Use a path without commas because `--ple` accepts a comma-separated list.

Already have all five ISTA IQ1_S parts? This example assumes those parts are in the current folder and the standalone table is in `engram/`. Check the memory plan before starting a chat.

```sh
table='./engram/DeepSeek-V4.1-Flash-1214-engram-IQ4_NL.gguf_file'
llama-fit-params -m ./DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf \
  --ple "$table" --offline --fit-print on --fit off --repack \
  -ngl 0 -fa on -c 32768 -ctk f16 -ctv f16 -b 512 -ub 128 -t 2 -tb 2
```

llama.cpp [b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) recognizes a [table-only file](https://github.com/ggml-org/llama.cpp/blob/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/src/llama-model-loader.cpp#L648-L665) and allows its split number to differ. Leave the file and its header as they are.

## Check the data on your computer

Save [table_check.py](table_check.py). With Python 3.10 or later, pass any one file in the table above. For example, from the folder containing the Unsloth UD-IQ1_S directory, run

```sh
python3 -I table_check.py ./UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00005-of-00005.gguf
```

The checker reads your file once. It checks the header, then feeds the same data to three SHA-256 calculations, each starting with one of the published headers. All three results must match the [published file hashes](../../data/deepseek-iq4-payload.json). It uses the Python standard library, makes no network requests and writes no weights. Expect a long read on a slow disk.

## How we checked

1. We checked the headers and the full-file identifiers from the two pinned Hub revisions. For each comparison we aligned [Xet reconstruction terms](https://huggingface.co/docs/xet/download-protocol) by offset within the tensor. We counted a shared region only when the storage object, chunk range, length and starting offset all matched.
2. Against Unsloth’s standalone file, ISTA shared 110,296,036,555 bytes in 1,657 terms. We compared the remaining 299,253,845 bytes in seven ranges directly. The Unsloth part 5 file shared 110,481,303,955 bytes in 1,663 terms. We verified the remaining 113,986,445 bytes in five ranges, reusing two previously verified range hashes. The [coverage record](../../data/deepseek-iq4-payload.json) gives byte offsets and checksums. Together these checks cover the entire tensor. We tested the offline checker on small fixtures and verified its headers against the real files.
3. We ran `llama-fit-params` with the real headers and sparse files, keeping ISTA’s table out of the folder. All [216 combinations](../../data/deepseek-ple-reuse.csv) matched the [72 original plans](../../data/deepseek-ple-ista.csv) to the whole MiB printed by the tool. We varied the table path, the three builds, context from 2K to 256K and F16, Q8_0 and Q4_0 caches.
4. We checked the generated downloads with `hf download --dry-run`. The [OpenEvals launcher](https://github.com/NielsRogge/harbor-hf-jobs/blob/20ac2ffd2d1b90e51ede54630d1c822440e68c1b/harbor_hf/models.yaml#L513-L523) selects IQ4_NL. [ISTA’s own evaluation](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/discussions/4) used BF16. Those are different tests.

We haven’t run full DeepSeek inference. This comparison covers only the specific 1214 IQ4_NL files above. A different quantization, a different model release or a matching file size alone gives no such guarantee.
