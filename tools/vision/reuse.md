# Can I reuse the same Qwen4 BF16 projector?

**Yes, for these [54 files](../../data/qwen4-projectors.csv).** You can keep the same projector when you switch between [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/mmproj-BF16.gguf) and [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/5b8788d17dd22efd7ba0b78c05ac2d02ce35a121/mmproj-Qwen4-35B-A3B-BF16.gguf) text models. All 334 vision tensors and the vision settings match. Unsloth’s header is 96 bytes longer. The 902,802,368 bytes after each header are identical.

[Compare two files or check your download in your browser](https://paul-cch.github.io/which-gguf/mmproj/)

Keep your existing BF16 projector and point llama.cpp’s `--mmproj` at it. If you have Unsloth’s file, use `--mmproj ./mmproj-BF16.gguf` in your vision command. The projector handles images. Some Qwen4 text builds also need a [separate n-gram shard](../engram/README.md), which the projector cannot replace.

This comparison covers particular revisions of Qwen4-35B-A3B projectors. Check the [file list](../../data/qwen4-projectors.csv) if you have a newer download or a renamed file. We haven’t tested each pairing in a running engine. F16 and Q8 files, other model sizes and other model families are outside this comparison. [Q8 can change answers on charts](chartqa.md).

## Check a file without an internet connection

From the repository root, use Python 3.11 or later. This command uses only the standard library. The checker reads the complete file, matches its size and SHA-256, then checks the header and [each named tensor](../../data/qwen4-projector-tensors.csv). It leaves the file alone.

```sh
python3 -IB tools/vision/projector_check.py /path/to/mmproj-BF16.gguf
```

Several repositories share the same file. A digest can identify the bytes in your copy, but it can’t tell you which repository you downloaded from. The browser uses the full file digest and length for a local file and accepts a known SHA-256 for a separate lookup. It never uploads the file or its name.

## Reproduce the comparison from one file

We searched the Hub on 24 December 2026 for `Qwen4-35B-A3B` with the GGUF filter, ordered by downloads. In the first 100 results we found 53 public, ungated repositories with a qualifying projector. We selected GGUF paths containing `mmproj` and `bf16` (case insensitive) or named `mmproj.gguf`, between 902,800,000 and 902,900,000 bytes. One repository provided two paths. This is a sample of similar-size files. It cannot establish that every BF16 projector is interchangeable.

| What we compared | Result |
| --- | ---: |
| Public file paths | 54 |
| Distinct full SHA-256 values | 34 |
| Tensor orders | 2 |
| Tensors per file | 334 |
| Matching named tensors | 334 |
| BF16 tensors | 110 |
| F32 tensors | 224 |
| Total tensor bytes per file | 902,802,368 |

1. We checked each pin against the repository’s published LFS digest and size. For each distinct file we read its header and compared the names, types, dimensions and byte offsets. The 52 files in order A share one tensor layout. Two files use order B, which moves 333 of the 334 tensors.
2. We streamed the pinned ISTA-DASLab and Magnitude files, one from each order, through SHA-256. We compared every tensor by name across the two streams. We also combined each of the 34 headers with the matching stream in memory. All 34 resulting file digests matched their Hub entries.
3. We repeated the check using only the [LM Studio file](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF/blob/bfb8d610311d828f233e15a756c7e99210ec1bf2/mmproj-Qwen4-35B-A3B-BF16.gguf) as a source of weights. The checker read 657,728 bytes of other headers, verified the tensor directories, read the local tensors in each required order and reconstructed all 34 full hashes.

The headers include descriptive metadata such as name, attribution and tags. Some also differ in license metadata, general file type or conversion details. The audit compares the encoded fields outside `general.*`, `brewery.*` and the metadata entry count, including all `clip.*` fields. The digest check still covers every byte of the header. Each model retains its own terms.

Use the commands below to repeat step 3 from any listed file. This mode makes range requests for 33 other headers. It stops if the server responds with a full file. On Linux, use a temporary directory on a filesystem that supports sparse files. The GGUF reader maps a temporary file with the original logical length and only the header written. The script processes one such file at a time and removes it afterwards.

```sh
uv run --no-project --python 3.12 \
  --with gguf==0.19.0 --with requests==2.34.2 python3 -IB tools/vision/projector_check.py \
  /path/to/mmproj-BF16.gguf --audit
```

We reproduced all 34 full hashes with [the published gguf 0.19.0 package](https://pypi.org/project/gguf/0.19.0/) and independently with [gguf-py from llama.cpp](https://github.com/ggml-org/llama.cpp/tree/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098/gguf-py). To rebuild the browser index after checking the data, run `python3 -IB tools/vision/projector_check.py --export`. The [JavaScript tests](../../tests/projectors.test.js) check all 2,916 ordered file selections, both layout maps and the distinction between a matching file and matching weights.
