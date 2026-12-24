# Run packed Loyal Puli 30B on NVIDIA

**Seeing `Checksum failed for README.md`?** The [current Puli release](https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/4050012f91e3fb088446b4938b4fbb3553564bc0) still lists the checksum of an earlier model card. We reproduced the error with the full packed checkpoint. [Prepare a separate run folder](#prepare-a-run-folder) to keep your 7 GB download. Loyal’s own checker passed all 72 files after this change.

You can also test dependencies and GPU operations before downloading the weights. We haven’t measured inference on a 12 GB card.

**Powered by Loyal Puli 30B by [Loyal](https://loyal.ai)**. These independent checks leave the model unchanged. Read the [license](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/LICENSE-NAL.txt) and [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/USAGE_POLICY.md) before use. Puli is intended for adults. Sections 10 and 11 cover attribution and restrictions involving Anthropic products.

## Before downloading weights

Use a trusted Linux environment with Python 3.11 or later. Run the following commands from this directory. The first uses only the standard library and prints disk space and the global cache reservation.

```sh
python3 -I check.py
```

For the hardware check, use a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) that supports your GPU and driver. Install compatible versions of [Triton](https://github.com/triton-lang/triton/tree/v3.9.0#compatibility), [Transformers with Muse Glimmer](https://huggingface.co/docs/transformers/en/model_doc/muse_glimmer) and safetensors in the same environment. Triton 3.9 targets NVIDIA compute capability 8.0 and up. Check that `nvidia-smi` sees the card first.

```sh
python3 -I check.py --gpu
```

This checks the imports, native BF16, a tiny Triton kernel, grouped-query attention and the two FlashAttention calls that [Loyal’s runner](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/fa.py) uses for decoding. A PyTorch upgrade can change those private calls. Use `--imports` instead to check the packages alone. The program fetches no models, runs no repository code and sends no results. PyTorch and Triton can create local caches.

## Optional test with Loyal’s own kernels

Review [packed_ops.py](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/packed_ops.py) before running this step. It needs one 1,788-byte source file. Skip the first command if you have the full repository already. The [Hub CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) is only needed for downloads.

```sh
hf download LoyalAI/Loyal-Puli-30B packed_ops.py --revision 4050012f91e3fb088446b4938b4fbb3553564bc0 --local-dir Puli
python3 -I matrix_test.py --gpu Puli/packed_ops.py
```

The test checks the source SHA-256, imports the verified bytes and uses small artificial matrices. It checks the ternary and 4-bit paths on one input row for decode and two rows for prefill. The first and last column carry the entire signal. This catches errors in the position of a trit, gain or nibble. A successful test still leaves attention at scale, all other model operations, performance and peak memory untested.

## Prepare a run folder

If you have the full pinned repository, skip the download. Otherwise start in a trusted directory with space for 6,998,527,378 bytes plus packages, caches and temporary files. Review the [upstream Python files](https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/4050012f91e3fb088446b4938b4fbb3553564bc0) before running them.

```sh
hf download LoyalAI/Loyal-Puli-30B --revision 4050012f91e3fb088446b4938b4fbb3553564bc0 --local-dir Puli
```

From the folder containing `Puli`, use an unused name for the second directory. This step uses only Python’s standard library. The source must be a complete copy of the exact release above. A folder from the CPU runner’s smaller download omits Python scripts and will fail this check.

```sh
python3 -I check.py --model-dir Puli --prepare Puli-checked
```

The tool checks two license files, the pinned manifest, the current README and all 71 remaining entries. It refuses unknown changes. It creates a fresh directory, copies the scripts and small files, and links the 55 packed data files and tokenizer back to the source. Keep the original in place. The only change to the list of expected hashes is for `README.md`. The unmodified list remains in `SOURCE-SHA256SUMS`. You can verify the new directory again with `python3 -I check.py --model-dir Puli-checked`.

We found the older README in [Loyal’s first model commit](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/ca1e3808fc3030ea87170bb30809b558a79d85ce/README.md). [The published manifest](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/SHA256SUMS) expects its digest, starting with `905a0059`. The [updated card](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/README.md) starts with `bdabbf40`. Both [chat.py](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/chat.py#L57) and the [vLLM unpacker](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/unpack.py#L11) check this file before loading weights. The test used the original checksum function in isolation, the published files it reads and a temporary Linux directory. [Read the verification record](verification.json).

## Run one short prompt

```sh
python3 Puli-checked/chat.py 'Why does ice float?' --strength low --prefill 128 --max-tokens 256
```

The command reports input tokens, reply tokens and peak PyTorch GPU allocation in decimal GB. Drivers and other processes can use more VRAM. A short token limit can cut off the reply before the final answer. Increase it gradually if there is room.

## What the token cap saves

With Transformers 5.27.1, the [original chat template](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/chat_template.jinja) included the date and produced 61 tokens for the prompt above in our check. Use the input count from your own run with `--prompt-tokens`.

[chat.py](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/chat.py#L60) caps the total at 131,072 tokens. [streaming.py](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/streaming.py#L60) reserves the global cache up front. Each token needs 13 full-attention layers × 2 tensors × 2 heads × 128 values × 2 bytes = 13,312 bytes.

| Reply limit | Reserved positions | Global cache |
| --- | ---: | ---: |
| 256 tokens | 317 | 4.02 MiB |
| 2,048 tokens | 2,109 | 26.77 MiB |
| Omitted | 131,072 | 1,664 MiB |

The other 39 layers use sliding windows. We exclude those, saved states, temporary expanded weights, CUDA and allocator overhead from the calculation. Reducing `--prefill` changes the chunk size for the prompt. It does not lower the global reservation. The combined size of the 55 packed data files (6,969,237,368 bytes including headers) gives a rough weight budget. Only a hardware run can confirm fit.

## Reproduce the CPU checks

We used x86-64 Linux, Python 3.12, PyTorch 2.16.0+cpu, Triton 3.9.0, Transformers 5.27.1, tokenizers 0.23.3 and safetensors 0.8.0. This environment verifies imports and can compile CUDA kernels offline. For actual GPU use you need CUDA PyTorch.

```sh
python3 -I check.py --imports
python3 -I matrix_test.py --interpret Puli/packed_ops.py
python3 -I matrix_test.py --compile Puli/packed_ops.py
```

The interpreter ran eight cases. FP32 matched all hand calculations. On the two ternary BF16 cases it truncated two values instead of rounding to nearest. The test checks the exact truncated or nearest result in the interpreter and requires nearest on CUDA. The compiler produced 32 binaries for the two kernels at four input widths and formats per target (SM 80, 86, 89 and 120). These are compilation checks. We did not run the binaries on NVIDIA hardware.

If you need an API for the packed files on a Linux CPU, see the [local server](../server/). [Loyal’s underdog server](https://huggingface.co/LoyalAI/underdog-llama-server) runs GGUF files on Apple silicon and cannot open this checkpoint. The vLLM route restores about 56 GB of weights.
