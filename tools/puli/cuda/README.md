# Run packed Loyal Puli 1.5 or 1.0 on NVIDIA

**Set a reply limit before you start.** On a 157-token prompt, Puli 1.5 reserves 13 GiB for its full-attention cache if you omit `--max-tokens`. With `--max-tokens 512` it reserves 8.49 MiB. This is one part of GPU memory. In a separate [Puli 1.5 test on one A100](../context/long.md#four-retrieval-tests-on-an-a100), peak PyTorch allocation rose from 7.952 GB at 2,048 input tokens to 21.242 GB at one million.

**Already have the weights?** Keep them. Current [Puli 1.5](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/tree/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4) and [Puli 1.0](https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/c3f0671a235f6a97c7be62a547ed7cb2117b607a) downloads need no README fix. If an earlier Puli 1.0 download stops at `Checksum failed for README.md`, [prepare a separate run folder](#prepare-a-run-folder). The checker recognizes that specific snapshot.

Powered by Loyal Puli 1.5 by [Loyal](https://loyal.ai) or Loyal Puli 30B by [Loyal](https://loyal.ai), according to the release. These independent tools leave the model unchanged. Read the [1.5 license](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/LICENSE-NAL.txt) and [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/USAGE_POLICY.md) or the [1.0 license](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/LICENSE-NAL.txt) and [usage policy](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/USAGE_POLICY.md). The models are intended for adults. Sections 10 and 11 cover attribution and restrictions involving Anthropic products.

## Before downloading weights

Use Python 3.11 or later on Linux. Run these commands from this directory or get [the checker and its SHA-256](https://github.com/paul-cch/which-gguf/releases/tag/puli-cuda-v0.3.0). The default check uses only the standard library. Choose one release. Without a model folder or version it assumes 1.0.

```sh
python3 -I check.py --release 1.5
python3 -I check.py --release 1.0
```

For a hardware check, use a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) that supports your GPU and driver. Install compatible versions of [Triton](https://github.com/triton-lang/triton/tree/v3.9.0#compatibility), [Transformers with Muse Glimmer](https://huggingface.co/docs/transformers/en/model_doc/muse_glimmer) and safetensors in the same environment. Triton 3.9 targets NVIDIA compute capability 8.0 and up. Check that `nvidia-smi` sees the card first.

```sh
python3 -I check.py --release 1.5 --gpu
```

This checks imports, BF16 support, a small Triton kernel and the two FlashAttention calls used by [Loyal’s runner](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/fa.py). A PyTorch upgrade can change those private calls. Use `--imports` instead for the packages alone. The checker fetches no models, runs no repository code and sends no results. PyTorch and Triton can create local caches. Passing the test cannot guarantee the whole model fits.

## Run one short prompt

Choose **one** of the two sections. Skip the `hf download` command if you have the full repository. You need about 7 GB free for the checkpoint plus room for packages, caches and temporary files. Use the [Hub CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) for downloads. Review Loyal’s Python files before running them. The CPU runner’s smaller download omits some of those files and cannot be used here.

### Puli 1.5

```sh
hf download LoyalAI/Loyal-Puli-1.5-30B --revision 0a1513241ed08e53fcc3e6695f7bb0b69249c4a4 --local-dir Puli1.5
python3 -I check.py --model-dir Puli1.5
```

The checker accepts the 71 entries in this revision and the 70 in the [first release](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/tree/a3a0fa4d2e87904e685058327d790f532a07efcf). Both have the same 55 packed weight files. The extra file is `puli_mlx.py`. If a previous checker rejected `SHA256SUMS`, update the checker and reuse your folder.

After the files pass, keep this credit visible when using [chat.py](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/chat.py).

```sh
echo 'Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)'
python3 Puli1.5/chat.py 'Why does ice float?' --strength low --prefill 128 --max-tokens 512
```

### Puli 1.0

```sh
hf download LoyalAI/Loyal-Puli-30B --revision c3f0671a235f6a97c7be62a547ed7cb2117b607a --local-dir Puli
python3 -I check.py --model-dir Puli
```

After the 72 listed files pass, use [the 1.0 runner](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/chat.py).

```sh
echo 'Powered by Loyal Puli 30B by Loyal (https://loyal.ai)'
python3 Puli/chat.py 'Why does ice float?' --strength low --prefill 128 --max-tokens 256
```

Both commands report input tokens, reply tokens and peak PyTorch GPU allocation in decimal GB. Drivers and other processes can use more VRAM. A short token limit can cut off the reply before the final answer. Increase it gradually if there is room.

## Prepare a run folder

Only use this step if the checker identifies the [older Puli 1.0 download](https://huggingface.co/LoyalAI/Loyal-Puli-30B/tree/4050012f91e3fb088446b4938b4fbb3553564bc0) and confirms that the other 71 entries match. Its [checksum list](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/SHA256SUMS) expects the [first model card](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/ca1e3808fc3030ea87170bb30809b558a79d85ce/README.md), so both `chat.py` and `unpack.py` stop at `README.md`. The [corrected upstream list](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/SHA256SUMS) already matches the new card.

From the parent of `Puli`, choose an unused directory outside it.

```sh
python3 -I check.py --model-dir Puli --prepare Puli-checked
python3 -I check.py --model-dir Puli-checked
```

The checker verifies the pinned list, both license files, the known replacement README and all remaining entries. It copies small files and creates 56 symbolic links to the weights and tokenizer. Keep the original in place. The only change in the new checksum list is the README entry. The original list remains in `SOURCE-SHA256SUMS`. The checker refuses unknown changes and existing destinations. After verification, use the new path.

```sh
echo 'Powered by Loyal Puli 30B by Loyal (https://loyal.ai)'
python3 Puli-checked/chat.py 'Why does ice float?' --strength low --prefill 128 --max-tokens 256
```

## What the token cap saves

With the date fixed to 24 December 2026 and low reasoning effort, the same prompt took 157 tokens in Puli 1.5 and 61 in Puli 1.0, including the template. Pass your own count with `--prompt-tokens`. Both versions reserve 13 layers × 2 tensors × 2 heads × 128 values × 2 bytes = **13,312 bytes per position**.

| Version | Reply limit | Reserved positions | Full-attention cache |
| --- | ---: | ---: | ---: |
| 1.5 | 512 | 669 | 8.49 MiB |
| 1.5 | Omitted | 1,048,576 | 13 GiB |
| 1.0 | 256 | 317 | 4.02 MiB |
| 1.0 | Omitted | 131,072 | 1,664 MiB |

Loyal advertises 131,072 positions for 1.5. We traced [500K and 1M inputs](../context/long.md) on CPU without computing answers. For a long prompt, `--prefill 2048` avoids processing part of each 2,048-token block twice. Smaller incoming chunks can still result in 2,048-token steps. The other 39 layers use sliding windows. We exclude those, saved states, temporary weights, CUDA and allocator overhead from the calculation. Reducing `--prefill` changes the chunk size for the prompt and leaves the global reservation unchanged. [Inspect the tensor shapes](../context/) or [try your own budget](https://paul-cch.github.io/which-gguf/loyal-puli-1-5/#cuda).

## Optional test with Loyal’s own kernels

Review [packed_ops.py for 1.5](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/packed_ops.py) or [1.0](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/packed_ops.py) before running this step. It needs one small Python file. Skip the download if you have the full repository.

```sh
hf download LoyalAI/Loyal-Puli-1.5-30B packed_ops.py --revision 0a1513241ed08e53fcc3e6695f7bb0b69249c4a4 --local-dir Puli1.5
python3 -I matrix_test.py --gpu Puli1.5/packed_ops.py
```

For 1.0 use `Puli/packed_ops.py` from the revision above. The test verifies the SHA-256, imports the checked bytes and uses small artificial matrices. It checks the ternary and 4-bit paths on one input row for decode and two rows for prefill. The first and last column carry the entire signal. This catches errors in the position of a trit, gain or nibble.

## Reproduce the CPU checks

We used x86-64 Linux, Python 3.12, PyTorch 2.16.0+cpu, Triton 3.9.0, Transformers 5.27.1, tokenizers 0.23.3 and safetensors 0.8.0. This environment verifies imports and can compile CUDA kernels offline. For actual GPU use you need CUDA PyTorch.

```sh
python3 -I check.py --release 1.5 --imports
python3 -I matrix_test.py --interpret Puli1.5/packed_ops.py
python3 -I matrix_test.py --compile Puli1.5/packed_ops.py
```

For each release the interpreter ran eight cases. FP32 matched all hand calculations. On the two ternary BF16 cases it truncated two values instead of rounding to nearest. The test checks the exact truncated or nearest result in the interpreter and requires nearest on CUDA. The compiler produced 32 binaries per release for SM 80, 86, 89 and 120. [See the verification record](verification.json). We did not run the binaries on NVIDIA hardware.

If you need an API for the packed files on a Linux CPU, see the [local server](../server/). [Loyal’s underdog server](https://huggingface.co/LoyalAI/underdog-llama-server) runs GGUF files on Apple silicon and cannot open this checkpoint. The vLLM route restores about 56 GB of weights.
