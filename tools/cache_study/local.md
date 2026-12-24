# Test a KV cache on your own GGUF

Try both ways of splitting the cache between eight and four bits before using a mixed cache for a long chat. The [stand-alone script](kv_check.py) runs llama.cpp three times with the same model and text. It uses Python 3.10 or later and the standard library. The test stays on your computer.

1. Choose a GGUF you already have and a local plain text file in a language you use. Start with about 2,000 words. Keep all parts of a split model together and select part one.
2. Use a trusted local `llama-perplexity` executable. We tested the [official Linux CPU build b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638). Put it on your PATH or add `--binary /path/to/llama-perplexity`.
3. Save [kv_check.py](https://raw.githubusercontent.com/paul-cch/which-gguf/main/tools/cache_study/kv_check.py) and run it from the same directory.

```sh
python3 kv_check.py model.gguf sample.txt
```

The default uses two CPU threads, two 512-token chunks and 510 scored predictions per setting. It tests F16/F16 first, then Q8_0/Q4_0 and Q4_0/Q8_0, keys first. A lower perplexity means the model gave the actual next tokens higher probability on average. A ratio of 1.01 means perplexity was 1% higher than with F16. Small differences can change direction with a new sample. Avoid comparing raw perplexities across different tokenizers.

To see all nine combinations use a longer sample, with at least 8,192 tokens for this command.

```sh
python3 kv_check.py model.gguf sample.txt --grid --context 2048 --chunks 4 --threads 4
```

Add `--no-repack` if you need to reduce the memory used when loading a large file. The machine still needs enough RAM for the model, F16 cache and evaluator. Start with a short context. These tests run sequentially with Flash Attention and CPU layers. The KV column sums the rounded MiB sizes of the cache buffers. Rotation matrices, recurrent state, model weights and compute buffers use more memory.

Use `--json` for aggregate results without paths or text. The script starts llama.cpp in offline mode and does not save its logs. It checks which formats actually loaded and stops if the log is incomplete or unrecognized. It also checks the size, timestamps and file identities throughout the run. It does not authenticate the model or executable. Use files you trust.

Some models require the same format on both sides. A mismatch message or an unsupported setting is a reason to keep your working configuration. For a test with a different version of llama.cpp, check that its output format and scoring method still match [b13638](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/tools/perplexity/perplexity.cpp).
