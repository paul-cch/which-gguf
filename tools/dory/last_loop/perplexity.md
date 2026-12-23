# Does the last-loop cache change short-text predictions?

## Results

We compared perplexity on the same 510 next-token predictions from WikiText-2. Lower is better on this passage. The two files have identical tokenizer fields. We used four loops for every run.

| Four loops | F16, per loop | F16, last loop | Q8_0, last loop | F16 last / per loop |
|---|---:|---:|---:|---:|
| Last Loop, 2.49 GB | 10.3592 | 10.3144 | 10.3327 | 0.9957 |
| maternion Q4_K_M, 2.76 GB | 10.2039 | 10.2389 | 10.2317 | 1.0034 |

Switching to the last-loop cache with F16 lowered perplexity by 0.43% on the 2.49 GB file and raised it by 0.34% on the 2.76 GB file. The larger file scored better at all three settings. Two short chunks of English text cannot tell us whether either file can recall details from a long conversation.

Compared with maternion at the same settings, the smaller file had 1.52% higher perplexity for per-loop F16, 0.74% higher for last-loop F16 and 0.99% higher for last-loop Q8_0. These comparisons change the weight quantization. The within-file ratios isolate the cache setting.

[Raw measurements, first-chunk scores, switches and checksums](../../../data/dory-last-loop/perplexity.json)

## Plan

We fixed these six comparisons before running the language-model test. We had already checked memory plans, a simple arithmetic prompt on the reference file and the reconstruction error of the new weights.

1. Use [maternion’s Q4_K_M](https://huggingface.co/maternion/Nemotron-Labs-Dory2.0-4B-GGUF/blob/0a514db9d094235f673cca9886a91377b44d1288/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf) and our Last Loop file. [perplexity.py](perplexity.py) pins both SHA-256 values and checks the raw content of all 13 tokenizer fields, including tokens, merges and BOS settings. Both files store four loops.
2. With each file, run four loops and F16 keys and values, first with a separate cache for each loop and then with only the last loop cached. The primary comparison is the ratio of last-loop to separate-cache perplexity **within each file**. A ratio above one means the model assigned lower geometric mean probability to the actual next tokens when using the smaller cache. Also run last-loop with Q8_0 keys and values. Compare the two files at each setting.
3. Use the unmodified [Dory evaluator](https://github.com/shan18/llama.cpp/blob/c7a2009584dce855eb7dece379010e89f1ceb521/tools/perplexity/perplexity.cpp#L491-L648) on Linux CPU. Set two threads, Flash Attention, memory mapping, no repacking, batch 256 and microbatch 128. Check that the loader applies each override and reports 15 attention caches for separate loops and six for the last loop.
4. Take the first two consecutive chunks of 512 tokens from the [WikiText-2 raw test file](https://huggingface.co/datasets/ggml-org/ci/tree/927b3642933080f1b0e811e2f916e14c292992f9). Use the default evaluator, which clears memory at chunk boundaries and handles the start token. In each chunk, the logits at positions 256–510 predict tokens 257–511, counting from zero. Report the first chunk and the cumulative perplexity over all 510 predictions per setting.

This short test can expose a large change on the same tokens. It cannot establish general language quality, long-context recall or chat accuracy. It uses two adjacent chunks of public English text. The positions are dependent and the models may have seen the text during training. Do not compare the absolute scores to models with other tokenizers.

## Reproduce

Run the [Dory build commands](../README.md#reproduce-the-grid) through the `unset` line in a fresh shell. Install the [Python dependencies](README.md#rebuild-from-nvidia-bf16) for the matching `gguf-py` package. Set `LAST` to the Last Loop GGUF and `REF` to the reference GGUF linked above. Stay in the project root and use that shell for the following commands.

```bash
cmake --build "$work/build" --target llama-perplexity -j 2
curl -fL https://huggingface.co/datasets/ggml-org/ci/resolve/927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip -o wikitext-2-raw-v1.zip
echo 'ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11  wikitext-2-raw-v1.zip' | sha256sum --check - &&
python3 -c 'from zipfile import ZipFile; from pathlib import Path; Path("wiki.test.raw").write_bytes(ZipFile("wikitext-2-raw-v1.zip").read("wikitext-2-raw/wiki.test.raw"))'
PYTHONPATH="$DORY_SRC/gguf-py" python3 tools/dory/last_loop/perplexity.py \
    "$DORY_BIN/llama-perplexity" wiki.test.raw "$LAST" "$REF" dory-ppl
```

The script checks the uncompressed text, both model files, evaluation settings and every completed subprocess before writing `dory-ppl/perplexity.json`. To continue after a stop between completed cases, add `--resume`. A partial log or unsuccessful exit blocks reuse.
