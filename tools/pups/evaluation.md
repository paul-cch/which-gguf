# Comparing two Pack of Pups GGUFs

Can a 16 GB version of [Loyal’s Pack of Pups](https://huggingface.co/LoyalAI/Pack-of-Pups/tree/0fd0bfd5114e9bb85a1423a2908c6eac22ccdc66) run with unmodified llama.cpp? How do its predictions compare with an existing [18.64 GB Q2_K conversion](https://huggingface.co/Hugme06/Pack-of-Pups-GGUF/tree/364d0f8aa8e71092dfddc8c2fe13369fb9beda31)?

This is the plan for the first inference tests. It compares two complete releases. Hugme06 started from a separate ternary repack. The new build starts from the compressed Loyal checkpoint, quantizes routed experts with IQ2_XS and IQ2_S and uses mixed precision for shared projections. The source revisions, rounding and other conversion choices can differ too. A difference in the results cannot be attributed to a single quantizer.

## Next-token predictions

1. Use unmodified CPU libraries from [llama.cpp b13638](https://github.com/ggml-org/llama.cpp/releases/tag/b13638) on Linux x86-64. Keep one sequence, four threads, a 2,048-token context, batch 512, microbatch 128, F16 KV, Flash Attention, memory mapping and automatic lazy loading. Turn weight repacking off. Check 55,518,065,792 tensor entries including a 4,480,100,352-byte lazy lookup table on both loads.
2. Use the same [WikiText-2 raw test split](../cache_study/README.md#data-credit) and [sampling code](../engram/predict.cpp) as the smaller-table experiment. Tokenize the whole split without adding or parsing special tokens. From each of 16 equal sections take the first 512 tokens, with a fresh context each time. Use the actual preceding text. Check that the input IDs are identical for both files. Score each following token after prefixes of length 256 through 511 inclusive, for 4,096 predictions per model.
3. The primary measure is the ratio of perplexities on these positions, mixed IQ2 divided by Q2_K. Compute the difference in mean negative log probability of the actual next token, in nats, then exponentiate. A ratio above one favours Q2_K. Report each model’s perplexity, the number of windows favouring each and the number of top choices matching the text.
4. Also report the number of top choices that changed and mean forward KL divergence in both directions. Each row of the CSV stores KL from the other model’s probability distribution to the named model’s distribution. Use the full 248,320-token vocabulary. Keep all 16 windows and weight every prediction equally. Neither file is a full-precision reference.

WikiText-2 was introduced by Merity et al. in [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843). The source is text by Wikipedia contributors under CC BY-SA 3.0 and GFDL terms. The public measurements exclude the text, token IDs and logits.

## Chat and function calls

Run a fresh stock llama-server for each model, on a private Unix socket. Use the same CPU settings as above. Turn off warmup, prompt caching and thinking. Send the six requests in [evaluate.py](evaluate.py) in order, one user message per request, greedy decoding, seed 44 and a limit of 96 output tokens.

- Check arithmetic, verbatim copying and a French question against exact answers after trimming outer whitespace.
- Check a sorted array by parsing the entire reply as JSON.
- Offer two functions for the weather and inventory prompts. Use automatic tool selection. Require exactly one call, the expected function name, the exact JSON arguments and the correct finish reason. Never execute a call.

Keep all outcomes, including errors in formatting. Record the server process’s Linux resident memory high-water mark after these six requests. File size, CPU buffer allocations and peak resident memory answer different questions. Most lookup rows may never be touched by short requests. These probes cannot establish long-context reliability, throughput, general chat quality, training-set independence or memory use on a phone or GPU.

## Reproduce

The [evaluation runner](evaluate.py) checks all seven file hashes and the test text before scoring. The Q2_K reference uses the four parts at the revision above. The manifest for the mixed file and exact commands will accompany the measurements. The [small unit tests](test_evaluate.py) use known probabilities to check the direction of both KL scores, top choices and loss. They also check that the scorer rejects different input tokens, extra prose and incorrect tool calls.
