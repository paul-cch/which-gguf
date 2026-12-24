# Does the four-bit format matter?

This follow-up uses the same files and text as the [nine-setting grid](mixed.md). I chose it after seeing that grid for SmolLM2 135M Instruct, Gemma 3 270M IT, Qwen3 0.6B and Qwen2.5 0.5B Instruct. The other two grids were still running. All results below will be exploratory. The same test tokens appear in each comparison.

On Qwen2.5 0.5B Instruct, changing just the keys from F16 to Q4_0 raised perplexity from 12.3161 to 112.6215. Changing just the values gave 12.3758. On Qwen3 0.6B the three readings were 15.8011, 62.9994 and 15.9452. SmolLM2 135M Instruct has the same 64-element attention heads as the smaller Qwen and showed a much smaller change. Use these three models for both checks.

## What can a user try at the same memory cost?

The [llama.cpp block layouts](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/ggml/src/ggml-common.h) store 32 Q4_0 or IQ4_NL numbers in 18 bytes. They use different sets of levels. Keep Q4_0 values and change only the keys to IQ4_NL. Compare the resulting perplexity to Q4_0/Q4_0 and confirm that the KV buffers match in size. Also try IQ4_NL on both sides.

At slightly higher memory costs, try Q4_1, Q5_0 and Q5_1 keys, each with Q4_0 values. Report every setting, including any that fail. For each model, identify the smallest measured KV allocation among the default-rotation settings with perplexity at most 1.02 times that model’s F16/F16 reading. Include all nine original settings. Two percent is a descriptive cutoff for this table. It says nothing about the difference a person might notice.

## Does disabling llama.cpp’s attention rotation change the result?

[This build](https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/llama-kv-cache.cpp#L393-L461) can apply a Hadamard transform when it quantizes keys or values. The default rotation sizes for Q4_0 keys were 64 for SmolLM2 and Qwen2.5, and 128 for Qwen3. The value rotation size was 64. F16 skipped the transform.

Set `LLAMA_ATTN_ROT_DISABLE=1` for six settings on each model. Check for zero rotation sizes in each log. Test Q4_0/F16 and F16/Q4_0 to isolate a single quantized side. Repeat Q8_0/Q4_0, Q4_0/Q8_0 and Q4_0/Q4_0. Run F16/F16 as a control. Compare each reading with the original setting. The main comparison is Q4_0/F16. If the F16 control moves, report it.

Use the official b13638 Linux CPU evaluator, two threads, Flash Attention, 512/128 batches and eight 2,048-token chunks throughout. Keep CPU repacking enabled. This adds 33 runs of 8,184 next-token predictions. The rotation switch changes both sides when both are quantized. The experiment cannot isolate an implementation defect or establish how the settings work on other hardware.
