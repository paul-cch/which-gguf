# DeepSeek V4.1 Flash 1214 expert CPU comparison

What does it cost the CPU to multiply one token by six active expert matrices in each storage format? This is a synthetic operator benchmark. It excludes routing, attention, the Engram lookup, nonlinearities, output quality, disk I/O, model loading and most of the weights.

## Inputs

Use the [DeepSeek text configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json) and [Unsloth’s 1214 headers](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f). The 40 blocks each have three routed weights, with 384 experts per tensor and six active per token. For the gate and up projections, use six 5,120 by 2,304 matrices with a common input vector. For the down projection, use six 2,304 by 5,120 matrices with six separate input vectors. Use one token in each call. Every call touches 70,778,880 weight values. Keep only the six active experts in memory and give the operator a fixed permutation of their IDs. This omits bookkeeping for 378 inactive experts.

Use ggml’s CPU backend and its ordinary MUL_MAT_ID graph, one thread and no repacking. Generate one deterministic bank of 256 synthetic rows per shape. Quantize with ggml, using unit importance weights when required. Copy the bank with row offsets into distinct storage for each active expert. Use the same input values across formats in each shape. Do not fetch any model weights.

## Design

1. Compare MXFP4, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K, Q3_K and Q4_K. This covers all expert formats in Unsloth’s UD-Q2_K_XL, UD-Q3_K_XL and UD-Q4_K_XL builds, plus two conventional K formats for reference.
2. Check ggml’s row validation and compare sampled output rows with a separate float dot product using decoded weights and the original float input. Require finite outputs, a nonzero norm and relative RMS error below 0.05. This allows for the backend’s input quantization. Check stable output in every timed run.
3. Use a nine-treatment Williams design with reversed orders, twice per shape. Each format has 36 observations per shape. Run the entire graph, excluding construction, data generation, validation and output copying. Warm up each graph before timing.
4. Save process CPU nanoseconds and elapsed nanoseconds for all 648 calls. Report the median CPU time, the 25th and 75th percentiles and the median elapsed time. Compare formats using within-round ratios to Q3_K. Show each shape separately. Keep every valid observation, including preemption. Record faults, context switches, runtime digests and the CPU backend. Use a fresh output directory for each run.
5. The host can be shared. Process CPU time omits descheduling but can still reflect memory contention. Results describe one CPU backend and this specific synthetic load. They cannot establish a full-model speedup.
