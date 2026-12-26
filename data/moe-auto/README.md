# Automatic expert cache measurements

[Explore the runs](https://paul-cch.github.io/which-gguf/moe/auto/) · [Reproduce the study](../../tools/moe/auto/#reproduce) · [Download the CSV](https://github.com/paul-cch/which-gguf/releases/download/moe-auto-v1.0.0/expert-cache-plans.csv)

## What is in plans.csv?

One 8,192-token text plan for each of 614 GGUF builds. Each plan used llama.cpp b13638 on a Linux CPU with Mesa lavapipe, Q8_0 keys and values, one slot, two threads, Flash Attention, `--cpu-moe -ngl all --fit off --fit-target 256 --no-repack`. The starting batch was 2,048 and microbatch 512. The 8 NemoChonk builds kept a fixed microbatch of 512 after a larger trial failed on this driver.

These are memory estimates from sizing files with the model’s tensor shapes. They contain no measurements of GPU speed, answer quality or peak usage. The 482 successful cache requests and 132 cases with no room describe this run. Available memory varied between files. Use the paired comparisons within a row. A larger cache in one row doesn’t tell you which build is better.

| Column | Meaning |
| --- | --- |
| `build`, `revision`, `architecture` | Hugging Face repository and quantization label, pinned model commit and GGUF architecture |
| `status` | `picked` for a cache selection, `no_room` for a rejected allocation |
| `fixed_ubatch`, `after_ubatch` | Explicit microbatch override if any, then the microbatch used in the final plan |
| `before_free_mib`, `after_free_mib` | Available device memory at two readings, rounded down to whole MiB. Subtracting these values does not measure usage |
| `request_bytes`, `printed_mib` | Budget chosen by the fitter, then the integer in its “same as” line |
| `context_delta_bytes` | Device context allocation with the exact request minus the allocation with the printed request |
| `changed_bytes`, `changed_printed_mib` | 1 if any component changed, 0 if all matched. The first comparison uses bytes and the second uses whole MiB |

Five groups of memory columns have the form `<plan>_<pool>_<component>_<unit>`. The pools are `device` and `host`. Each has `model`, `context` and `compute` components. The context column already includes the selected cache. One MiB is 1,048,576 bytes. Each printed component is rounded down independently.

| Plan | Source | Unit |
| --- | --- | --- |
| `before` | Initial server settings, no cache | bytes |
| `after` | Server fitter’s result, rechecked with the original budget when a cache was selected | bytes |
| `flag` | Standalone `llama-fit-params --moe-cache-fit --fit-print on` | MiB |
| `rounded` | Same settings as `after`, request rounded down to whole MiB | bytes |
| `manual` | Standalone planner with the printed cache request and selected microbatch | MiB |

Empty fields mean the comparison didn’t apply. The 132 rows with no cache have no replay. Among the 482 replays, 73 had different device context buffers. The other five components matched in all 482. Only 70 of the differences were visible at whole MiB.

## Other files

- [Inkling with CPU experts](inkling.json), [Inkling with default placement](unplaced.json), [Qwen4](qwen.json) and [NemoChonk](nemo.json) are separate local previews from the Linux kit. Their free memory readings differ from the CSV run. These are working examples for the web reader.
- [server-checks.json](server-checks.json) compares eight real server launches on a synthetic, zero-weight Qwen3 MoE fixture with the native helper. Each table lists the device first and host second. Columns give model, context, compute and total in whole MiB. `trial_rows_mib` contains intermediate trials, `after_mib` is the final estimate and `server_final_mib` is the breakdown after startup.
- [fixture.jsonl](fixture.jsonl) is a short excerpt from a separate start with the same fixture. It keeps the fitter and memory events, drops timestamps and shortens the driver name.
- [field-reports.json](field-reports.json) summarizes eight public hardware reports. Each entry links to the original post. Each pair uses the same machine but can differ in more than one setting. The figures come from the authors. I haven’t reproduced their speeds.

Original numerical data and compiled indexes are [CC0](../LICENSE.md). Project code and documentation are [MIT](../../LICENSE). Model and discussion authors retain their rights to their own work.
