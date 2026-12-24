#!/usr/bin/env bash
# Run a local, downloaded GGUF in llama.cpp with the model's required credit.
set -euo pipefail
printf '%s\n' 'Based on Loyal Puli 1.5 by Loyal (https://loyal.ai). Converted to mixed Q4_K_M GGUF by Which GGUF?' >&2
model="${PULI_GGUF:-Loyal-Puli-1.5-30B-Q4_K_M.gguf}"
if [[ ! -f "$model" ]]; then
    echo 'Set PULI_GGUF to the path to the downloaded GGUF.' >&2
    exit 1
fi
exec "${LLAMA_CLI:-llama-cli}" -m "$model" --offline --no-repack --fit off -ngl 0 \
    -c 2048 -fa on -t 4 -tb 4 -b 512 -ub 128 --temp 0 --seed 44 \
    --chat-template-kwargs '{"reasoning_effort":"low"}' "$@"
