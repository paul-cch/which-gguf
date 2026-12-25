#!/usr/bin/env bash
# Neutrino-2 Q5_0, llama.cpp b13638 on a Linux CPU. Uses an existing local file.
set -euo pipefail

printf '%s\n' 'Powered by Neutrino, Fermion Research' >&2
model="${MODEL:-./Neutrino-2-Q5_0.gguf}"
if [[ "${1:-}" == --help || $# -gt 1 ]]; then
    echo "Usage: bash run.sh [--server | --verify | 'your question']"
    echo "Set MODEL to your local path. Default is ./Neutrino-2-Q5_0.gguf"
    exit 0
fi
if [[ ! -f "$model" || $(wc -c < "$model") -ne 18648080320 ]]; then
    echo 'Check MODEL. The Q5_0 file must be 18,648,080,320 bytes.' >&2
    exit 2
fi
if [[ "${1:-}" == --verify ]]; then
    expected=0b1dd56710478edb17abbafb4f6910cdfe23bdd2dc6a54c7a827ae4d5416ff88
    actual=$(sha256sum < "$model")
    if [[ "${actual%% *}" != "$expected" ]]; then
        echo 'The GGUF SHA-256 differs.' >&2
        exit 1
    fi
    echo 'The GGUF SHA-256 matches.'
    exit 0
fi
args=(--offline -m "$model" -ngl 0 --device none --fit off --no-warmup
      --no-repack --load-mode mmap -np 1 -c 2048 -b 512 -ub 128 -fa on
      -ctk f16 -ctv f16 -t 2 -tb 2 --reasoning off
      --chat-template-kwargs '{"add_generation_prompt":false}')
if [[ "${1:-}" == --server ]]; then
    exec llama-server "${args[@]}" --host 127.0.0.1 --port 8080 --cache-ram 0 --no-webui
fi
if [[ $# -eq 1 ]]; then
    exec llama-cli "${args[@]}" --simple-io --single-turn --temp 0 --seed 42 -n 128 -p "$1"
fi
exec llama-cli "${args[@]}" -n 512
