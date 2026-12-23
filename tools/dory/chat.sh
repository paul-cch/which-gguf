#!/usr/bin/env bash
# Offline CPU chat using the Dory fork. The server calculator uses its own settings.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || ! -f "$1" || ! -r "$1" ]]; then
  echo 'Usage: ./chat.sh path/to/file.gguf [single-turn-prompt]' >&2
  exit 2
fi
if [[ "$(uname -sm)" != 'Linux x86_64' ]]; then
  echo 'Use Linux x86-64 or build the pinned source for your CPU.' >&2
  exit 1
fi
flags="$(awk '/^flags[ \t]*:/ {print; exit}' /proc/cpuinfo)"
for feature in sse4_2 avx avx2 f16c fma bmi2; do
  if [[ " $flags " != *" $feature "* ]]; then
    echo "Missing CPU flag: $feature. Build the pinned source for your CPU instead." >&2
    exit 1
  fi
done
dir="$(cd -- "$(dirname -- "$0")" && pwd)"
model="$(realpath -- "$1")"
extra=()
if [[ $# == 2 ]]; then
  extra=(--single-turn --simple-io --no-display-prompt -n 128 -p "$2")
fi
export HF_HUB_OFFLINE=1
exec "$dir/build/bin/llama-cli" --offline --fit off --load-mode mmap --no-repack \
  -m "$model" -ngl 0 -fa on -t 2 -tb 2 -c 4096 -b 512 -ub 512 -ctk f16 -ctv f16 \
  --override-kv 'dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:per_loop' \
  --jinja --reasoning off --temp 1 --top-p 0.95 --top-k 0 \
  --min-p 0 --repeat-penalty 1 "${extra[@]}"
