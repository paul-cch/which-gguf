#!/usr/bin/env bash
# Synthetic AVX2 comparison. Build after applying the four pinned patches.
set -euo pipefail
if [[ $# != 2 ]]; then
 echo "Usage: bash check.sh PATCHED_LLAMA_SOURCE NEW_TEST_DIR" >&2
 exit 2
fi
root="$(cd "$(dirname "$0")" && pwd)"
ops="$1/ggml/src/ggml-cpu/ops.cpp"
test -f "$ops"
test "$(sha256sum < "$ops" | cut -d' ' -f1)" = 4a3e20bcaa226001ae538315f8d25665bea1923f46eb78cafa23928cd656a1ac
mkdir -m 700 -- "$2"
sed -n '/^static void ggml_tb_decode_tile(/,/^}$/p' "$ops" > "$2/reference.h"
c++ -std=c++17 -O3 -mavx2 -mfma -Wall -Wextra -I"$2" "$root/check.cpp" -o "$2/check"
"$2/check" > "$2/timing.csv"
cat "$2/timing.csv"
