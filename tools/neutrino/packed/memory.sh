#!/usr/bin/env bash
# After build.sh, compile the two additional CPU memory tools (no network).
set -euo pipefail
if [[ $# != 3 ]]; then
 echo 'Usage: bash memory.sh BUILD_FOLDER Neutrino-2-Trellis.gguf NEW_OUTPUT_FOLDER' >&2
 exit 2
fi
root="$(cd "$(dirname "$0")/../../.." && pwd -P)"
dir="$(cd -- "$1" && pwd -P)"
src="$dir/llama"
b="$dir/build"
test ! -e "$3"
test "$(git -C "$src" rev-parse HEAD)" = 1579b02545274244eb159d204218d8dfab37baf0
test "$(sha256sum < "$src/ggml/src/ggml-cpu/ops.cpp" | cut -d' ' -f1)" = e82e1dab8f9b8c49379acd244a56048b1ccd1d86fac4dde69af3cd57262f2b77
test "$(sha256sum < "$root/tools/planner.cpp" | cut -d' ' -f1)" = 92be13b70dbd2508cd42d32aebdc2c2bb086b752aaa03920792598140a9b5803
cmake --build "$b" --parallel "${JOBS:-2}" --target llama-fit-params
temp="$(mktemp -d)"
trap 'rm -f -- "$temp/planner.cpp" "$temp/planner"; rmdir -- "$temp"' EXIT
# v1.1.1 lacks this later metadata accessor. Omit only the unused header field.
sed 's/llama_model_lazy_size(model)/"unavailable"/' "$root/tools/planner.cpp" > "$temp/planner.cpp"
c++ -std=c++17 -O2 -Wall -Wextra "$temp/planner.cpp" -I"$root/tools" \
 -I"$src/include" -I"$src/src" -I"$src/ggml/include" -L"$b/bin" -Wl,-rpath,'$ORIGIN' \
 -lllama -lggml-base -o "$temp/planner"
LD_LIBRARY_PATH="$b/bin" OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 python3 -IB \
 "$root/tools/neutrino/packed/memory.py" "$b/bin/llama-fit-params" "$temp/planner" "$2" "$3"
