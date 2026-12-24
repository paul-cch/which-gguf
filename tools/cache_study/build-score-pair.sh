#!/usr/bin/env bash
# Build the original and the proposed evaluator with the same b13638 headers and libraries.
set -eu -C -o pipefail
export LC_ALL=C
ulimit -c 0
src=$(realpath "$1")
lib=$(realpath "$2")
proposal=$(realpath "$3")
dest=$(realpath -m "$4")
test "$(git -C "$src" rev-parse HEAD)" = cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4
git -C "$src" diff --quiet HEAD -- common ggml/include include tools/perplexity/
check_source(){
  printf '%s  %s\n' "$1" "$2" | sha256sum --check --quiet
}
check_source 46a17685be442eee7e5d2e38ac6ee597d77577339aebd7ce97da4c41b1c8c7f4 "$src/tools/perplexity/main.cpp"
check_source 393eebf0974352aa5906aaef5051d1350090492b9102c60c1ce75b1aec65bd24 "$src/tools/perplexity/perplexity.cpp"
check_source e5a52a403fb668993a048400585fc1ab432f2f241cf311fbacd2f42c7fd8e54c "$proposal"
mkdir "$dest"
for tool in original streaming; do
  file="$src/tools/perplexity/perplexity.cpp"
  if [ "$tool" = streaming ]; then file="$proposal"; fi
  "${CXX:-g++}" -std=c++17 -O2 -DNDEBUG -pthread -I"$src/include" -I"$src/ggml/include" -I"$src/common" -I"$src/vendor" \
      "$src/tools/perplexity/main.cpp" "$file" -L"$lib" -lllama-common -lllama -lggml -lggml-base -o "$dest/$tool"
  sha256sum "$dest/$tool"
  env -i PATH=/usr/bin:/bin HF_HUB_OFFLINE=1 LC_ALL=C LD_LIBRARY_PATH="$lib" GGML_BACKEND_PATH="$lib/libggml-cpu-haswell.so" "$dest/$tool" --version
done
