#!/usr/bin/env bash
# Build the independent Neutrino-2 AVX2 runtime in a fresh directory.
set -euo pipefail
export LC_ALL=C SOURCE_DATE_EPOCH=1796342400 GIT_TERMINAL_PROMPT=0
umask 022
printf '%s\n' 'Powered by Neutrino, Fermion Research'
if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && "$2" != --reference ) ]]; then
 echo 'Usage: bash build.sh NEW_DIR [--reference]' >&2
 exit 2
fi
if [[ $(uname -sm) != 'Linux x86_64' ]]; then echo 'Use Linux x86-64.' >&2; exit 2; fi
for feature in sse4_2 avx avx2 fma f16c; do
 if ! grep -qw "$feature" /proc/cpuinfo; then echo "Missing $feature." >&2; exit 2; fi
done
for tool in git python3 cmake ninja c++ readelf sha256sum; do
 command -v "$tool" >/dev/null || { echo "Install $tool." >&2; exit 2; }
done
jobs="${JOBS:-2}"
[[ "$jobs" =~ ^[1-9][0-9]?$ ]] || { echo 'Set JOBS to an integer from 1 to 99.' >&2; exit 2; }
here="$(cd "$(dirname "$0")" && pwd -P)"
mkdir -- "$1"
dest="$(cd -- "$1" && pwd -P)"
src="$dest/llama"
build="$dest/build"
git -c core.hooksPath=/dev/null -c advice.detachedHead=false clone --no-local \
 --single-branch --no-tags --branch v1.1.1 --depth 1 -- \
 "${LLAMA_MIRROR:-https://github.com/ggml-org/llama.cpp.git}" "$src"
opts=()
if [[ -n "${PATCH_DIR:-}" ]]; then opts+=(--patches "$PATCH_DIR"); fi
python3 -IB "$here/prepare.py" "$src" "${opts[@]}"
bash "$here/check.sh" "$src" "$dest/check"
c++ -std=c++17 -O3 -mavx2 -mfma -Wall -Wextra "$here/check-nf.cpp" -o "$dest/check/nf"
"$dest/check/nf" > "$dest/check/nf.csv"
cat "$dest/check/nf.csv"
if [[ "${2:-}" != --reference ]]; then
 git -C "$src" apply --check --whitespace=error "$here/avx2.patch"
 cp "$here/trellis.h" "$here/nf.h" "$src/ggml/src/ggml-cpu/"
 git -C "$src" apply --whitespace=error "$here/avx2.patch"
 test "$(sha256sum < "$src/ggml/src/ggml-cpu/ops.cpp" | cut -d' ' -f1)" = e82e1dab8f9b8c49379acd244a56048b1ccd1d86fac4dde69af3cd57262f2b77
fi
cmake -G Ninja -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_C_FLAGS="-ffile-prefix-map=$dest=." -DCMAKE_CXX_FLAGS="-ffile-prefix-map=$dest=." \
 -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN' \
 -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF \
 -DGGML_CPU=ON -DGGML_OPENMP=ON -DGGML_BACKEND_DL=OFF -DGGML_VULKAN=OFF -DGGML_CUDA=OFF \
 -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=OFF \
 -DGGML_CCACHE=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
 -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_SUBPROCESS=OFF \
 -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build "$build" --parallel "$jobs" --target llama-cli llama-server llama-bench
bin="$build/bin"
c++ -O2 -Wall -Wextra -std=c++17 -ffile-prefix-map="$dest"=. -I"$src/include" -I"$src/ggml/include" \
 "$here/profile.cpp" -L"$bin" -Wl,-rpath,'$ORIGIN' -lllama -o "$bin/profile"
"$bin/llama-cli" --version
"$bin/llama-server" --version
if [[ "${2:-}" = --reference ]]; then
 echo "Compare the reference build using $bin/profile"
else
 python3 -IB "$here/bundle.py" "$src" "$bin" "$bin/profile" "$dest/neutrino-linux-avx2.tar.gz"
 echo "Extract $dest/neutrino-linux-avx2.tar.gz in a fresh directory."
fi
