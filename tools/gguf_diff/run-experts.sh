#!/usr/bin/env bash
# Run in a new directory. No model files or network required.
set -euo pipefail
set -C
umask 077
ulimit -c 0
cd -- "$(dirname -- "$0")"
case "${1:-}" in
  --check|--run) ;;
  *) echo 'Usage: bash run-experts.sh --check | --run' >&2; exit 2;;
esac
[[ "$#" = 1 ]] || { echo 'Expected one option' >&2; exit 2; }
[[ "$(uname -s -m)" = "Linux x86_64" ]] || { echo 'Requires Linux x86-64' >&2; exit 1; }
for flag in sse4_2 avx f16c fma avx2 bmi2; do
  awk -v flag="$flag" '/^flags[ \t]*:/ {
      seen++; if (!index(" " $0 " ", " " flag " ")) exit 1
    } END { if (!seen) exit 1 }' /proc/cpuinfo ||
    { echo "Missing or unknown CPU feature: $flag" >&2; exit 1; }
done
sha256sum --quiet --check SHA256SUMS
awk '/^MemAvailable:/ {found=1; if ($2 < 524288) exit 1} END {if(!found) exit 1}' /proc/meminfo ||
  { echo 'The check needs at least 512 MiB available.' >&2; exit 1; }
check=(env -i PATH=/usr/bin:/bin OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 ./expert-cpu)
if [[ "$1" = --check ]]; then
  exec "${check[@]}" --check
fi
for name in timings.csv validation.txt summary.json; do
  [[ ! -e "$name" && ! -L "$name" ]] || { echo "Already exists: $name. Extract a fresh copy." >&2; exit 1; }
done
echo 'Running 10,368 synthetic operations on one CPU thread.' >&2
"${check[@]}" --run >timings.csv 2>validation.txt ||
  { echo 'Run stopped. Check validation.txt. Discard incomplete timings.' >&2; exit 1; }
[[ "$(wc -l <timings.csv)" = 10369 ]] || { echo 'Incomplete timing log' >&2; exit 1; }
echo 'Open timings.csv in the expert CPU viewer. Float checks are in validation.txt.'
