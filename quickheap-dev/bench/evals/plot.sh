#!/usr/bin/env bash
# Usage: plot.sh OUTPUT.csv
# Builds the bench with avx2 and ffi (the competitors), copies the binary so
# a rebuild cannot change it mid-run, and runs the README plot sweep pinned to
# CPU ${BENCH_CPU:-3}. Writes OUTPUT.csv, the bench's stderr table to OUTPUT.log,
# start/end load to OUTPUT.load, and every 30 s the load and current heap to
# OUTPUT.loadlog.
# The FFI competitors need clang++ (on PATH or in CXX) for LTO objects that
# rust-lld can link.
set -euo pipefail

out=${1:?usage: plot.sh OUTPUT.csv}
cpu=${BENCH_CPU:-3}
mkdir -p "$(dirname "$out")"
out=$(cd "$(dirname "$out")" && pwd)/$(basename "$out")
# Cargo reads the toolchain and target-cpu=native from the working directory.
cd "$(dirname "$0")/.."

src=$(cargo build --release --example bench --features ffi --message-format=json-render-diagnostics |
    sed -n 's/.*"executable":"\([^"]*\)".*/\1/p')
bin=$(mktemp "${TMPDIR:-/tmp}/plot-bench.XXXXXX")
logger=
trap 'rm -f "$bin"; [ -z "$logger" ] || kill "$logger" 2>/dev/null' EXIT
install -m 755 "$src" "$bin"

log=${out%.csv}.log
: >"$log"
while sleep 30; do
    echo "$(date -u +%T) $(cut -d" " -f1 /proc/loadavg) $(tail -n1 "$log" | awk '{print $1, $2, $3}')"
done >"${out%.csv}.loadlog" &
logger=$!

echo "$(date -u +%FT%TZ) start $(cut -d" " -f1-3 /proc/loadavg)" | tee "${out%.csv}.load" >&2
taskset -c "$cpu" "$bin" >"$out" 2>"$log"
echo "$(date -u +%FT%TZ) end $(cut -d" " -f1-3 /proc/loadavg)" | tee -a "${out%.csv}.load" >&2
