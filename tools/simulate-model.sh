#!/usr/bin/env bash
# Simulate the generated hardware on the complete model with Verilator (in its official container). Needs the
# Verilog from "synth.sh <model> blocks", python/image.py and python/expected_tokens.py. See `make check-model`.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
threads=${THREADS:-6}
rtl=$(cd "$root" && find temp/clash-verilog-model-nano/transformer -name transformer.v | head -1)
mkdir -p "$root/temp/model"

exec docker run --rm --init --env CCACHE_DISABLE=1 --user "$(id -u):$(id -g)" --volume "$root:$root" --workdir "$root/temp/model" \
  --entrypoint bash "${VERILATOR_IMAGE:-verilator/verilator:latest}" -c "
    verilator --cc --exe --build -j 8 --threads $threads -O3 --x-assign fast --x-initial fast --noassert -Wno-fatal -Wno-lint --default-language 1364-2005 \
      -CFLAGS '-march=native -std=c++17' -MAKEFLAGS OPT_FAST=-O3 --top-module transformer --Mdir build ../../$rtl ../../tools/model_tb.cpp >build.txt 2>&1 \
      || { tail -30 build.txt; exit 1; }
    ./build/Vtransformer ../../data/image/model.bin expected.txt"
