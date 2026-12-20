#!/usr/bin/env bash
# The generated hardware with the complete model, simulated with Verilator (in its official container).
#
#   tools/simulator.sh build            compile it, from the Verilog of "synth.sh accelerator"
#   tools/simulator.sh run <arguments>  start it; see tools/simulator.cpp for the arguments and commands
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$root/temp/model"
container=(docker run --rm --init --interactive --env CCACHE_DISABLE=1 --user "$(id -u):$(id -g)"
  --volume "$root:$root" --workdir "$root/temp/model" --entrypoint bash "${VERILATOR_IMAGE:-verilator/verilator:latest}")

case ${1:-} in
  build)
    rtl=$(cd "$root" && find temp/verilog/accelerator -name accelerator.v | head -1)
    exec "${container[@]}" -c "
      verilator --cc --exe --build -j 8 --threads ${THREADS:-6} -O3 --x-assign fast --x-initial fast --noassert -Wno-fatal -Wno-lint \
        --default-language 1364-2005 -CFLAGS '-march=native -std=c++17' -MAKEFLAGS OPT_FAST=-O3 --top-module accelerator \
        --Mdir build ../../$rtl ../../tools/simulator.cpp >build.txt 2>&1 || { tail -30 build.txt; exit 1; }"
    ;;
  run)
    shift
    exec "${container[@]}" -c 'exec ./build/Vaccelerator "$@"' simulator "$@"
    ;;
  *) sed -n '2,5p' "$0" >&2; exit 2 ;;
esac
