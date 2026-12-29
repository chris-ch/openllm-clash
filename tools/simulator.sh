#!/usr/bin/env bash
# A generated design for the FPGA with its memory, simulated with Verilator (in its official container). The design is
# "accelerator", "memory_test" or "netlist": the accelerator as Vivado built it, from temp/board, which is far slower.
#
#   tools/simulator.sh build <design>            compile it, from the Verilog of "synth.sh <design>" or from temp/board
#   tools/simulator.sh run <design> <arguments>  start it; see tools/simulator.cpp for the arguments and commands
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
usage() { sed -n '2,7p' "$0" >&2; exit 2; }
[[ $# -ge 2 && $2 =~ ^(accelerator|memory_test|netlist)$ ]] || usage
command=$1 design=$2
shift 2
folder=$root/temp/simulator/$design
mkdir -p "$folder"
cd "$folder"
container=(docker run --rm --init --interactive --env CCACHE_DISABLE=1 --user "$(id -u):$(id -g)"
  --volume "$root:$root" --workdir "$folder" --entrypoint bash "${VERILATOR_IMAGE:-verilator/verilator:latest}")

case $command in
  build)
    if [[ $design == netlist ]]; then
      vivado -mode batch -nojournal -log vivado.log -source "$root/tools/netlist.tcl" -tclargs "$root/temp/board" "$folder" >/dev/null \
        || { tail -5 vivado.log; exit 1; }
      python3 "$root/tools/netlist.py" "$folder" "$root/temp/board"
      # The C++ compiler gets less optimisation here: the netlist gives it far more code.
      exec "${container[@]}" -c "
        verilator --cc --exe --build -j 8 --threads ${THREADS:-6} -O3 --no-timing --x-assign fast --x-initial fast --noassert -Wno-fatal \
          -Wno-lint -Wno-style -CFLAGS '-march=native -std=c++17' -MAKEFLAGS 'OPT_FAST=-O1 OPT_SLOW=-O0 OPT_GLOBAL=-O1' \
          --top-module netlist_top --prefix Vdesign --Mdir build netlist_top.v cells.v $root/tools/simulator.cpp \
          >build.txt 2>&1 || { tail -30 build.txt; exit 1; }"
    fi
    rtl=$(find "$root/temp/verilog/$design" -name "$design.v" | head -1)
    exec "${container[@]}" -c "
      verilator --cc --exe --build -j 8 --threads ${THREADS:-6} -O3 --x-assign fast --x-initial fast --noassert -Wno-fatal -Wno-lint \
        --default-language 1364-2005 -CFLAGS '-march=native -std=c++17' -MAKEFLAGS OPT_FAST=-O3 --top-module $design \
        --prefix Vdesign --Mdir build $rtl $root/tools/simulator.cpp >build.txt 2>&1 || { tail -30 build.txt; exit 1; }"
    ;;
  run) exec "${container[@]}" -c 'exec ./build/Vdesign "$@"' simulator "$@" ;;
  *) usage ;;
esac
