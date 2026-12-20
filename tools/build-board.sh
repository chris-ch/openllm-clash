#!/usr/bin/env bash
# Build the complete chip for the KR260 with Vivado. Needs the Verilog from "synth.sh <model> blocks accelerator".
# The result is temp/board/openllm.bit, with reports next to it. See `make bitstream`.
#
#   tools/build-board.sh [MHz]
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p temp/board
rtl=temp/clash-verilog-model-nano/accelerator/OpenLLM.Board.Accelerator.acceleratorTop/accelerator.v
# Vivado's log has the details; here only the results.
vivado -mode batch -nojournal -log temp/board/vivado.log -source tools/board.tcl -tclargs "$rtl" temp/board "${1:-250}" >/dev/null \
  || { tail -5 temp/board/vivado.log; exit 1; }
grep '^RESULT' temp/board/vivado.log
grep -E '\| (CLB LUTs|CLB Registers|Block RAM Tile|URAM|DSPs) ' temp/board/utilization.rpt
