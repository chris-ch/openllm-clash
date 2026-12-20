#!/usr/bin/env bash
# Build a complete chip for the KR260 with Vivado: "accelerator" (the model) or "memory_test". Needs the Verilog from
# "synth.sh <design>". The result is <folder>/openllm.bit, with reports next to it. See `make bitstream`.
#
#   tools/build-board.sh <design> <folder> [MHz]
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
design=$1 folder=$2
mkdir -p "$folder"
rtl=$(find "temp/verilog/$design" -name "$design.v" | head -1)
# Vivado's log has the details; here only the results.
vivado -mode batch -nojournal -log "$folder/vivado.log" -source tools/board.tcl -tclargs "$design" "$rtl" "$folder" "${3:-250}" >/dev/null \
  || { tail -5 "$folder/vivado.log"; exit 1; }
grep '^RESULT' "$folder/vivado.log"
grep -E '\| (CLB LUTs|CLB Registers|Block RAM Tile|URAM|DSPs) ' "$folder/utilization.rpt"
if grep -qE '^RESULT complete chip: .*slack -' "$folder/vivado.log"; then
  echo "error: too slow for this clock, do not use $folder/openllm.bit" >&2
  exit 1
fi
