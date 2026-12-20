#!/usr/bin/env bash
# Simulate the generated layer on real weights with Vivado's simulator. Needs the Verilog from "synth.sh <model>
# blocks" and the files from python/layer_vectors.py. See `make check-layer`.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../temp/layer"
export LD_LIBRARY_PATH=$HOME/vivado-compat:${LD_LIBRARY_PATH:-}
export LIBRARY_PATH=/usr/lib/x86_64-linux-gnu  # where the simulator's own linker finds the C start-up files
if ! command -v xvlog >/dev/null; then
  set +u; source "$(dirname "$(sed -n 's/^source //p' "$(command -v vivado)")")/settings64.sh"; set -u
fi
rtl=$(find ../clash-verilog-model-nano/layer -name layer.v | head -1)
xvlog --nolog "$rtl" >/dev/null
xvlog --nolog --sv ../../tools/layer_tb.sv >/dev/null
xelab --nolog -O3 -mt 8 layer_tb -s layer_tb >xelab.txt 2>&1 || { cat xelab.txt; exit 1; }
xsim --nolog layer_tb -R | tee simulation.txt | grep -E '^(RESULT|ERROR)'
grep -q 'RESULT hidden state: 0 of 2048 wrong; K, V and scales: 48 beats right, 0 wrong' simulation.txt
