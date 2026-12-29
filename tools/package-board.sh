#!/usr/bin/env bash
# Collect everything that the KR260 needs in one folder: both chips, the software with its Python packages, and the
# model. See `make board-package`.
#
#   tools/package-board.sh <folder> [MHz]
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
folder=$1 clock=$((${2:-250} * 1000000))
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
rm -rf "$folder"
mkdir -p "$folder"/{host,interface,firmware,data/image,data/qwen3-1.7b,temp/model}

# bootgen and dtc come with Vivado.
if ! command -v bootgen dtc >/dev/null; then
  echo 'puts "TOOLS $env(XILINX_VIVADO)/bin"' >"$work/where.tcl"
  PATH=$PATH:$(cd "$work" && vivado -mode batch -nojournal -nolog -notrace -source where.tcl | sed -n 's/^TOOLS //p')
fi

chip() {  # name on the board, folder of the build
  local out=$folder/firmware/$1
  grep -q '^RESULT complete chip' "$2/vivado.log" && ! grep -qE '^RESULT complete chip: .*slack -' "$2/vivado.log" \
    || { echo "error: $2 has no chip that meets its clock" >&2; exit 1; }
  mkdir -p "$out"
  sed "s/DESIGN/$1/; s/<CLOCK>/<$clock>/" board/overlay.dts >"$work/$1.dts"
  dtc -@ -q -I dts -O dtb -o "$out/$1.dtbo" "$work/$1.dts"
  echo "all:{[destination_device = pl] $2/openllm.bit}" >"$work/$1.bif"
  bootgen -arch zynqmp -process_bitstream bin -image "$work/$1.bif" -w on >"$work/bootgen.txt" || { cat "$work/bootgen.txt"; exit 1; }
  mv "$2/openllm.bit.bin" "$out/$1.bit.bin"
  echo '{"shell_type": "XRT_FLAT", "num_slots": "1"}' >"$out/shell.json"
}
chip openllm temp/board
chip openllm-memory-test temp/board-memory

cp board/openllm board/setup.sh "$folder/"
cp host/*.py "$folder/host/"
cp interface/interface.json "$folder/interface/"
cp data/qwen3-1.7b/{tokenizer,tokenizer_config,generation_config}.json "$folder/data/qwen3-1.7b/"
grep -q '"layers": 28' temp/model/expected.json || { echo "error: run make check-model first, with all 28 layers" >&2; exit 1; }
# One layer alone, for `./openllm diagnose`.
grep -q '"layers": 1,' temp/model/expected-1.json || { echo "error: run make check-netlist first, for temp/model/expected-1.json" >&2; exit 1; }
cp temp/model/expected.json temp/model/expected-1.json "$folder/temp/model/"
uv run --project host python host/model_image.py >"$folder/data/image/model.json"
ln data/image/model.bin "$folder/data/image/model.bin" 2>/dev/null || cp data/image/model.bin "$folder/data/image/"

# The board may have no internet, so its Python packages come along. 3.12 is the version of Ubuntu 24.04.
uv export --project host --no-dev --no-hashes --quiet >"$work/all.txt"
grep -E '^(tokenizers|jinja2|markupsafe)==' "$work/all.txt" | sed 's/ *;.*//' >"$work/needed.txt"
uv pip install --quiet --no-deps --only-binary :all: --python-platform aarch64-manylinux2014 --python-version 3.12 \
  --target "$folder/packages" -r "$work/needed.txt"
du -sh "$folder"
