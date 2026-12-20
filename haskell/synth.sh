#!/usr/bin/env bash
# Generate Verilog with Clash, to temp/verilog/<block>. All blocks, or only the named ones:
#
#   ./synth.sh [engine|quantiser|value_sum|attention_head|vector_unit|transformer|accelerator|memory_test ...]
#
# "accelerator" and "memory_test" are complete designs for the FPGA. Runs in the container, see `make synth`.
set -euo pipefail

cd "$(dirname "$0")"

ONLY=$*
OUT=../temp/verilog
mkdir -p "$OUT"

# Compile the library first, so that Clash can load the result.
cabal build lib:openllm
HI_DIR=$(find dist-newstyle/build -path "*/openllm-0.1.0.0/build" -type d | head -1)

# Clash doesn't read the cabal file, so pass on its default extensions.
mapfile -t EXTENSIONS < <(awk '/default-extensions:/ {on = 1; next} /^ *[a-z-]+:/ {on = 0} on && NF {print "-X" $1}' openllm.cabal)

known=()

# Name, source file, top entity.
block() {
  known+=("$1")
  if [[ -n $ONLY && " $ONLY " != *" $1 "* ]]; then return; fi
  echo "--- $1 ---"
  cabal exec -- clash --verilog \
    -isrc \
    -hidir "$HI_DIR" \
    -odir  "$HI_DIR" \
    "${EXTENSIONS[@]}" \
    -main-is "$3" \
    -outputdir "$OUT/$1" \
    "src/OpenLLM/$2" \
    2>&1 | tee "$OUT/$1.log"
}

block engine           Engine/Engine.hs             engineTop
block quantiser        Quantiser.hs                 quantiserTop
block value_sum        ValueSum.hs                  valueSumTop
block attention_head   AttentionHead.hs             attentionHeadTop
block vector_unit      VectorUnit.hs                vectorUnitTop
block transformer      Transformer/Transformer.hs   transformerTop
block accelerator      Board/Accelerator.hs         acceleratorTop
block memory_test      Board/MemoryTest.hs          memoryTestTop

for name in $ONLY; do
  if [[ " ${known[*]} " != *" $name "* ]]; then echo "Unknown block: $name (known: ${known[*]})" >&2; exit 1; fi
done
