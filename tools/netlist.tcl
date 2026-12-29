# tools/netlist.tcl -- write the chip as Vivado built it from the Verilog, as a netlist to simulate, with the models of its cells.
#
#   vivado -mode batch -source tools/netlist.tcl -tclargs <board folder> <output folder>

lassign $argv BOARD OUT_DIR
file mkdir $OUT_DIR
open_checkpoint $BOARD/project/board.runs/system_model_0_synth_1/system_model_0.dcp
write_verilog -mode funcsim -force $OUT_DIR/netlist.v
set models {}
foreach folder [list $::env(XILINX_VIVADO)/data $::env(XILINX_VIVADO)/../data] {
    if {[file isdirectory $folder/verilog/src/unisims]} { set models $folder/verilog/src/unisims }
}
if {$models eq ""} { puts "ERROR: Vivado's simulation models not found"; exit 1 }
file delete -force $OUT_DIR/unisims
file copy $models $OUT_DIR/unisims
