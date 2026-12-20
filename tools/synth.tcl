# tools/synth.tcl -- synthesise, place and route one generated block on its own, for the KV260.
#
#   vivado -mode batch -source tools/synth.tcl -tclargs <verilog dir> <top module> <report dir> [MHz]
#
# The block is built "out of context": without I/O pins, so ports do not limit its size or speed.

lassign $argv RTL_DIR TOP OUT_DIR MHZ
if {$MHZ eq ""} { set MHZ 300 }
set PART "xck26-sfvc784-2LV-c"

set_param general.maxThreads 8
file mkdir $OUT_DIR
read_verilog [glob -directory $RTL_DIR *.v]
synth_design -top $TOP -part $PART -mode out_of_context
create_clock -name clk -period [expr {1000.0 / $MHZ}] [get_ports clk]
opt_design
place_design
phys_opt_design
route_design

report_utilization -file $OUT_DIR/utilization.rpt
report_utilization -hierarchical -file $OUT_DIR/utilization_by_block.rpt
report_timing_summary -file $OUT_DIR/timing.rpt
report_timing -max_paths 5 -file $OUT_DIR/worst_paths.rpt

# Only paths between registers count: the ports have no real neighbours here.
set path [get_timing_paths -from [all_registers] -to [all_registers]]
set slack [get_property SLACK $path]
set hold [get_property SLACK [get_timing_paths -hold -from [all_registers] -to [all_registers]]]
puts [format "RESULT %s: slack %.3f ns at %s MHz, fastest clock %.0f MHz, hold slack %.3f ns" \
    $TOP $slack $MHZ [expr {1000.0 / (1000.0 / $MHZ - $slack)}] $hold]
puts "RESULT worst path: [get_property STARTPOINT_PIN $path] -> [get_property ENDPOINT_PIN $path], [get_property LOGIC_LEVELS $path] levels"
foreach {label filter} {LUTs {REF_NAME =~ LUT*} Registers {REF_NAME =~ FD*} DSPs {REF_NAME =~ DSP48*} BRAMs {REF_NAME =~ RAMB*} LUTRAMs {REF_NAME =~ RAM*M* || REF_NAME =~ SRL*}} {
    puts "RESULT $label (cells): [llength [get_cells -hierarchical -filter $filter]]"
}
