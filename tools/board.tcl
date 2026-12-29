# tools/board.tcl -- build a complete chip for the KR260: processor, design and the connections between them. The design
# is "accelerator" or "memory_test"; both have the same ports.
#
#   vivado -mode batch -source tools/board.tcl -tclargs <design> <its Verilog file> <output dir> [MHz]
#
# It reads one Verilog file. Clash can write several for one design, one per separately named block: join them into
# one first.
#
# The registers are at physical address 0xA000_0000. The four memory ports reach all 4 GB of memory.

lassign $argv DESIGN RTL OUT_DIR MHZ
if {$MHZ eq ""} { set MHZ 250 }
set RTL [file normalize $RTL]
set OUT_DIR [file normalize $OUT_DIR]
set_param general.maxThreads 8
file mkdir $OUT_DIR

create_project -force board $OUT_DIR/project -part xck26-sfvc784-2LV-c
set_property board_part [lindex [lsort [get_board_parts *:kr260_som:*]] end] [current_project]
# The block designer cannot parse the generated file, but accepts a module with the same ports around it.
set file [open $RTL]
set text [read $file]
close $file
set begin [string first "module $DESIGN" $text]
set header [string range $text $begin [string first ");" $text $begin]]
set ports [regexp -all -inline {(?:input|output) wire\s+(?:\[[0-9:]+\]\s+)?\w+} $header]
set ports [string map {
    "input wire  clk" {(* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK", X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi:m0_axi:m1_axi:m2_axi:m3_axi, ASSOCIATED_RESET rst" *) input wire clk}
    "input wire  rst" {(* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst RST", X_INTERFACE_PARAMETER = "POLARITY ACTIVE_HIGH" *) input wire rst}
} [join $ports ";"]]
set ports [split $ports ";"]
set names [lmap port $ports { regsub {.*\s} $port {} }]
set file [open $OUT_DIR/design_ports.v w]
puts $file "module design_ports (\n  [join $ports ",\n  "]\n);"
puts $file "$DESIGN inner (\n  [join [lmap name $names { string cat . $name ( $name ) }] ",\n  "]\n);\nendmodule"
close $file
add_files -norecurse [list $RTL $OUT_DIR/design_ports.v]
update_compile_order -fileset sources_1

create_bd_design system
create_bd_cell -type ip -vlnv [get_ipdefs -filter {NAME == zynq_ultra_ps_e}] ps
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} [get_bd_cells ps]
# S_AXI_GP2 to GP5 are the ports HP0 to HP3; M_AXI_GP0 is HPM0.
set_property -dict [list \
    CONFIG.PSU__FPGA_PL0_ENABLE 1 CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $MHZ \
    CONFIG.PSU__USE__M_AXI_GP0 1 CONFIG.PSU__MAXIGP0__DATA_WIDTH 32 \
    CONFIG.PSU__USE__M_AXI_GP1 0 CONFIG.PSU__USE__M_AXI_GP2 0 \
    CONFIG.PSU__USE__S_AXI_GP2 1 CONFIG.PSU__SAXIGP2__DATA_WIDTH 128 \
    CONFIG.PSU__USE__S_AXI_GP3 1 CONFIG.PSU__SAXIGP3__DATA_WIDTH 128 \
    CONFIG.PSU__USE__S_AXI_GP4 1 CONFIG.PSU__SAXIGP4__DATA_WIDTH 128 \
    CONFIG.PSU__USE__S_AXI_GP5 1 CONFIG.PSU__SAXIGP5__DATA_WIDTH 128 \
    CONFIG.PSU__USE__IRQ0 1] [get_bd_cells ps]

create_bd_cell -type module -reference design_ports model

create_bd_cell -type ip -vlnv [get_ipdefs -filter {NAME == proc_sys_reset}] reset
create_bd_cell -type ip -vlnv [get_ipdefs -filter {NAME == smartconnect}] control
set_property -dict {CONFIG.NUM_SI 1 CONFIG.NUM_MI 1} [get_bd_cells control]

connect_bd_net [get_bd_pins {ps/pl_clk0 model/clk reset/slowest_sync_clk control/aclk ps/maxihpm0_fpd_aclk ps/saxihp0_fpd_aclk ps/saxihp1_fpd_aclk ps/saxihp2_fpd_aclk ps/saxihp3_fpd_aclk}]
connect_bd_net [get_bd_pins ps/pl_resetn0] [get_bd_pins reset/ext_reset_in]
connect_bd_net [get_bd_pins reset/interconnect_aresetn] [get_bd_pins control/aresetn]
connect_bd_net [get_bd_pins reset/peripheral_reset] [get_bd_pins model/rst]
connect_bd_net [get_bd_pins model/finished] [get_bd_pins ps/pl_ps_irq0]
connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_HPM0_FPD] [get_bd_intf_pins control/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins control/M00_AXI] [get_bd_intf_pins model/s_axi]
foreach i {0 1 2 3} {
    connect_bd_intf_net [get_bd_intf_pins model/m${i}_axi] [get_bd_intf_pins ps/S_AXI_HP${i}_FPD]
}

assign_bd_address -offset 0xA0000000 -range 4K -target_address_space [get_bd_addr_spaces ps/Data] [get_bd_addr_segs model/s_axi/reg0]
assign_bd_address
# The accelerator has no business in the boot flash.
foreach segment [get_bd_addr_segs -of_objects [get_bd_addr_spaces model/m*_axi] -filter {NAME =~ *QSPI* || NAME =~ *LPS_OCM*}] { exclude_bd_addr_seg $segment }
validate_bd_design
save_bd_design
set real [get_property CONFIG.FREQ_HZ [get_bd_pins ps/pl_clk0]]
puts "RESULT clock: $real Hz"
foreach segment [get_bd_addr_segs -of_objects [get_bd_addr_spaces {ps/Data model/m*_axi}]] {
    puts "RESULT address $segment: [get_property OFFSET $segment], [get_property RANGE $segment]"
}

add_files -norecurse [make_wrapper -files [get_files system.bd] -top]
set_property top system_wrapper [current_fileset]
update_compile_order -fileset sources_1
set_property strategy Performance_Explore [get_runs impl_1]
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { puts "ERROR: [get_property STATUS [get_runs impl_1]]"; exit 1 }

open_run impl_1

# Vivado 2025.2 can lose a register when it splits a wide product over several DSP slices: an input that comes from the
# neighbouring slice then arrives a cycle early. Timing reports and simulations of the Verilog do not show it, see
# wideProduct in haskell/src/OpenLLM/Arithmetic.hs.
set suspects [get_cells -hierarchical -filter {REF_NAME == DSP48E2 && ((A_INPUT == CASCADE && AREG == 0) || (B_INPUT == CASCADE && BREG == 0))}]
puts "RESULT DSP slices that may have lost a register: [llength $suspects]"
if {[llength $suspects]} { puts "ERROR: do not use this chip, see: [lrange $suspects 0 4]"; exit 1 }

report_utilization -file $OUT_DIR/utilization.rpt
report_utilization -hierarchical -hierarchical_depth 4 -file $OUT_DIR/utilization_by_block.rpt
report_timing_summary -file $OUT_DIR/timing.rpt
report_timing -max_paths 5 -file $OUT_DIR/worst_paths.rpt
report_power -file $OUT_DIR/power.rpt
write_hw_platform -fixed -include_bit -force $OUT_DIR/openllm.xsa
file copy -force $OUT_DIR/project/board.runs/impl_1/system_wrapper.bit $OUT_DIR/openllm.bit
set setup [get_timing_paths]
puts [format "RESULT complete chip: clock %.1f MHz, slack %.3f ns, hold slack %.3f ns" \
    [expr {$real / 1e6}] [get_property SLACK $setup] [get_property SLACK [get_timing_paths -hold]]]
puts "RESULT worst path: [get_property STARTPOINT_PIN $setup] -> [get_property ENDPOINT_PIN $setup], [get_property LOGIC_LEVELS $setup] levels"
