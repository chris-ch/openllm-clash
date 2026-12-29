"""Prepare the netlist of the built chip for Verilator, for tools/simulator.sh: python3 tools/netlist.py <folder> <board folder>.

Reads netlist.v and Xilinx's simulation models (unisims/) from the folder, as tools/netlist.tcl leaves them there, and writes
  netlist_top.v   the chip, inside a module with the ports of the board design
  cells.v         the cells it uses

Verilator does not accept all of Xilinx's models. The DSP slices and UltraRAMs are theirs, with small changes. The others are
written here, and only do what this chip needs: a new kind of cell stops the build, but a new mode of a block RAM (resets,
an enable that is not always on) would go unnoticed.
"""
import re
import sys
from pathlib import Path

GLOBALS = "module glbl; wire GSR = 1'b0, GTS = 1'b0, PRLD = 1'b0, GRESTORE = 1'b0; endmodule\n"
LETTERS = "ABCDEFGH"


def without_comments(text):
    return re.sub(r"//.*", "", re.sub(r"/\*.*?\*/", "", text, flags=re.S))


def flip_flop(condition, value, asynchronous=False):
    edge = f" or posedge {condition}" if asynchronous else ""
    return f"reg q = INIT; assign Q = q; always @(posedge C{edge}) if ({condition}) q <= {value}; else if (CE) q <= D;"


def lut_memory(letters, write_address):
    """64 words of one bit for each letter."""
    return ("".join(f"reg [63:0] m{x} = INIT_{x}; assign DO{x} = m{x}[ADDR{x}];\n" for x in letters)
            + "always @(posedge WCLK) if (WE) begin " + "".join(f"m{x}[{write_address}] <= DI{x}; " for x in letters) + "end")


def lut_memory_of_pairs():
    """32 words of two bits for each letter."""
    return ("".join(f"reg [1:0] m{x}[0:31]; assign DO{x} = m{x}[ADDR{x}];\n" for x in LETTERS)
            + "integer i; initial for (i = 0; i < 32; i = i + 1) begin " + "".join(f"m{x}[i] = INIT_{x}[2*i+:2]; " for x in LETTERS) + "end\n"
            + "always @(posedge WCLK) if (WE) begin " + "".join(f"m{x}[ADDRH] <= DI{x}; " for x in LETTERS) + "end")


def block_memory(bits, wide):
    """One read port and one write port of `wide` bits, or two ports of half that. Reads give the old data."""
    contents = ",".join(f"INIT_{i:02X}" for i in reversed(range(bits // 256)))
    parity = ",".join(f"INITP_{i:02X}" for i in reversed(range(bits // 2048)))
    half, words, top = wide // 2, bits // wide, bits.bit_length() - 2
    return f"""
localparam [{bits - 1}:0] I0 = {{{contents}}};
localparam [{bits // 8 - 1}:0] P0 = {{{parity}}};
localparam W = {half}, L = $clog2(W), WIDE_WRITE = WRITE_WIDTH_B == {wide * 9 // 8}, WIDE_READ = READ_WIDTH_A == {wide * 9 // 8};
reg [W-1:0] lo[0:{words - 1}], up[0:{words - 1}];
reg [W/8-1:0] plo[0:{words - 1}], pup[0:{words - 1}];
integer i, k;
initial for (i = 0; i < {words}; i = i + 1) begin
  lo[i] = I0[i*{wide}+:W]; up[i] = I0[i*{wide}+W+:W]; plo[i] = P0[i*{wide // 8}+:W/8]; pup[i] = P0[i*{wide // 8}+W/8+:W/8];
end
wire [{top}-L-1:0] ra = ADDRARDADDR[{top}:L+1], rb = ADDRBWRADDR[{top}:L+1];
wire ha = ADDRARDADDR[L], hb = ADDRBWRADDR[L];
reg [W-1:0] qa = 0, qb = 0, qa2 = 0, qb2 = 0;
reg [W/8-1:0] pa = 0, pb = 0, pa2 = 0, pb2 = 0;
always @(posedge CLKARDCLK) begin
  if (WIDE_READ) begin qa <= lo[ra]; qb <= up[ra]; pa <= plo[ra]; pb <= pup[ra]; end
  else begin
    qa <= ha ? up[ra] : lo[ra]; pa <= ha ? pup[ra] : plo[ra];
    qb <= hb ? up[rb] : lo[rb]; pb <= hb ? pup[rb] : plo[rb];
  end
  qa2 <= qa; qb2 <= qb; pa2 <= pa; pb2 <= pb;
  for (k = 0; k < W/8; k = k + 1)
    if (WIDE_WRITE) begin
      if (WEBWE[k]) begin lo[rb][8*k+:8] <= DINADIN[8*k+:8]; plo[rb][k] <= DINPADINP[k]; end
      if (WEBWE[W/8+k]) begin up[rb][8*k+:8] <= DINBDIN[8*k+:8]; pup[rb][k] <= DINPBDINP[k]; end
    end else if (WEA[k]) begin
      if (ha) begin up[ra][8*k+:8] <= DINADIN[8*k+:8]; pup[ra][k] <= DINPADINP[k]; end
      else begin lo[ra][8*k+:8] <= DINADIN[8*k+:8]; plo[ra][k] <= DINPADINP[k]; end
    end
end
wire SECOND = WIDE_READ ? DOA_REG : DOB_REG;
assign DOUTADOUT = DOA_REG ? qa2 : qa, DOUTPADOUTP = DOA_REG ? pa2 : pa;
assign DOUTBDOUT = SECOND ? qb2 : qb, DOUTPBDOUTP = SECOND ? pb2 : pb;"""


CARRY = """wire [8:0] c; assign c[0] = CI;
genvar i; generate for (i = 0; i < 8; i = i + 1) begin: g
  wire ci = i == 4 && CARRY_TYPE == "DUAL_CY4" ? CI_TOP : c[i];
  assign O[i] = S[i] ^ ci, c[i+1] = S[i] ? ci : DI[i], CO[i] = c[i+1];
end endgenerate"""

# Xilinx's ports and parameters are kept for these.
BODIES = {
    **{f"LUT{n}": "assign O = INIT[{" + ",".join(f"I{i}" for i in reversed(range(n))) + "}];" for n in range(1, 7)},
    "FDRE": flip_flop("R", 0), "FDSE": flip_flop("S", 1), "FDCE": flip_flop("CLR", 0, True), "FDPE": flip_flop("PRE", 1, True),
    "SRL16E": "reg [15:0] r = INIT; assign Q = r[{A3,A2,A1,A0}]; always @(posedge CLK) if (CE) r <= {r[14:0], D};",
    "SRLC32E": "reg [31:0] r = INIT; assign Q = r[A], Q31 = r[31]; always @(posedge CLK) if (CE) r <= {r[30:0], D};",
    "CARRY8": CARRY,
    "RAM32M16": lut_memory_of_pairs(), "RAM64M8": lut_memory(LETTERS, "ADDRH"), "RAM64M": lut_memory("ABCD", "ADDRD"),
    "RAMB18E2": block_memory(16384, 32), "RAMB36E2": block_memory(32768, 64),
}
COMPLETE = {
    "MUXF7": "module MUXF7(output O, input I0, I1, S); assign O = S ? I1 : I0; endmodule",
    "MUXF8": "module MUXF8(output O, input I0, I1, S); assign O = S ? I1 : I0; endmodule",
    "GND": "module GND(output G); assign G = 1'b0; endmodule",
    "VCC": "module VCC(output P); assign P = 1'b1; endmodule",
}
XILINX = ("DSP48E2", "URAM288")


def cell(name, models):
    if name in COMPLETE:
        return COMPLETE[name]
    text = (models / f"{name}.v").read_text()
    if name in XILINX:
        # Verilator has no undriven signals: every input counts as connected.
        text = re.sub(r"\b\w+(?:\[[^\]]*\])? *!== *\d*'bz+", "1'b1", text)
        text = re.sub(r"\b\w+(?:\[[^\]]*\])? *=== *\d*'bz+", "1'b0", text)
        return re.sub(r"\btri[01]\b", "wire", text)
    text = re.sub(r"`ifdef XIL_TIMING.*?`endif", "", without_comments(text), flags=re.S)
    begin = text.index(f"module {name}")
    return text[begin:text.index(");", begin) + 2] + "\n" + BODIES[name] + "\nendmodule"


def main():
    folder, board = map(Path, sys.argv[1:])
    models = folder / "unisims"
    netlist = re.sub(r"`timescale.*\n", "", (folder / "netlist.v").read_text())
    netlist = netlist[:netlist.rindex("`ifndef GLBL")]  # Xilinx's own globals, at the end
    known = {path.stem for path in models.glob("*.v")}
    used = sorted(known & set(re.findall(r"^\s+([A-Z][A-Z0-9_]+) (?:#\(|\\?\w)", netlist, re.M)))
    unknown = [name for name in used if name not in BODIES and name not in COMPLETE and name not in XILINX]
    if unknown:
        sys.exit(f"error: no model for {', '.join(unknown)}, add it to {__file__}")
    top = re.sub(r"\(\*.*?\*\)\s*", "", (board / "design_ports.v").read_text())
    top = top.replace("module design_ports", "module netlist_top").replace("accelerator inner (", "glbl glbl();\nsystem_model_0 inner (")
    unit = "`timescale 1ps/1ps\n"
    (folder / "netlist_top.v").write_text(unit + top + GLOBALS + netlist)
    (folder / "cells.v").write_text(unit + "\n\n".join(cell(name, models) for name in used) + "\n")
    print("cells:", " ".join(used))


if __name__ == "__main__":
    main()
