// Runs the generated hardware on the complete model and compares its candidates with the Python model. Everything
// goes through the AXI ports, as on the board: registers on one side, four memory ports on the other.
//
//   Vaccelerator <model.bin> <expected.txt> [random]
//
// Each memory port delivers 16 bytes per cycle, LATENCY cycles after a request. With "random", the ports also pause
// and answer later at random.
#include <sys/mman.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include "Vaccelerator.h"
#include "verilated.h"

static const size_t MEMORY = 0x53135000;
static const uint64_t BASE = 0x800000000;  // upper half of the board's memory
static const int LATENCY = 100;
struct Read { uint64_t at; int left; uint64_t ready; };

static uint32_t dice = 12345;
static bool pauses = false;
static bool go(int one_in) { dice = dice * 1664525 + 1013904223; return !pauses || (dice >> 16) % one_in != 0; }

int main(int argc, char** argv) {
  if (argc < 3) { std::cerr << "usage: model.bin expected.txt [random]\n"; return 2; }
  pauses = argc > 3;
  auto* memory = static_cast<uint8_t*>(mmap(nullptr, MEMORY, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  FILE* f = fopen(argv[1], "rb");
  if (memory == MAP_FAILED || !f) { std::cerr << "cannot load " << argv[1] << "\n"; return 2; }
  size_t loaded = fread(memory, 1, MEMORY, f);
  fclose(f);
  std::ifstream expected(argv[2]);
  std::string line;
  int layers = 0;
  if (!std::getline(expected, line) || !(std::istringstream(line) >> layers)) { std::cerr << "no expected values\n"; return 2; }
  std::cout << "loaded " << loaded << " bytes, " << layers << " layers" << (pauses ? ", random pauses" : "") << std::endl;

  VerilatedContext context;
  Vaccelerator top(&context);
  uint64_t cycle = 0;
  std::string error;

  struct Port { std::deque<Read> reads; } ports[4];
  uint64_t write_at = 0;
  bool have_address = false;
  struct Part { uint32_t data[4]; uint32_t strobe; };
  std::deque<Part> parts;
  // Writes reach the memory only when they are answered, so that reading too early is noticed.
  struct Pending { uint64_t at; Part part[4]; uint64_t ready; };
  std::deque<Pending> writes;
  auto check = [&](uint64_t at, int length, int size, int burst) {
    if (at % 16 || size != 4 || burst != 1 || at % 4096 + 16 * length > 4096) error = "wrong burst";
    if (at < BASE || at + 16 * length > BASE + MEMORY) error = "bad address";
  };

  // One clock cycle. Outputs are read just before the rising edge, inputs change just after it.
  auto tick = [&] {
    top.clk = 0; top.eval();
#define REQUEST(n) if (top.m##n##_axi_arvalid && top.m##n##_axi_arready) { \
      check(top.m##n##_axi_araddr, top.m##n##_axi_arlen + 1, top.m##n##_axi_arsize, top.m##n##_axi_arburst); \
      ports[n].reads.push_back({top.m##n##_axi_araddr - BASE, top.m##n##_axi_arlen + 1, cycle + LATENCY + (go(8) ? 0 : 200)}); } \
    if (!top.m##n##_axi_rready) error = "a port has to wait";
    REQUEST(0) REQUEST(1) REQUEST(2) REQUEST(3)
    if (top.m1_axi_awvalid || top.m2_axi_awvalid || top.m3_axi_awvalid) error = "write on the wrong port";
    if (top.m0_axi_awvalid && top.m0_axi_awready) {
      check(top.m0_axi_awaddr, top.m0_axi_awlen + 1, top.m0_axi_awsize, top.m0_axi_awburst);
      if (have_address || top.m0_axi_awlen != 3) error = "unexpected write";
      write_at = top.m0_axi_awaddr - BASE; have_address = true;
    }
    if (top.m0_axi_wvalid && top.m0_axi_wready) {
      Part p; for (int i = 0; i < 4; i++) p.data[i] = top.m0_axi_wdata[i];
      p.strobe = top.m0_axi_wstrb;
      parts.push_back(p);
      if (top.m0_axi_wlast != (parts.size() == 4)) error = "wrong end of a write";
    }
    const bool answered = top.m0_axi_bvalid && top.m0_axi_bready;
    if (!error.empty()) return;

    top.clk = 1; top.eval();
    if (have_address && parts.size() == 4) {
      Pending w; w.at = write_at; for (int i = 0; i < 4; i++) w.part[i] = parts[i];
      w.ready = cycle + (pauses ? 400 : LATENCY);
      writes.push_back(w); parts.clear(); have_address = false;
    }
    if (answered) top.m0_axi_bvalid = 0;
    if (!top.m0_axi_bvalid && !writes.empty() && writes.front().ready <= cycle) {
      const Pending& w = writes.front();
      for (int i = 0; i < 4; i++) for (int b = 0; b < 16; b++)
        if (w.part[i].strobe >> b & 1) memory[w.at + 16 * i + b] = reinterpret_cast<const uint8_t*>(w.part[i].data)[b];
      writes.pop_front();
      top.m0_axi_bvalid = 1;
    }
#define DELIVER(n) top.m##n##_axi_arready = go(4); top.m##n##_axi_rvalid = 0; \
    if (!ports[n].reads.empty() && ports[n].reads.front().ready <= cycle && go(16)) { \
      Read& r = ports[n].reads.front(); \
      memcpy(&top.m##n##_axi_rdata[0], memory + r.at, 16); r.at += 16; \
      top.m##n##_axi_rlast = r.left == 1; top.m##n##_axi_rvalid = 1; \
      if (--r.left == 0) ports[n].reads.pop_front(); }
    DELIVER(0) DELIVER(1) DELIVER(2) DELIVER(3)
    top.m0_axi_awready = go(4); top.m0_axi_wready = go(4);
    top.eval();
    cycle++;
  };

  auto put = [&](uint32_t at, uint32_t value) {
    top.s_axi_awaddr = at; top.s_axi_wdata = value; top.s_axi_wstrb = 15; top.s_axi_awvalid = top.s_axi_wvalid = 1; top.s_axi_bready = 1;
    for (int i = 0; i < 100; i++) {
      top.clk = 0; top.eval();
      const bool accepted = top.s_axi_awready && top.s_axi_wready, answered = top.s_axi_bvalid;
      tick();
      if (accepted) top.s_axi_awvalid = top.s_axi_wvalid = 0;
      if (answered) return;
    }
    error = "no answer to a register write";
  };
  auto get = [&](uint32_t at) -> uint32_t {
    top.s_axi_araddr = at; top.s_axi_arvalid = 1; top.s_axi_rready = 1;
    for (int i = 0; i < 100; i++) {
      top.clk = 0; top.eval();
      const bool accepted = top.s_axi_arready, answered = top.s_axi_rvalid;
      const uint32_t value = top.s_axi_rdata;
      tick();
      if (accepted) top.s_axi_arvalid = 0;
      if (answered) return value;
    }
    error = "no answer to a register read";
    return 0;
  };

  top.rst = 1;
  for (int i = 0; i < 5; i++) tick();
  top.rst = 0;
  if (get(0x00) != 0x4F4C4C4D) error = "wrong identification";
  put(0x1C, BASE / 4096);

  int checked = 0, wrong = 0;
  while (error.empty() && std::getline(expected, line)) {
    std::istringstream in(line);
    uint64_t token, position, wanted;
    if (!(in >> token >> position >> wanted)) continue;
    const auto began = std::chrono::steady_clock::now();
    const uint64_t first = cycle;
    put(0x10, token); put(0x14, position); put(0x18, wanted | uint32_t(layers) << 8); put(0x08, 1);
    while (!top.finished && cycle - first < 60000000 && error.empty()) tick();
    if (!top.finished) break;
    const uint32_t status = get(0x0C);
    if (status != 2) { error = "wrong status"; break; }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    std::cout << "RESULT position " << position << ", token " << token << ": " << get(0x20) << " cycles, "
              << get(0x24) << " beats, simulated in " << int(seconds) << " s";
    put(0x0C, 2);
    if (wanted) {
      int wrong_here = 0;
      std::string pair;
      uint32_t best = 0;
      for (int i = 0; i < 20; i++) {
        const uint32_t word = get(0x100 + 8 * i);
        const int32_t logit = get(0x104 + 8 * i);
        const std::string found = word >> 31 ? std::to_string(word & 0x3ffff) + ":" + std::to_string(logit) : "none";
        if (i == 0) best = word & 0x3ffff;
        if (!(in >> pair) || pair != found) { if (!wrong_here) std::cout << " [" << i << ": " << found << " instead of " << pair << "]"; wrong_here++; }
        checked++;
      }
      wrong += wrong_here;
      std::cout << ", best next token " << best << ", " << wrong_here << " of 20 candidates wrong";
    }
    std::cout << std::endl;
  }
  top.final();
  if (!error.empty() || expected.good()) { std::cout << "ERROR: " << (error.empty() ? "no end" : error) << " at cycle " << cycle << std::endl; return 1; }
  std::cout << "RESULT " << checked << " candidates checked, " << wrong << " wrong" << std::endl;
  return checked > 0 && wrong == 0 ? 0 : 1;
}
