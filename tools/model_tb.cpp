// Runs the generated hardware on the complete model and compares its candidates with the Python model.
//
//   Vtransformer <model.bin> <expected.txt>
//
// The memory delivers one beat of 64 bytes per cycle, LATENCY cycles after a burst is requested.
#include <sys/mman.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include "Vtransformer.h"
#include "verilated.h"

static const size_t MEMORY = 0x53135000;
static const int LATENCY = 100;
struct Burst { uint64_t at, left, ready; };

int main(int argc, char** argv) {
  if (argc < 3) { std::cerr << "usage: model.bin expected.txt\n"; return 2; }
  auto* memory = static_cast<uint8_t*>(mmap(nullptr, MEMORY, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  FILE* f = fopen(argv[1], "rb");
  if (memory == MAP_FAILED || !f) { std::cerr << "cannot load " << argv[1] << "\n"; return 2; }
  size_t loaded = fread(memory, 1, MEMORY, f);
  fclose(f);
  std::ifstream expected(argv[2]);
  std::string line;
  int layers = 0;
  if (!std::getline(expected, line) || !(std::istringstream(line) >> layers)) { std::cerr << "no expected values\n"; return 2; }
  std::cout << "loaded " << loaded << " bytes, " << layers << " layers" << std::endl;

  VerilatedContext context;
  Vtransformer top(&context);
  uint64_t cycle = 0, beats = 0;
  std::deque<Burst> bursts;
  bool bad_address = false;

  // One clock cycle. Outputs are read just before the rising edge, inputs change just after it.
  auto tick = [&] {
    top.clk = 0; top.eval();
    const bool taken = top.taken, showing = top.incoming[16] & 1;
    if (top.burst >> 33 & 1)
      bursts.push_back({(top.burst >> 7) & 0x3ffffff, top.burst & 0x7f, cycle + LATENCY});
    if (top.write[18] >> 26 & 1) {
      // Valid, 26 bits of address, 64 byte enables, 512 bits of data.
      const uint64_t at = top.write[18] & 0x3ffffff;
      const uint64_t enable = uint64_t(top.write[17]) << 32 | top.write[16];
      const auto* data = reinterpret_cast<const uint8_t*>(&top.write[0]);
      if ((at + 1) * 64 > MEMORY) bad_address = true;
      else for (int i = 0; i < 64; i++) if (enable >> i & 1) memory[at * 64 + i] = data[i];
    }
    top.clk = 1; top.eval();
    beats += taken;
    if (taken || !showing) {
      if (!bursts.empty() && bursts.front().ready <= cycle) {
        Burst& b = bursts.front();
        if ((b.at + 1) * 64 > MEMORY) bad_address = true;
        else memcpy(&top.incoming[0], memory + b.at * 64, 64);
        top.incoming[16] = 1;
        b.at++;
        if (--b.left == 0) bursts.pop_front();
      } else top.incoming[16] = 0;
    }
    top.eval();
    cycle++;
  };

  top.en = 1; top.rst = 1; top.start = 0; top.burst_accepted = 1; top.write_accepted = 1; top.written = 1;
  top.incoming[16] = 0; top.candidate_place = 0;
  for (int i = 0; i < 5; i++) tick();
  top.rst = 0;

  int checked = 0, wrong = 0;
  while (std::getline(expected, line)) {
    std::istringstream in(line);
    uint64_t token, position, wanted;
    if (!(in >> token >> position >> wanted)) continue;
    const auto began = std::chrono::steady_clock::now();
    const uint64_t first = cycle, read = beats;
    top.start = uint64_t(1) << 37 | token << 19 | position << 6 | wanted << 5 | uint64_t(layers);
    tick();
    top.start = 0;
    tick();
    while (top.busy && cycle - first < 40000000 && !bad_address) tick();
    if (top.busy) { std::cout << "ERROR: no end or a bad address" << std::endl; return 1; }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    std::cout << "RESULT position " << position << ", token " << token << ": " << cycle - first << " cycles, "
              << beats - read << " beats, simulated in " << int(seconds) << " s";
    if (wanted) {
      int wrong_here = 0;
      std::string pair;
      uint64_t best = 0;
      for (int i = 0; i < 20; i++) {
        top.candidate_place = i;
        tick(); tick();
        const uint64_t c = top.candidate;
        const int64_t logit = int64_t(c << 40) >> 40;
        const std::string found = (c >> 42 & 1) ? std::to_string(c >> 24 & 0x3ffff) + ":" + std::to_string(logit) : "none";
        if (i == 0) best = c >> 24 & 0x3ffff;
        if (!(in >> pair) || pair != found) { if (!wrong_here) std::cout << " [" << i << ": " << found << " instead of " << pair << "]"; wrong_here++; }
        checked++;
      }
      wrong += wrong_here;
      std::cout << ", best next token " << best << ", " << wrong_here << " of 20 candidates wrong";
    }
    std::cout << std::endl;
  }
  top.final();
  std::cout << "RESULT " << checked << " candidates checked, " << wrong << " wrong" << std::endl;
  return checked > 0 && wrong == 0 ? 0 : 1;
}
