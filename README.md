# OpenLLM Clash

**A language model that thinks before it answers, on a small FPGA board, with the hardware written in Haskell.**

This project turns [Qwen3-1.7B](https://github.com/QwenLM/Qwen3), with thinking mode and an 8K context, into a hardware
design for the AMD Kria KR260, a board of about $350. It is written in [Clash](https://clash-lang.org/), which compiles Haskell
to Verilog, and runs on the board's FPGA. On these pages, "the chip" means the FPGA with this design loaded.

<p align="center">
  <a href="https://github.com/QwenLM/Qwen3"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/qwen-dark.png">
    <img src="assets/qwen-light.png" width="180" alt="Qwen logo">
  </picture></a>
</p>

<p align="center">
  <sub>The Qwen logo belongs to the Qwen team and is used only to identify the model.
  This project is not affiliated with or endorsed by the Qwen team.</sub>
</p>

- **Complete:** quantisation, hardware, simulation, bitstream and the software that chats with the chip are all here.
- **Small:** the whole model runs on a third of the FPGA's logic and half of its multipliers, with integers only.
- **More than one token per read of the weights:** the software guesses repeated text and the chip checks up to four
  positions at once. That gives 1.76 tokens per pass on average, without changing the text.
- **Checked against the original:** 118 of 140 maths problems solved with 4-bit weights and INT8 activations, against 120 for
  the original 16-bit model. That is within the noise of the test.

> **Status, 29 December 2026: it runs on a real board.** On a tester's KR260 the chip gives the same candidates as our
> quantised model in Python (280 checked, 0 wrong) and writes 22 to 24 tokens per second. The first version wrote nonsense,
> because Vivado built some multipliers wrongly: [how that was found](doc/qwen3-results.md#first-run-on-a-real-board).
> Our own board is expected in February 2027.
>
> **Do you have a KR260 or KV260?** Try it: see the [tester's guide](doc/board-testers.md) and the
> [ready-made packages](https://github.com/chris-ch/openllm-clash/releases). Test package 1 still has the first, faulty
> version.

<p align="center">
  <img src="assets/output-on-kr260.png" width="800" alt="Terminal output from the KR260 running Qwen3-1.7B. Asked how many primes lie between 10 and 30, it thinks step by step and answers 6. 1,000 tokens in 46 seconds, 22.2 tokens per second.">
</p>

<p align="center">
  <sub>What the board wrote on 29 December 2026, shortened at each "…". The answer stopped at the test's limit of 1,000 tokens.</sub>
</p>

## Results

| | | |
| --- | --- | --- |
| Writing | **22 to 24 tokens/s**, two answers of 1,000 and 3,878 tokens | Measured on a KR260 |
| Writing, without guessing | 16.3 tokens/s with a short context | Calculated from the measured memory speed |
| Reading a prompt | 1,000 tokens in 15 s | Estimate |
| Power of the FPGA chip | 4.3 W | Vivado's estimate |
| Clock | 250 MHz | Met after place and route |
| LUTs | 40,624 (35%) | After place and route |
| DSPs | 601 (48%) | After place and route |
| Block RAM, UltraRAM | 68 (47%), 12 (19%) | After place and route |

The estimates are calculated from the clock cycles of the simulated chip and assume that the board's memory reaches 83% of
its peak; 81% was measured. A [published design](doc/qwen3-results.md#comparison-with-a-published-design) with the same FPGA
and memory measured 84.5%, but without an operating system; ours shares the memory with Linux.

## How it works

```text
 ARM processor, Linux, Python                        FPGA, Haskell/Clash
+------------------------------+   tokens, guesses  +------------------------------------+
| text to tokens and back      | -----------------> | shared engine: 4-bit weights       |
| choice of the next token     |                    | two attention units                |
| guesses of repeated text     | <----------------- | vector unit: norm, SiLU, rotary    |
+------------------------------+  20 best candidates| converter to INT8                  |
                                                    +------------------------------------+
                                                                      |
                                                    DDR4 memory: weights and KV cache
```

The model stays in the board's memory and is read once for up to four tokens at a time. One shared engine multiplies it by
the activations, 128 weights per clock cycle. The ARM processor starts each pass through a few registers and reads back the
20 best candidates for each position.

| Document | Contents |
| --- | --- |
| [Plan](doc/qwen3-plan.md) | Phases, what is done and what comes next |
| [Results](doc/qwen3-results.md) | Measurements, analysis and decisions |
| [Sizes](doc/qwen3-sizes.md) | Memory layout, registers, and work per token |
| [Board guide](doc/board-setup.md) | From the box to a chat on the KR260 |
| [Tester's guide](doc/board-testers.md) | Try it on your own KR260 or KV260, without building anything |
| [Number formats](doc/qwen3-numerics.md) | Exact integer arithmetic of every step |

## Getting started

Run everything from the repository root; `make` alone lists all targets. The Haskell tools run in a container, so the
host needs only Docker and `make` for them. The Python parts need [uv](https://docs.astral.sh/uv/), and the Python model
also an NVIDIA GPU.
Vivado 2025.2 is needed only for place and route.

```shell
make image          # build the container image, once
make test           # run the hardware tests
make synth          # generate Verilog, to temp/verilog

make setup          # install the Python packages and download the original model (4 GB)
make calibration    # generate the calibration text
make quantize       # make the 4-bit model
make chat           # chat with the quantised model

make simulate PROMPT='The capital of France is' NEW=10    # let the simulated chip write text, 30 s per token
make check-model    # run the complete model in simulated hardware and compare it with Python
make synth-blocks   # size and speed of each block, with Vivado
make bitstream      # build the complete chip, to temp/board/openllm.bit
make check-netlist  # compare one layer of that chip, as Vivado built it, with Python
make check-memory   # run the memory test on simulated hardware, about a minute
make bitstream-memory  # build the memory test for the board, to temp/board-memory/openllm.bit
make board-package  # collect everything that the board needs, then: make board-copy BOARD=ubuntu@<address>
```

`tools/container.sh <command>` runs any other command in `haskell/` inside the container. VS Code's Haskell extension
also uses the container, through `tools/hls.sh`.

## Repository

| Folder | Contents |
| --- | --- |
| [`haskell/src/OpenLLM`](haskell/src/OpenLLM) | The hardware |
| [`haskell/test`](haskell/test) | Its tests, with vectors from the Python model |
| [`interface`](interface) | Registers and memory layout for the software, exported from the Haskell code (`make interface`) |
| [`host`](host) | The software that drives the chip: text, chat format and random choice |
| [`python`](python) | Quantisation, the exact integer model and evaluation |
| [`board`](board) | Set-up and commands on the board |
| [`tools`](tools) | Simulation with Verilator, and Vivado scripts |

## Tests

| | `make test` | `make check-model` |
| --- | --- | --- |
| Runs | The Haskell code | The generated Verilog, with Verilator |
| Covers | Every block, and small complete models with random weights | Qwen3-1.7B with all 28 layers |
| Compared with | Test vectors from Python, and the same arithmetic in plain integers | The 20 best candidates of the Python model |

`make check-netlist` compares one layer of the netlist that Vivado made from the Verilog, since Vivado can make mistakes too:
see [the first run on a real board](doc/qwen3-results.md#first-run-on-a-real-board).

`make test-host` tests the software that drives the chip, in a few seconds.

To run only some hardware tests:

```shell
make test ARGS='--test-options="--match Transformer"'
```

## Board

<p align="center">
  <img src="doc/SK-KR260-G.jpeg" width="480" alt="AMD Kria KR260 board: the module with the FPGA sits under the fan, with four Ethernet ports, four USB ports, DisplayPort and the power socket along the front edge">
</p>

<p align="center">
  <sub>AMD Kria KR260 Robotics Starter Kit (SK-KR260-G). Picture: AMD, data sheet DS988. This project is not affiliated with or
  endorsed by AMD.</sub>
</p>

The target is the **AMD Kria KR260** (`xck26-sfvc784-2LV-c`): 117,120 LUTs, 1,248 DSPs, 144 block RAMs, 64 UltraRAMs,
4 GB of DDR4 and an ARM processor that runs Linux. Vivado 2025.2 supports this part without a licence, up to and
including the bitstream. The KV260 carries the same K26 module, so the same results should apply to it.

## Author and partnerships

Created by Christophe Alexandre ([chris-ch](https://github.com/chris-ch)).

The design is meant to go further than one model on one board. Partners are welcome to take it there together: other
models, other FPGAs, or a product that needs a language model running locally, without a cloud. To start a conversation,
open an [issue](https://github.com/chris-ch/openllm-clash/issues).

## Thanks

To [Christiaan Baaij](https://github.com/christiaanb), who ran this design on a real board for the first time. His help was
instrumental: his tests and logs on his own KR260 made it possible to find the fault in the first chip, and showed that the
corrected one works.

## Licence

[MIT](LICENSE). The Qwen3 model has its own licence, from the Qwen team. Much of the code was written with Claude, an AI
assistant by Anthropic.
