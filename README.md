# OpenLLM Clash

__WORK IN PROGRESS__

Open large language models on an FPGA, written in Haskell and compiled to Verilog with
[Clash](https://clash-lang.org/). The first target is **Qwen3-1.7B**, with thinking mode, 4-bit weights,
INT8 activations and KV cache, and an 8K context.

> **Status:** the complete Qwen3-1.7B runs in simulated hardware and generates the same text as our
> quantised model in Python. The complete chip for the AMD Kria KR260 is built, but has not run on a real
> board yet.

<p align="center">
  <a href="https://github.com/QwenLM/Qwen3"><img src="assets/logo_qwen3.png" width="400" alt="Qwen3 logo"></a>
</p>

<p align="center">
  <sub>The Qwen3 logo belongs to the Qwen team and is used only to identify the model.
  This project is not affiliated with or endorsed by the Qwen team.</sub>
</p>

## How it works

The model stays in the board's DRAM and is read once for up to four tokens at a time. One shared engine multiplies it
by the activations, 128 weights per clock cycle. Around it are two attention units, a vector unit for RMSNorm, SiLU and
the rotary encoding, and a converter to INT8. The ARM processor starts each pass through a few registers and reads back
the 20 best candidates after each token, or lets the chip choose and write the whole answer on its own.

| | Complete chip | Share of the KR260 |
| --- | --- | --- |
| Clock | 250 MHz | |
| LUTs | 40,682 | 35% |
| DSPs | 606 | 49% |
| Block RAM, UltraRAM | 69.5, 12 | 48%, 19% |
| Estimated speed, writing | 24 tokens/s on average for maths answers, by guessing repeated text | |
| Estimated speed, reading a prompt | 1,000 tokens in 15 s | |

| Document | Contents |
| --- | --- |
| [Plan](doc/qwen3-plan.md) | Phases, what is done and what comes next |
| [Results](doc/qwen3-results.md) | Measurements, analysis and decisions |
| [Sizes](doc/qwen3-sizes.md) | Memory layout, registers, and work per token |
| [Board guide](doc/board-setup.md) | From the box to a chat on the KR260 |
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
make check-writing  # let the simulated chip write on its own, and compare with the software's choices
make synth-blocks   # size and speed of each block, with Vivado
make bitstream      # build the complete chip, to temp/board/openllm.bit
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

## Background

This project continues [llama2.clash](https://github.com/chris-ch/llama2.clash), a Haskell/Clash implementation of the
Llama 2 decoder inspired by Andrej Karpathy’s minimalist C reference [llama2.c](https://github.com/karpathy/llama2.c).
That project started after I first ported `llama2.c` to plain Haskell in
[llama2.hs](https://github.com/chris-ch/llama2.hs), which naturally led to the next question:

> *What would it look like to push the same architecture all the way into hardware description with Clash?*

It showed that a transformer decoder can be expressed in idiomatic Haskell and still be synthesised to Verilog. The
Qwen3 hardware is a new design. The last version with the Llama 2 decoder is kept under the tag
[`llama2-final`](https://github.com/chris-ch/openllm-clash/tree/llama2-final).
