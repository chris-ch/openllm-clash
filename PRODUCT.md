# Product

The first product target is **Qwen3-1.7B**, with thinking mode. Work is planned in
[doc/qwen3-plan.md](doc/qwen3-plan.md), and all sizes are in
[doc/qwen3-sizes.md](doc/qwen3-sizes.md).

**Design choices and constraints**

- Toolchain: Clash 1.8.2, GHC 9.8.4
- Model: Qwen3-1.7B
- Context: 8k tokens
- Weights: 4-bit, groups of 32 with one scale per group (~0.9 GB)
- KV cache: INT8 in DRAM, 448 MiB plus scales at full context
- Activations: INT8 at the multipliers, 32-bit hidden state between layers
- Compute: one shared engine with 256 multipliers, plus a 128-multiplier unit for V
- Memory access: one 512-bit AXI port, bursts of at most 64 beats (4 KiB)
- Addressing: 32 bits inside the 1.39 GB image; the accelerator adds the board's base address, set in a register

**Performance target** (estimates for the KR260)

- Generation: 17 tokens/s with an empty context, 13 tokens/s at 4k, 11 tokens/s at 8k
- Wait before the first output token: 5 s for a 100-token prompt, 52 s for 1,000 tokens
- Minimum clock: 240 MHz

**Prototype platform**

- AMD Kria KR260: 4 GB of DDR4, ARM processor running Linux, about $350
- Vivado 2025.2, no licence needed

**Not yet decided for Qwen3**

- Production device, board, bill of materials, price and schedule
