# Run everything from the repository root; `make` alone lists the targets.

# Hardware (Haskell/Clash, in the container)
ARGS     ?=
BLOCKS   ?=
MHZ      ?= 300
CHIP_MHZ ?= 250
BOARD    ?= ubuntu@kria

CONTAINER := tools/container.sh
ACCELERATOR := temp/verilog/accelerator/OpenLLM.Board.Accelerator.acceleratorTop/accelerator.v
MEMORY_TEST := temp/verilog/memory_test/OpenLLM.Board.MemoryTest.memoryTestTop/memory_test.v
SIMULATOR   := temp/simulator/accelerator/build/Vdesign
NETLIST_SIMULATOR := temp/simulator/netlist/build/Vdesign
MEMORY_SIMULATOR := temp/simulator/memory_test/build/Vdesign
IMAGE_FILE  := data/image/model.bin
IMAGE     := openllm-haskell:local

# Qwen3 model (Python, on the host GPU)
LLM      ?= w4a8
GROUP    ?= 32
PER_SET  ?= 20
HOURS    ?= 9
PROMPT   ?= The capital of France is
NEW      ?= 4
LAYERS   ?= 28
REVISION := 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e

PYTHON  := uv run --project python python
HOST    := uv run --project host python
# A file in python/formats/ wins over a folder in data/quantized/.
LLM_DIR := $(if $(filter original,$(LLM)),data/qwen3-1.7b,$(or $(wildcard python/formats/$(LLM).json),data/quantized/$(LLM)))

# An active Python environment would only cause warnings.
unexport VIRTUAL_ENV

.DEFAULT_GOAL := help
.PHONY: help image build test interface synth synth-blocks image-model simulate simulate-chat check-model check-netlist check-memory test-host bitstream bitstream-memory board-package board-download board-copy shell \
        setup models chat perplexity thinking overnight thinking-integer thinking-integer-status check-thinking-integer compare lookup ranges integer check-integer sweep-integer vectors logits calibration quantize sweep-weights sweep-scales sweep-int8

help: ## List the targets
	@awk -F ':.*## ' '/^##@/ {printf "\n%s\n", substr($$0, 5)} /^[a-z0-9-]+:.*## / {printf "  %-14s %s\n", $$1, $$2}' Makefile
	@echo
	@echo "LLM is one of the names from 'make models' (default: $(LLM)). Examples:"
	@echo "  make chat LLM=original ARGS=--no-think"
	@echo "  make thinking LLM=gptq-32 PER_SET=20"
	@echo "  make synth BLOCKS='engine vector_unit'"
	@echo "  make simulate PROMPT='The capital of France is' NEW=10"

##@ Qwen3 model (Python)

setup: ## Install the Python packages and download the original model (4 GB)
	uv sync --project python
	uv run --project python hf download Qwen/Qwen3-1.7B --revision $(REVISION) --local-dir data/qwen3-1.7b

models: ## List the models you can use as LLM=
	@test ! -d data/qwen3-1.7b || echo original
	@basename -s .json python/formats/*.json
	@test ! -d data/quantized || ls data/quantized

chat: ## Chat with a model (LLM=, ARGS=--no-think)
	$(PYTHON) python/chat.py --model $(LLM_DIR) $(ARGS)

perplexity: ## Measure perplexity, under a minute (LLM=)
	$(PYTHON) python/evaluate.py perplexity --model $(LLM_DIR) $(ARGS)

thinking: ## Run the thinking problems, about 45 minutes, resumable (LLM=, PER_SET=)
	$(PYTHON) python/evaluate.py thinking --model $(LLM_DIR) --per-set $(PER_SET) $(ARGS)

overnight: ## 100 more GSM8K problems on all three models, 3 to 4 hours, resumable
	systemd-inhibit --what=idle:sleep --who=openllm --why="thinking problems" sh -ec '\
		for model in data/qwen3-1.7b data/quantized/gptq-32 python/formats/w4a8.json; do \
			$(PYTHON) python/evaluate.py thinking --only gsm8k --per-set 120 --model $$model; \
		done'
	@$(MAKE) --no-print-directory compare

thinking-integer: ## Thinking problems on the exact integer model, about 24 hours in all; stops after HOURS=9 and continues next time
	systemd-inhibit --what=idle:sleep --who=openllm --why="thinking problems" \
		$(PYTHON) python/integer_thinking.py --hours $(HOURS) $(ARGS)
	@$(PYTHON) python/compare.py w4a8 integer

thinking-integer-status: ## How far the integer model's thinking problems are, and the scores so far
	@$(PYTHON) python/integer_thinking.py --status
	@$(PYTHON) python/compare.py w4a8 integer

check-thinking-integer: ## Check that the faster integer model gives the same numbers, bit for bit
	$(PYTHON) python/integer_thinking.py --check

compare: ## Compare the thinking scores of the three models so far
	@$(PYTHON) python/compare.py qwen3-1.7b gptq-32 w4a8

lookup: ## Speed of writing with guessed tokens, from saved answers, half a minute
	$(PYTHON) python/lookup.py $(ARGS)

ranges: ## Largest values at every step over full contexts, about a minute and a half (LLM=)
	$(PYTHON) python/ranges.py --model $(LLM_DIR)

integer: ## Perplexity of the exact integer model, about 7 minutes (ARGS=--windows 10)
	$(PYTHON) python/integer.py $(ARGS)

check-integer: ## Check the integer model against plain arithmetic, a few seconds
	$(PYTHON) python/integer.py --check
	$(PYTHON) python/check_vectors.py

sweep-integer: ## Loss of each integer step, and full contexts, about 7 minutes
	$(PYTHON) python/sweep_integer.py steps
	$(PYTHON) python/sweep_integer.py long

vectors: ## Write the test vectors for the RTL and check them
	$(PYTHON) python/vectors.py
	$(PYTHON) python/check_vectors.py

logits: ## Save reference logits in full precision (LLM=)
	$(PYTHON) python/evaluate.py logits --model $(LLM_DIR) $(ARGS)

calibration: ## Generate the calibration text, about 5 minutes, needed once
	$(PYTHON) python/calibration.py

quantize: ## Make the 4-bit model gptq-GROUP, about 3 minutes (GROUP=)
	$(PYTHON) python/gptq.py --group $(GROUP) $(ARGS)

sweep-weights: ## Compare plain 4-bit rounding at several group sizes
	$(PYTHON) python/sweep_weights.py $(ARGS)

sweep-scales: ## Compare 8-bit encodings of the group scales (GROUP=)
	$(PYTHON) python/sweep_scales.py --model data/quantized/gptq-$(GROUP) $(ARGS)

sweep-int8: ## Compare INT8 formats for activations and KV cache
	$(PYTHON) python/sweep_int8.py

##@ Hardware (Haskell/Clash, in the container)

image: ## Build the container image (first time, or after Dockerfile changes)
	docker build \
		--build-arg PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
		--build-arg USER_UID=$$(id -u) --build-arg USER_GID=$$(id -g) \
		--tag $(IMAGE) .devcontainer

build: ## Compile the Haskell code and its tests
	$(CONTAINER) cabal build lib:openllm test:openllm-test

test: ## Run the tests (ARGS='--test-options="--match Transformer"')
	$(CONTAINER) cabal test openllm-test --test-show-details=direct $(ARGS)

interface: ## Export the registers and memory layout for the software, after changing them in Haskell
	$(CONTAINER) cabal build exe:interface
	@mkdir -p interface
	$(CONTAINER) cabal run --verbose=0 exe:interface > interface/interface.json.part
	mv interface/interface.json.part interface/interface.json

synth: ## Generate Verilog, to temp/verilog (BLOCKS=, default all)
	$(CONTAINER) ./synth.sh $(BLOCKS)

synth-blocks: ## Size and speed of the Qwen3 blocks on the KR260, needs Vivado, about 6 minutes (MHZ=300)
	$(CONTAINER) ./synth.sh
	tools/synth-blocks.sh $(MHZ) engine quantiser value_sum attention_head vector_unit transformer accelerator

bitstream: $(ACCELERATOR) ## Build the complete chip for the KR260, to temp/board/openllm.bit, needs Vivado (CHIP_MHZ=)
	tools/build-board.sh accelerator temp/board $(CHIP_MHZ)

bitstream-memory: $(MEMORY_TEST) ## Build the memory test for the KR260, to temp/board-memory/openllm.bit, needs Vivado (CHIP_MHZ=)
	tools/build-board.sh memory_test temp/board-memory $(CHIP_MHZ)

shell: ## Open a shell in the container
	$(CONTAINER) bash

##@ The complete model on simulated hardware

simulate: $(SIMULATOR) $(IMAGE_FILE) ## Let the simulated chip write text, about 30 seconds per pass (PROMPT=, NEW=, ARGS=)
	$(HOST) host/generate.py "$(PROMPT)" --new $(NEW) $(ARGS)

simulate-chat: $(SIMULATOR) $(IMAGE_FILE) ## Chat with the simulated chip, very slow (ARGS=--no-think)
	$(HOST) host/generate.py --chat $(ARGS)

check-model: $(SIMULATOR) $(IMAGE_FILE) ## Compare the simulated chip with the Python model, about 6 minutes (PROMPT=, NEW=, LAYERS=)
	$(PYTHON) python/expected_tokens.py --prompt "$(PROMPT)" --new $(NEW) --layers $(LAYERS)
	$(HOST) host/check.py

check-netlist: $(NETLIST_SIMULATOR) $(IMAGE_FILE) ## Compare one layer of the chip as Vivado built it with the Python model, needs `make bitstream`, about 10 minutes
	$(PYTHON) python/expected_tokens.py --prompt "$(PROMPT)" --new $(NEW) --layers 1 --out temp/model/expected-1.json
	$(HOST) host/check.py --netlist

check-memory: $(MEMORY_SIMULATOR) ## Run the memory test on simulated hardware, about a minute
	$(HOST) host/memory_test.py

test-host: ## Test the software that drives the chip, a few seconds
	uv run --project host pytest -q host

image-model: ## Write the model as the hardware reads it, to data/image/model.bin (917 MB)
	$(PYTHON) python/image.py

##@ The KR260 board

board-package: $(IMAGE_FILE) ## Collect chips, software and model for the board in temp/kr260/openllm (needs both bitstreams)
	tools/package-board.sh temp/kr260/openllm $(CHIP_MHZ)

board-download: board-package ## The same as one file for testers, with licences and guide, in temp/download
	tools/package-download.sh temp/kr260/openllm temp/download

board-copy: ## Copy that folder to the board (BOARD=ubuntu@kria)
	rsync -a --partial --info=progress2 temp/kr260/openllm $(BOARD):

HARDWARE := $(shell find haskell/src -name '*.hs') haskell/openllm.cabal haskell/synth.sh

$(ACCELERATOR): $(HARDWARE)
	$(CONTAINER) ./synth.sh accelerator
	@touch $@

$(MEMORY_TEST): $(HARDWARE)
	$(CONTAINER) ./synth.sh memory_test
	@touch $@

$(SIMULATOR): $(ACCELERATOR) tools/simulator.cpp tools/simulator.sh
	tools/simulator.sh build accelerator

$(NETLIST_SIMULATOR): temp/board/openllm.bit tools/netlist.tcl tools/netlist.py tools/simulator.cpp
	tools/simulator.sh build netlist

$(MEMORY_SIMULATOR): $(MEMORY_TEST) tools/simulator.cpp tools/simulator.sh
	tools/simulator.sh build memory_test

$(IMAGE_FILE): python/image.py interface/interface.json $(wildcard data/quantized/gptq-32/weights.safetensors)
	$(PYTHON) python/image.py
