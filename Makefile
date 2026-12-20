# Run everything from the repository root; `make` alone lists the targets.

# Hardware (Haskell/Clash, in the container)
MODEL ?= model-260k
MODE  ?= full
ARGS  ?=
MHZ   ?= 300
CHIP_MHZ ?= 250

CONTAINER := tools/container.sh
IMAGE     := openllm-haskell:local

# model-260k is on by default in openllm.cabal, so switch it off for other models.
FLAGS := $(if $(filter model-260k,$(MODEL)),-f model-260k,-f $(MODEL) -f -model-260k)

# Qwen3 model (Python, on the host GPU)
LLM      ?= w4a8
GROUP    ?= 32
PER_SET  ?= 20
PROMPT   ?= The capital of France is
NEW      ?= 4
REVISION := 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e

PYTHON  := uv run --project python python
# A file in python/formats/ wins over a folder in data/quantized/.
LLM_DIR := $(if $(filter original,$(LLM)),data/qwen3-1.7b,$(or $(wildcard python/formats/$(LLM).json),data/quantized/$(LLM)))

.DEFAULT_GOAL := help
.PHONY: help image build run test test-full synth synth-blocks image-model check-model bitstream shell \
        setup models chat perplexity thinking overnight compare lookup ranges integer check-integer sweep-integer vectors logits calibration quantize sweep-weights sweep-scales sweep-int8

help: ## List the targets
	@awk -F ':.*## ' '/^##@/ {printf "\n%s\n", substr($$0, 5)} /^[a-z0-9-]+:.*## / {printf "  %-14s %s\n", $$1, $$2}' Makefile
	@echo
	@echo "LLM is one of the names from 'make models' (default: $(LLM)). Examples:"
	@echo "  make chat LLM=original ARGS=--no-think"
	@echo "  make thinking LLM=gptq-32 PER_SET=20"
	@echo "  make run MODEL=model-15m ARGS='--temperature 0 --seed 123 \"Hi\"'"
	@echo "  make synth MODEL=model-nano MODE=hierarchical"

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

compare: ## Compare the thinking scores of the three models so far
	@$(PYTHON) python/compare.py qwen3-1.7b gptq-32 w4a8

lookup: ## Tokens per pass if repeated text is guessed, from saved answers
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

build: ## Build the simulator (MODEL=)
	$(CONTAINER) cabal build exe:openllm $(FLAGS)

run: ## Run the simulator (MODEL=, ARGS=)
	$(CONTAINER) cabal run openllm $(FLAGS) -- $(ARGS)

test: ## Run the fast tests, 2 to 3 minutes
	$(CONTAINER) make test

test-full: ## Run the full tests on the 260K model
	$(CONTAINER) make test-full

synth: ## Generate Verilog (MODEL=, MODE=full or hierarchical)
	$(CONTAINER) ./synth.sh $(MODEL) $(MODE)

synth-blocks: ## Size and speed of the Qwen3 blocks on the KR260, needs Vivado, about 6 minutes (MHZ=300)
	$(CONTAINER) ./synth.sh model-nano blocks
	tools/synth-blocks.sh $(MHZ) engine quantiser value_sum attention_head vector_unit transformer accelerator

image-model: ## Write the model as the hardware reads it, to data/image/model.bin (917 MB)
	$(PYTHON) python/image.py

check-model: image-model ## Let simulated hardware generate text and compare it, about 10 minutes (PROMPT=, NEW=)
	$(PYTHON) python/expected_tokens.py --prompt "$(PROMPT)" --new $(NEW)
	$(CONTAINER) ./synth.sh model-nano blocks accelerator
	tools/simulate-model.sh

bitstream: ## Build the complete chip for the KR260, to temp/board/openllm.bit, needs Vivado (CHIP_MHZ=)
	$(CONTAINER) ./synth.sh model-nano blocks accelerator
	tools/build-board.sh $(CHIP_MHZ)

shell: ## Open a shell in the container
	$(CONTAINER) bash
