# Quantized model in Python

Phase 1 of the [implementation plan](../doc/qwen3-plan.md): the original Qwen3-1.7B as a baseline, and
our 4-bit version of it. Needs [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with 8 GB.

Run everything from the repository root. `make` alone lists all targets.

```shell
make setup                     # install the packages and download the original model, 4 GB
make calibration               # calibration text, once
make quantize                  # writes data/quantized/gptq-32

make chat                      # talk to our model: 4-bit weights, INT8 activations and KV cache
make chat LLM=gptq-32          # 4-bit weights only
make chat LLM=original         # talk to the original
make perplexity                # under a minute
make thinking                  # GSM8K and MATH-500 problems, about 45 minutes
make overnight                 # 100 more GSM8K problems on all three models, 3 to 4 hours
make thinking-integer          # the same 140 problems on the exact integer model, about 25 hours; 9 hours at a time
make thinking-integer-status   # how far that is, and the scores so far
make compare                   # scores of the three models side by side
make models                    # what you can use as LLM=
```

Models, test sets and results are kept in `data/`, which git ignores.

Thinking answers are sampled with the settings Qwen recommends, so a score on a few dozen problems is
noisy: compare models on the same problems, and treat differences of a few answers as no difference.

Results and what we concluded from them are in [doc/qwen3-results.md](../doc/qwen3-results.md).
