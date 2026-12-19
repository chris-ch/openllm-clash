"""Write calibration text: the original model's own thinking output.

    uv run python calibration.py

Two thirds maths and one third general questions. The maths problems come from the end of the
test sets, so they never overlap the ones evaluate.py uses from the start.
"""
import time

import torch
from safetensors.torch import save_file

from common import DATA, THINKING_SAMPLING, load, problems
from evaluate import INSTRUCTION

PATH = DATA / "calibration" / "thinking.safetensors"
LENGTH = 2048
BATCH = 12

GENERAL = [
    "Explain how a refrigerator keeps food cold.",
    "Write a Python function that merges two sorted lists, and explain its running time.",
    "Summarise the causes of the First World War.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Compare electric cars and petrol cars for someone who drives 20 km a day.",
    "Translate into French and explain the grammar: 'If I had known, I would have come earlier.'",
    "What should I consider before adopting a dog while living in a small flat?",
    "Explain the difference between a virus and a bacterium to a ten-year-old.",
    "My SQL query with two LEFT JOINs returns duplicate rows. How do I find out why?",
    "Plan a three-day trip to Lisbon for a family with two young children.",
    "Is it ethical to use animals in medical research? Give both sides.",
    "Design a simple REST API for a library that lends books.",
]


@torch.inference_mode()
def main():
    every = problems(10_000)
    maths = [p["question"] + INSTRUCTION
             for name in ("gsm8k", "math500")
             for p in [q for q in every if q["id"].startswith(name)][-12:]]
    prompts = maths + GENERAL
    tokenizer, model = load()
    sequences = []
    for start in range(0, len(prompts), BATCH):
        began = time.time()
        texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                               add_generation_prompt=True) for p in prompts[start:start + BATCH]]
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        torch.manual_seed(1000 + start)
        output = model.generate(**inputs, max_new_tokens=LENGTH, **THINKING_SAMPLING)
        pad = tokenizer.pad_token_id
        sequences += [row[row != pad].cpu() for row in output]
        print(f"{len(sequences)}/{len(prompts)}  {time.time() - began:.0f}s", flush=True)
    # One stream cut into equal pieces, so that short answers are not padded.
    stream = torch.cat(sequences)
    pieces = stream[:len(stream) // LENGTH * LENGTH].view(-1, LENGTH)
    PATH.parent.mkdir(parents=True, exist_ok=True)
    save_file({"input_ids": pieces.contiguous()}, PATH)
    print(tuple(pieces.shape), PATH)


if __name__ == "__main__":
    main()
