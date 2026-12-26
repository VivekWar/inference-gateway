"""Paired offline generation trials with identical prompts and cold KV pages."""
import argparse
import csv
import sys
import time

import torch

from .model import Decoder
from .scheduler import Scheduler

PROMPTS = [
    ("copy", "Repeat the following text exactly: The blue train stops at the old station near the river every morning before the sun rises."),
    ("copy", "Copy this line verbatim: apples, oranges, lemons, pears, apples, oranges, lemons, pears, apples, oranges, lemons, pears."),
    ("copy", "Repeat exactly: red green blue orange yellow red green blue orange yellow red green blue orange yellow"),
    ("copy", "Write this code exactly: def square(x): return x * x"),
    ("general", "Why does ice float on water?"),
    ("general", "What is a compiler? Give a short example."),
    ("general", "Name three planets in the solar system."),
    ("general", "Describe a rainy afternoon in one paragraph."),
]


def measure(engine, text):
    job = engine.job([{"role": "user", "content": text}], 40)
    before = engine.stats()
    start = time.perf_counter()
    engine.pending.put(job)
    while True:
        event = job.output.get(timeout=30)
        if event is None:
            raise RuntimeError("generation failed")
        if event[1]:
            break
    elapsed = time.perf_counter() - start
    after = engine.stats()
    counters = [after[k] - before[k] for k in ("drafted", "accepted", "verifications")]
    return job.generated, elapsed, counters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--int8", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    baseline = Decoder(slots=1, paged=False)
    if args.int8:
        from .quantized import QuantizedDecoder
        alt = QuantizedDecoder(slots=1, paged=False)
        if alt.backend == "fp32":
            raise RuntimeError("INT8 kernel unavailable")
        name = "int8"
    else:
        alt = Decoder(slots=1, paged=False)
        name = "lookup4"
    modes = {"fp32": Scheduler(baseline), name: Scheduler(alt, 0 if args.int8 else 4)}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["trial", "prompt", "type", "mode", "tokens", "seconds", "drafted",
                     "accepted", "verifications", "exact", "common_prefix", "weight_bytes"])
    fp_size = baseline.weight_bytes()
    try:
        for engine in modes.values():
            measure(engine, "Say hello.")
        for trial in range(2):
            for index, (kind, prompt) in enumerate(PROMPTS):
                order = list(modes) if (index + trial) % 2 else list(reversed(modes))
                results = {k: measure(modes[k], prompt) for k in order}
                target = results["fp32"][0]
                for k, (tokens, elapsed, counts) in results.items():
                    prefix = 0
                    for a, b in zip(tokens, target):
                        if a != b:
                            break
                        prefix += 1
                    size = alt.weight_bytes() if k == "int8" else fp_size
                    writer.writerow([trial+1, index, kind, k, len(tokens), round(elapsed, 6),
                                     *counts, int(tokens == target), prefix, size])
                    if not args.int8 and tokens != target:
                        raise RuntimeError(f"greedy mismatch at prompt {index}, position {prefix}")
                sys.stdout.flush()
    finally:
        for engine in modes.values():
            engine.close()


if __name__ == "__main__":
    main()
