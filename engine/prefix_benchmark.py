"""Paired CPU prefill measurements. No decoding, HTTP, or network time."""
import csv
import sys
from time import perf_counter_ns

import torch
from tokenizers import Tokenizer

from .model import Decoder, ROOT
from .pages import PageTable


def main():
    torch.set_num_threads(2)
    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    text = ("A replica processes prompts in parallel. Measure queue delay and output "
            "tokens per second before increasing the concurrency limit. ") * 20
    prefix = tokenizer.encode(text).ids[:224]
    assert len(prefix) == 224
    models = {"fixed": Decoder(1, 256, paged=False), "cold": Decoder(1, 256),
              "warm": Decoder(1, 256)}
    for model in models.values():
        model.prefill(0, prefix + [17])
        model.release(0)

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["trial", "mode", "prompt_tokens", "reused_tokens", "prefill_ms", "next_id"])
    modes = list(models)
    for i in range(12):
        ids = prefix + tokenizer.encode(f"Question {i}: What should we measure?").ids
        results = {}
        for mode in modes:
            model = models[mode]
            if mode == "cold":
                model.pages = PageTable(1, 256)
            before = model.pages.reused if model.pages else 0
            start = perf_counter_ns()
            logits = model.prefill(0, ids)
            elapsed = (perf_counter_ns() - start) / 1e6
            reused = model.pages.reused - before if model.pages else 0
            results[mode] = logits
            model.release(0)
            writer.writerow([i + 1, mode, len(ids), reused, round(elapsed, 3), logits.argmax().item()])
        for mode in ("cold", "warm"):
            torch.testing.assert_close(results[mode], results["fixed"], atol=2e-4, rtol=2e-4)
            assert results[mode].argmax() == results["fixed"].argmax()
        modes = modes[1:] + modes[:1]


if __name__ == "__main__":
    main()
