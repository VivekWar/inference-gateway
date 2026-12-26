# Which CPU optimizations help?

Use standard FP32 for mixed traffic. For repeated text, try prompt lookup. Consider INT8 when weight storage is the constraint and changed outputs are acceptable.

| Paired comparison | FP32 tokens/s | Alternative tokens/s | Matching token sequences |
|---|---:|---:|---:|
| Prompt lookup, copying | 94.31 | 109.78 | 8/8 |
| Prompt lookup, general | 93.29 | 89.38 | 8/8 |
| Prompt lookup, combined | 93.75 | 97.70 | 16/16 |
| INT8 projections, combined | 92.80 | 72.59 | 10/16 |

## Reproduction

Run `make bench-lookup` and `make bench-int8` separately. The [driver](../engine/optimization_benchmark.py) uses eight fixed prompts twice, alternating the order of each pair, with two CPU threads, one slot, greedy decoding and a 40-token limit. It warms each model once. Timing starts after tokenization and covers scheduler submission through receipt of the terminal output. HTTP and model loading are excluded. The contiguous KV backend isolates decoding changes from page reuse.

For each row, divide total generated tokens including EOS by total elapsed seconds. Each comparison has its own FP32 baseline. The two runs of each prompt repeat the same input. Eight unique prompts are too few to characterize model quality or forecast production performance.

## Prompt lookup

[Raw lookup trials](lookup.csv) · [Verifier](../engine/speculative.py)

The scheduler finds a previous occurrence of the current suffix, matching 2–8 tokens. It proposes up to four following tokens and checks them with one causal FP32 pass. At the first disagreement it emits the model's correction and rolls back the unverified KV tail. An entirely correct proposal earns an extra model-predicted token unless EOS is reached. A competing request restores ordinary batched decoding.

The model accepted 72 of 112 proposed tokens on copy prompts and just 2 of 48 on general prompts. Aggregate rates were 16.4% higher and 4.2% lower, respectively. The driver checks exact token agreement. Tests separately cover mismatch positions, EOS, bonus tokens, page rollback and serving with a warm prefix.

## Weight-only INT8

[Raw INT8 trials](int8.csv) · [Tensor accounting](../docs/QUANTIZATION.md)

The decoder keeps tied embeddings, the output head, normalization and KV cache in FP32. Persistent non-KV tensor storage decreased from 538,326,272 to 220,443,392 bytes, including scale and position buffers. This is a 59.1% reduction in those tensors, not a measurement of process memory. Throughput fell by 21.8%. Three of the eight distinct prompts produced different token sequences, repeated across two runs. Exact agreement does not measure answer quality.
