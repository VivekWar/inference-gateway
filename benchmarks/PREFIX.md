# Shared-prefix CPU benchmark

For 12 prompts sharing the first 224 tokens, median prompt processing time fell by **72.7%** with a warm prefix cache compared with the same paged implementation starting cold.

| Mode | Tokens reused per prompt | Median prefill | Range |
|---|---:|---:|---:|
| Original contiguous cache | 0 | 65.85 ms | 64.95–66.65 ms |
| Paged, cold | 0 | 65.75 ms | 64.93–68.18 ms |
| Paged, warm | 224 | 17.93 ms | 17.46–19.16 ms |

## Reproduce

Run `make bench-prefix > /tmp/prefix.csv` in a prepared checkout. The [driver](../engine/prefix_benchmark.py) uses three warmed copies of SmolLM2-135M-Instruct on the same Apple silicon CPU with two PyTorch threads. Each has one 256-token slot. The driver rotates mode order, resets the cold page table before timing, and retains the warm table across prompts. Each prompt ends in a different numbered question. [Raw measurements](prefix.csv) include the prompt lengths, reuse counts and next token IDs.

Timing starts after tokenization and stops when the next-token logits are ready. It includes prefix lookup and KV writes. All 12 pairs of paged results matched the contiguous baseline within the configured numerical tolerance and selected identical next tokens.

The shared prefix constitutes nearly the entire prompt. This experiment measures a favorable reuse scenario. It does not measure full-response latency, reduced process memory or performance on unrelated prompts. The similar cold and contiguous timings give no evidence that paging alone accelerates prefill. The implementation gathers pages before PyTorch attention and uses no custom GPU kernel.
