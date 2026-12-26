# Continuous batching on one CPU worker

With four simultaneous clients and the same 16 prompts, the median aggregate generation rate increased from **103.2 to 157.9 tokens/s**. Both settings use the same decoder and original fixed KV cache. This comparison keeps paging disabled to isolate the batching effect. This experiment measures the effect of letting the worker batch multiple requests.

| Metric | One active request | Up to four active requests |
|---|---:|---:|
| Aggregate generated tokens/s | 103.2 | 157.9 |
| Completed requests/s | 3.90 | 5.98 |
| Time to first nonempty content, p95 | 938 ms | 140 ms |
| End-to-end latency, p50 | 948 ms | 656 ms |
| End-to-end latency, p95 | 1,201 ms | 778 ms |
| Successful requests | 64/64 | 64/64 |

## Reproduction

1. From a prepared checkout run `make test-cpu`, then `make bench-cpu > /tmp/smollm2-run.csv`. Compare with [the original measurements](cpu.csv).
2. The benchmark uses a local Apple silicon Mac, Go 1.27.4, Python 3.12.15 and PyTorch 2.15.0 in FP32 with two CPU threads. The Go client and gateway communicate with the Python worker over loopback. No GPU or remote generation service participates.
3. [The driver](../engine/benchmark.py) warms the worker with four excluded requests. Four paired trials alternate which setting runs first. Each trial uses four closed-loop clients and 16 requests. The gateway queues requests beyond the admission limit. Time in that queue counts toward both latency metrics.
4. Each prompt asks for one sentence explaining why an integer from 0 through 15 is an integer. Generation is greedy with a 32-token cap. Every trial generated 423 tokens including any end-of-sequence tokens. Streaming clients require content and a terminal record. Each trial verifies that the weighted decode batch counts plus the 16 prefill outputs equal the reported token count.
5. Throughput is total generated tokens divided by trial wall time, including prefill and HTTP overhead. Each cell reports the median across four trials per setting, except for the summed successes. Per-trial percentiles use nearest rank. With only 16 requests, p95 is the slowest request in each trial.

## Interpretation

The one-slot baseline queues three clients under steady load. Four slots let those clients enter the worker sooner and share decode operations. The first-content result includes this change in queueing. It does not isolate the speed of the first model forward pass. The experiment does not establish a per-user token rate, the isolated gain from KV caching, or performance on other models, GPUs or long prompts.

All 128 measured responses completed. In a separate correctness test, serial and grouped generation returned identical token IDs for all 16 prompts. This checks implementation consistency, not the factual quality of the outputs.
