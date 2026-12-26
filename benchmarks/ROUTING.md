# Does routing by recent prompt history help?

Two local SmolLM2-135M worker processes handled 192 measured requests. For repeated documents, affinity increased the share of prompt tokens reused from 63.6% to 77.7%. For unrelated documents, both policies reused 7.5%. All paired responses agreed in text and token count.

| Trace, 24 requests per trial | Policy | Reused / prompt tokens per trial | Mean total request time | Mean of median first-content times |
|---|---|---:|---:|---:|
| Shared | Least active | 3,456 / 5,438 | 2.631 s | 21.82 ms |
| Shared | Affinity | 4,224 / 5,438 | 2.422 s | 20.80 ms |
| Unique | Least active | 384 / 5,136 | 3.449 s | 72.00 ms |
| Unique | Affinity | 384 / 5,136 | 3.408 s | 71.62 ms |

## Method

Run `make bench-routing > /tmp/routing.csv` after setup. [Recorded trials](routing.csv) · [Trace generator](../engine/routing_trace.py) · [Benchmark driver](../engine/routing_benchmark.py)

Each policy runs twice, reversing the order on the second pass. Each trial starts two fresh processes with one PyTorch thread and two slots each. A direct warm-up primes each worker without seeding gateway hints. The shared trace repeats four documents in AABBCCDD order with different follow-up questions. The unique trace uses distinct topics and opening text. Both request up to eight generated tokens. Requests run serially to isolate locality. Each worker received 12 requests per trial.

The gateway used a routing hint on 20 of 24 shared requests. The reuse counts come from independent worker KV counters. Common system tokens can be shared even between otherwise unrelated prompts. Total request time sums wall time for all 24 responses, excluding worker startup and warm-up.

The shared trace took 7.9% less time on average. Identical outputs and paired order help isolate routing, but two runs on one Mac cannot predict production latency. This trace deliberately splits repeated prefixes under round robin, which is how least-active breaks ties with no outstanding requests. It does not establish a gain under saturation. Separate Go tests cover capacity spillover, outstanding workload, TTL, queue behavior and failure isolation.

## Policy and limits

The gateway holds at most 128 successful prefix fingerprints per worker, using SHA-256 on the endpoint, model selector, authorization scope and the first 128, 256, 512 or 1,024 bytes. Hints expire after two minutes and are cleared when a circuit opens. The matching worker can still miss if its own cache evicted the corresponding tokens. No model response is cached or substituted by the gateway.

The affinity score is estimated outstanding work minus the longest matching prefix length divided by four. Work counts one unit plus the estimated prompt tokens (bytes divided by four, capped at 512) and the requested output budget (capped at 256). These are scheduling heuristics. Full, unavailable and incompatible replicas are skipped. Actual KV reuse requires exact token equality in the worker.

## Mixed model check

Run `make test-mixed` after `make setup-mixed`. The 360M decoder was checked against local Transformers logits. The HTTP test checked nine cases across two models, including explicit pins, unknown model rejection, loss of the large process and fallback for a subsequent auto request. A failed request is never replayed. Fallback is an availability feature. The model selector has not been validated as a predictor of answer quality.
