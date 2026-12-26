# Real replicas on one Mac

The [scaling test](../engine/scaling.py) and [failure drill](../engine/resilience.py) run actual SmolLM2 CPU processes on separate loopback ports. Each has an independent model, KV cache and scheduler. Machines, power and networking are shared. These experiments establish process-level behavior on one host.

## What happens if a worker dies during generation?

Run `make test-failover`. The test starts a private cluster, kills only its own first replica after receiving the first content, and checks output and gateway counters. An upstream unexpected EOF in the log is expected. The test tears down the private processes afterwards.

The initial implementation delimited streams by closing a connection. A crash looked like a clean EOF and the gateway incorrectly counted a partial response as complete. The local CPU worker now uses HTTP/1.1 chunks. It writes the zero-length terminating chunk only after the application terminal event. A mid-response crash aborts the downstream stream and counts as a failed generation. Clients must still verify their terminal records.

| Phase | Observed behavior |
|---|---|
| Warm-up | One successful generation per worker, identical output |
| Interrupted stream | One failure, no duplicate attempt on the other replica |
| Degraded operation | All eight further requests completed through the healthy replica, with output identical to warm-up |
| Restart | The test started a replacement at the original address. The circuit permitted a single recovery request after its configured 10-second cooldown |
| Rejoined | Four further requests succeeded, two on each worker |

[Recorded events](failover.json) show 14 completed requests and one deliberately interrupted generation. This drill uses round robin, a one-failure threshold and a controlled restart. The long-running `make cluster` command separately monitors child exits and attempts at most three replacements per worker. A hung but living process is subject to gateway deadlines, not process replacement.

## Is a second replica faster?

Run `make bench-scale > /tmp/scaling.csv`. Both configurations use a total of two PyTorch intra-op threads and four active slots. One process has two threads and four slots. Two processes have one thread and two slots each. The two-worker topology stores two model copies.

| Median of four trials | One worker | Two workers |
|---|---:|---:|
| Aggregate generated tokens per second | 133.0 | 105.7 |
| First nonempty content p95 | 140 ms | 94 ms |
| Full response p95 | 964 ms | 1,283 ms |
| Successful requests across trials | 64/64 | 64/64 |

The single process delivered more aggregate throughput. Two processes returned first content sooner and permitted independent failure recovery. The workload cannot isolate the effects of batch sizes, process overhead and split prefix caches.

[Raw results](scaling.csv) use the same four-client, 16-prompt trace per trial with 423 generated tokens each time. Both configurations were resident, warmed with four requests each and measured in alternating order. The Go load driver uses its own one-target forwarding hop in front of each measured gateway. The CSV limit column describes that outer hop. Worker counts come from the inner gateway. Each p95 is the slowest of 16 requests. The comparison does not imply performance on GPUs, multiple hosts or other workloads.
