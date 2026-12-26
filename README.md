# Inference Gateway

A Go gateway routes streaming requests to a local PyTorch CPU worker. The worker runs pretrained SmolLM2-135M-Instruct weights through a custom decoder with continuous batching and a paged KV cache with shared prompt prefixes. The demo runs without a cloud account, API key, GPU or Ollama.

**Measured on the fixed-cache baseline.** With four concurrent clients, changing admission from one to four active requests raised median aggregate generation throughput by 53% on one Mac. See the [CPU experiment](benchmarks/CPU.md) for the exact workload and trade-offs.

[Architecture and request flow](docs/ARCHITECTURE.md) · [Prefix cache measurements](benchmarks/PREFIX.md) · [Replica failover](benchmarks/REPLICAS.md)

## Run real inference

Install Go 1.22+, Make, curl and uv, then run `make setup` once. This creates a Python 3.12 virtual environment and fetches packages and a pinned, checksum-verified [SmolLM2 checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) (Apache 2.0). Allow about 1 GB for the local environment and weights, plus package caches. The following commands run offline.

```sh
make demo         # Stream one answer, then stop both processes
make test-cpu     # Check cached logits and exact generated token IDs
make bench-cpu    # Print a new eight-trial CSV to stdout
make bench-prefix # Compare cold, warm and fixed-cache prefill
make serve        # Keep the local gateway and CPU worker running
```

Open [the local dashboard](http://127.0.0.1:8090/) after starting the server. Select eight parallel requests to see four active slots and overflow queueing. Repeat a prompt to watch cumulative token reuse. The chart samples generated tokens every half-second. The mean batch size counts decode iterations only.

For a headless client check, run `node tests/dashboard.mjs` with Node 22+ while the server is idle. It executes the embedded client against the live endpoints using a minimal DOM substitute.

With `make serve` running, try this from another terminal.

```sh
curl -N http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"smollm2-135m","messages":[{"role":"user","content":"What is a queue?"}],"stream":true,"max_tokens":48}'
curl http://127.0.0.1:8090/status
curl http://127.0.0.1:8090/metrics
```

The included worker supports text-only greedy generation via `/v1/chat/completions` and `/api/generate`. Use model `smollm2-135m`, a combined 512-token context and up to 256 generated tokens. Its direct `/stats` URL is printed at launch. Ctrl-C stops the demo. Other API paths listed below require a supporting third-party worker.

## Run the API with Docker Compose

With Docker Compose, Python 3.11+ and curl installed, run these commands from the repository root. Stop any local demo using port 8090 first.

```sh
python3 -m engine.download
docker compose up --build
```

Compose mounts the verified weights read-only and publishes only the Go API on `127.0.0.1:8090`. Try the chat, status and metrics requests above. The unauthenticated worker is reachable inside the Compose network. Keep that network private. Use `make serve` for the interactive dashboard. Run `docker compose down` to remove the containers.

## Tenant mode

Run `make private` for a separate local gateway on port 8092 with API keys, per-tenant rate and concurrency limits, daily generated-token reservations, usage recovery and isolated prefix-cache entries. Run `make test-tenants` for a self-contained two-tenant trial. See [access and accounting](docs/TENANTS.md) for commands and trust boundaries.

## CPU optimization modes

The default is FP32 with regular continuous batching. Both alternatives are local and opt-in. Use one mode at a time.

| Command | Behavior |
|---|---|
| `make serve DRAFT=4` | Check up to four proposed tokens in a single pass during single-request decoding. The dashboard reports acceptance counts. |
| `make serve WEIGHTS=int8` | Store large linear projections as INT8. Reduce model tensor storage at the cost of some output changes and slower generation on this Mac. |
| `make demo DRAFT=4` or `make demo WEIGHTS=int8` | Stream one test response and stop. |
| `make bench-lookup` or `make bench-int8` | Repeat the paired experiment and print CSV. |

[Measured effects on throughput, tensor storage and output agreement](benchmarks/OPTIMIZATION.md)

## How batching works

- [The Go scheduler](internal/gateway/pool.go) reserves a replica slot for the lifetime of the HTTP stream.
- [The Python scheduler](engine/scheduler.py) admits up to one new prompt per round. Prefill computes its first generated token. Each decode iteration advances all live slots together, then retires completed requests. A free slot can accept a new prompt before its neighbours finish.
- [The decoder](engine/model.py) implements grouped-query attention, rotary position embeddings, RMS normalization and a gated feed-forward block with PyTorch operations. Each slot has its own position and attention mask. The fixed FP32 KV allocation is 90 MiB for four 512-token slots. It avoids reallocating the cache on each step, at the cost of reserving memory for idle slots.
- [The reference tests](engine/test_model.py) compare full next-token logits with an independent Transformers forward pass across unequal sequence lengths, reordered slots and slot reuse. [The generation tests](engine/test_scheduler.py) compare complete greedy token sequences.

## Prefix reuse and priority scheduling

The [page table](engine/pages.py) manages 128 blocks of 16 tokens within a 90 MiB FP32 pool. Each full prompt block is indexed by the exact sequence of token IDs up to that point. Active requests may share immutable blocks. Partial blocks and generated continuations stay private. The worker recomputes the last token even for exact matches to obtain logits. When the pool fills, least recently used unpinned pages are evicted. A worker restart clears all entries. Token IDs and KV tensors can persist between requests, so the open demo is intended for a single trusted user. Tenant mode partitions the page index by account.

On prompts with 224 shared tokens, the [prefix benchmark](benchmarks/PREFIX.md) measured 17.9 ms warm versus 65.8 ms cold. This optimizes prompt processing. It does not shrink the reserved memory pool.

The gateway accepts `X-Inference-Priority` with values `interactive`, `normal` (default) or `batch`. It orders queued requests by arrival time adjusted by −250, 0 or +250 ms respectively, preserving order within a class. An interactive request cannot jump ahead of a batch request that arrived more than 500 ms earlier. Existing streams are never preempted. Clients can set their own priority, so this is a scheduling experiment, not an access control mechanism.

## Run two real model replicas

Use `make cluster` to start two independent CPU processes with a supervised gateway on port 8091. Each has two slots and a private cache. Try the same curl request above with port 8091. Inspect `/status` and `/metrics` for per-worker counts. The dashboard remains specific to the single-worker demo. Press Ctrl-C to stop.

- `make test-failover` runs a private, controlled worker crash and recovery experiment.
- `make bench-scale` compares one and two real workers on the same CPU budget.
- [Results and failure analysis](benchmarks/REPLICAS.md) · [Architecture and testing](docs/ARCHITECTURE.md)

## Cache-aware and mixed-model routing

`make cluster` runs two 135M workers with the affinity policy. It balances estimated outstanding work against possible prefix reuse. [Routing experiment](benchmarks/ROUTING.md) · [Raw measurements](benchmarks/routing.csv)

To use two different checkpoints instead, stop the cluster first. On a fresh checkout, run `make setup` and then `make setup-mixed` to download the optional [360M model](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/a10cc1512eabd3dde888204e902eca88bddb4951) (about 724 MB of weights, Apache 2.0). Both models are already installed locally on the development Mac. Run `make mixed` and use a second terminal:

```sh
curl -i http://127.0.0.1:8091/api/generate -H 'Content-Type: application/json' \
  -d '{"model":"auto","prompt":"Define a queue.","options":{"num_predict":24},"stream":false}'
curl http://127.0.0.1:8091/status
```

- Explicit `smollm2-135m` or `smollm2-360m` pins the model. Unknown names return 404 in a configured model pool.
- `auto` prefers the smaller worker for prompts up to 512 bytes with up to 32 output tokens. Longer requests prefer the larger worker. The default output budget is 64. This rule estimates request size, not answer quality.
- Only `auto` can spill to a different available model when its preferred worker is full or cooling down. Check the `X-Inference-Model` header and response body. There is no automatic replay after failure.
- For custom gateway pools, pass `-models` in the same order as `-workers`, smallest first. Without a model list the gateway preserves the existing pass-through behavior.

## Simulate multi-worker routing

Go 1.22+ and Make. No dependencies, credentials, model downloads, or GPU required for the simulation.

```sh
make build
make test
make bench
```

The benchmark starts its own temporary gateway and two real loopback HTTP servers that simulate inference delay. Read [the experiment and limitations](benchmarks/README.md) or [the 18 raw trials](benchmarks/loopback.csv).

## Optional Ollama backend

With a local Ollama service running and the specified model already installed, run a short streaming check. The smoke command uses its own temporary gateway. It sends two prompts and requires nonempty output and a final done event.

```sh
make smoke MODEL=gemma4:e4b
bin/gateway -workers http://127.0.0.1:11434 -limit 2 -queue 8 -wait 5s
```

From a second terminal:

```sh
curl -N http://127.0.0.1:8090/api/generate -H 'Content-Type: application/json' \
  -d '{"model":"gemma4:e4b","prompt":"Explain a queue in one sentence.","think":false,"stream":true,"options":{"num_predict":48}}'
curl http://127.0.0.1:8090/status
curl http://127.0.0.1:8090/metrics
```

With two running replicas, pass `-workers http://127.0.0.1:11434,http://127.0.0.1:11435 -policy adaptive`. Run `bin/gateway -help` for limits and deadlines. Use Ctrl-C to drain active requests for up to 15 seconds.

## Request lifecycle

1. Accept JSON requests up to 4 MiB with a model field. The POST allowlist contains `/api/generate`, `/api/chat`, `/v1/chat/completions` and `/v1/embeddings`. The gateway forwards the original API format. It does no protocol translation.
2. Reserve an available slot under a mutex. Round robin (rr) rotates workers. Least active (least, default) selects the smallest active count. Adaptive minimizes (active + 1) × smoothed request duration. The newest observation contributes 20% after initialization. The scheduler samples idle replicas with stale estimates after 30 seconds.
3. If all slots are occupied, enqueue by adjusted arrival time. Queue overflow and expiry return 503. Client cancellation propagates to the worker. The gateway flushes streaming chunks immediately and holds the slot until the response completes or aborts.
4. Three consecutive worker failures open a circuit for 10 seconds by default. The first eligible request afterwards acts as a single recovery probe. Other replicas can continue serving. Transport errors and HTTP 5xx count as failures. Client 4xx responses are tracked separately. The gateway never deliberately retries a failed generation.
5. Inspect current reservations, queue depth, error counts, latency estimates and circuit state as JSON or Prometheus text. The gateway does not record prompt bodies.

## Boundaries

Keep this service on trusted loopback. The default open demo has no inbound authentication and forwards authorization headers to configured workers. Tenant mode authenticates locally and strips them. Both modes buffer uploads before queue admission. Queue limits do not bound the number of simultaneous uploads. A completed HTTP response does not guarantee semantically valid generation. In-band model errors require client-side checks. The benchmark checks Ollama streams for a final record.

The CPU worker uses a bounded paged cache and a single scheduling thread. It does not implement GPU scheduling or cross-worker cache sharing. Long prefills can delay active decodes. The small model is intended for serving experiments, and answer accuracy has not been evaluated.
