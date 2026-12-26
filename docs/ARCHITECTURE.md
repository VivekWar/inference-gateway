# Architecture

This document describes the current implementation of `inference-gateway` based strictly on the repository source and recorded benchmark artifacts. It covers request routing, queue and cancellation lifecycles, paged KV cache semantics, design tradeoffs, and benchmark limitations.

## System Topology

The single-replica demo has two processes over loopback HTTP: a Go gateway ([cmd/gateway/main.go](../cmd/gateway/main.go), [internal/gateway](../internal/gateway)) that manages admission, routing, streaming proxying, and circuit breaking across one or more HTTP(S) worker origins, and an optional local PyTorch CPU worker ([engine/server.py](../engine/server.py), [engine/scheduler.py](../engine/scheduler.py), [engine/model.py](../engine/model.py), [engine/pages.py](../engine/pages.py)) serving `smollm2-135m`.

```mermaid
flowchart LR
    Client["Client (HTTP JSON / SSE / NDJSON)"]
    subgraph GW["Go Gateway Process (cmd/gateway, internal/gateway)"]
        Dash["Optional Dashboard Proxy (GET /, GET /engine-stats)"]
        HTTP["HTTP Mux (POST allowlist, GET /status, GET /metrics)"]
        Validate["Validation and Buffering (4 MiB max, model, X-Inference-Priority)"]
        Pool["pool (Mutex, priority wait list, rr / least / adaptive, circuit breaker)"]
        Proxy["Per-Worker ReverseProxy (FlushInterval -1, strip Cookie/Accept-Encoding)"]
        Metrics["Snapshot and Prometheus Text (metrics.go)"]
    end
    subgraph Worker["Python CPU Worker (engine/)"]
        Srv["ThreadingHTTPServer (HTTP/1.1 chunked, /stats, /api/generate, /v1/chat/completions)"]
        Pending["pending Queue (maxsize 32)"]
        Sched["Single Scheduler Thread (active dict, <=1 prefill/round, batch decode)"]
        Dec["Decoder (FP32 CPU, pre-allocated KV tensor)"]
        PT["PageTable (16-token blocks, LRU OrderedDict, refcounts)"]
    end
    Other["Additional Worker Replica(s) (HTTP/HTTPS origin)"]

    Client -->|"POST /v1/chat/completions, /v1/embeddings, /api/generate, /api/chat"| HTTP
    Client -.->|"GET /status, /metrics"| Metrics
    Client -.->|"GET /, /engine-stats (dashboard mode)"| Dash
    Dash --> HTTP
    Dash -.->|"GET /stats (2s timeout, 16 KiB max)"| Srv
    HTTP --> Validate --> Pool --> Proxy
    Pool -.-> Metrics
    Proxy -->|"Single attempt, no replay"| Srv
    Proxy -.->|"Additional origins"| Other
    Srv -->|"put_nowait (503 if full)"| Pending
    Pending --> Sched
    Sched -->|"output Queue (per Job)"| Srv
    Sched --> Dec --> PT
```

### Component Responsibilities

| Component | Source | Key Behavior |
|---|---|---|
| Process lifecycle & server | [cmd/gateway/main.go](../cmd/gateway/main.go) | `ReadHeaderTimeout: 5s`, `ReadTimeout: 20s`, `IdleTimeout: 1m`, `WriteTimeout: 20s + Wait + Timeout`. SIGINT/SIGTERM triggers a 15s `srv.Shutdown` drain before `srv.Close`. |
| Optional dashboard | [cmd/gateway/dashboard.go](../cmd/gateway/dashboard.go) | Requires loopback listen address and a single `http://127.0.0.1:` worker. Serves embedded [dashboard.html](../cmd/gateway/dashboard.html) with CSP and proxies `GET /engine-stats` to worker `/stats` (no redirects, 2s timeout, 16 KiB cap). |
| Gateway HTTP layer | [internal/gateway/gateway.go](../internal/gateway/gateway.go) | Allowlists POST `/v1/chat/completions`, `/v1/embeddings`, `/api/generate`, `/api/chat`. Buffers up to 4 MiB, requires non-empty trimmed JSON `model`, validates and strips `X-Inference-Priority`, strips `Cookie`, `Accept-Encoding`, and response `Set-Cookie`, rejects HTTP `101` upgrades. |
| Scheduler & circuit breaker | [internal/gateway/pool.go](../internal/gateway/pool.go) | Serializes slot reservations, priority waiting list, EWMA latency updates, circuit cooldowns, and single-probe recovery under a single `sync.Mutex`. Defaults: `Policy: "least"`, `Limit: 4`, `Queue: 32`, `Wait: 5s`, `Timeout: 2m`, `Trip: 3`, `Cooldown: 10s`. |
| Observability | [internal/gateway/metrics.go](../internal/gateway/metrics.go) | Exposes `GET /status` (JSON `Snapshot`) and `GET /metrics` (Prometheus text). Does not record prompt bodies. Note: `gateway_worker_circuit_open` emits `1` whenever worker state is not `"closed"` (`open`, `probe_ready`, or `probing`). |
| Worker HTTP adapter | [engine/server.py](../engine/server.py) | `ThreadingHTTPServer` on `127.0.0.1` with `protocol_version = "HTTP/1.1"` and `connection.settimeout(15)`. Streaming responses use `Transfer-Encoding: chunked` (`write_chunk`, terminated by `0\r\n\r\n`). Requires `Content-Length` between 1 and 65,536 bytes, model `smollm2-135m`, greedy `temperature == 0`, and generation limit `1..256` within `context=512`. Sets `close_connection = True` on `400`, `OSError`, or mid-stream failure. |
| Worker batching loop | [engine/scheduler.py](../engine/scheduler.py) | One daemon thread owns `Decoder`. Each iteration reaps canceled active jobs, admits at most one pending prompt if a slot is free, runs `prefill`, then advances all active slots together in one `decode` call. |
| Decoder & KV pool | [engine/model.py](../engine/model.py), [engine/pages.py](../engine/pages.py) | Runs SmolLM2-135M-Instruct in FP32 on CPU with GQA, RoPE, RMSNorm, and gated MLP. Default `slots=4`, `context=512`, `paged=True`, `page_size=16` (`128` pages total, 90 MiB FP32 KV tensor per [README.md](../README.md)). |

## Routing, Admission, and Circuit Breaker

1. **Worker selection (`pool.assign`)**: Scans all workers starting at rotating tie-break cursor `p.next`. Workers with `now < w.until`, `w.probe == true`, or `w.Active >= cfg.Limit` are skipped.
   - `rr`: constant score `0`, advancing `p.next = (best + 1) % len(workers)`.
   - `least` (default): score is `w.Active`.
   - `adaptive`: score is `(w.Active + 1) * max(0.1, w.EWMA)`. On `success`, `EWMA` initializes to the observed duration in ms and thereafter updates as `0.8 * EWMA + 0.2 * ms`. An idle worker (`w.Active == 0`) scores `0` if it just exited cooldown (`!w.until.IsZero()`) or has gone more than 30s since `lastSample`, forcing periodic re-sampling.
   - `affinity`: subtract potential prefix reuse from estimated outstanding work. See the [policy and benchmark](../benchmarks/ROUTING.md). With a model map, explicit names constrain eligibility. Automatic selection prefers the first or last model according to input and output budgets.
2. **Error classification (`gateway.serve`)**:
   - `canceled`: `r.Context().Err() != nil` in the `defer` (takes precedence over other outcomes). Does not trip the circuit breaker.
   - `invalid`: HTTP `400..499` with `ctx.Err() == nil`. Increments `client_errors`; does not increment `failures` or trip the breaker.
   - `success`: HTTP `200..399` with `ctx.Err() == nil`. Resets `failures` and clears `until` (only if `l.epoch == w.epoch`).
   - `failure`: transport/dial error, HTTP `5xx`, worker deadline (`cfg.Timeout` -> `504` if headers not yet written), or framed mid-stream disconnect. When a framed HTTP/1.1 worker drops the connection after headers are sent, `httputil.ReverseProxy` panics `http.ErrAbortHandler`, which aborts the client connection, skips the `success` assignment at [gateway.go:162](../internal/gateway/gateway.go#L162), and runs `defer` with `result = failure`.
3. **No replay**: `serve` calls `g.proxies[l.id].ServeHTTP` exactly once per request. Even before the first byte or after a mid-stream disconnect, the gateway never retries the request on another replica.
4. **Circuit states and epochs (`pool.finish`)**:
   - `closed` -> `open`: when `failures >= cfg.Trip` on a lease whose `l.epoch == w.epoch`, sets `w.until = now + cfg.Cooldown` and increments `w.epoch`.
   - `open` -> `probe_ready`: when `now >= w.until`.
   - `probe_ready` -> `probing`: the next eligible reservation sets `w.probe = true`. Concurrent requests cannot start a second probe even when `Limit > 1`.
   - `probing` -> `closed` (on `success`) or `open` (on `failure`, re-arming `w.until` and incrementing `w.epoch`).
   - **Epoch guard**: completions from leases acquired before the circuit opened (`l.epoch != w.epoch`) still decrement `Active` and record stats/EWMA, but cannot clear `w.probe`, `w.failures`, or `w.until`.
5. **Stream framing and truncation**: [engine/server.py](../engine/server.py#L15-L19) uses `HTTP/1.1` with `Transfer-Encoding: chunked`, writing `0\r\n\r\n` only on a terminal `reason` ([server.py:113-122](../engine/server.py#L113-L122)) and setting `close_connection = True` without a terminator if `event is None` after headers start ([server.py:86-88](../engine/server.py#L86-L88)). Mid-stream crashes or aborts therefore trigger `io.ErrUnexpectedEOF` in `ReverseProxy`, leaving `result = failure` and tripping the breaker. By contrast, a legacy HTTP/1.0 worker using `Connection: close` with no `Content-Length` or chunked framing delivers a clean `io.EOF`, so the gateway classifies that truncated stream as `success` (requiring clients to check `"done":true` or `data: [DONE]`). Both behaviors are covered in [internal/gateway/stream_integration_test.go](../internal/gateway/stream_integration_test.go).

## Queue and Cancellation Lifecycle

### Go Gateway Priority Queue (`internal/gateway/pool.go`)

Requests that arrive when all non-cooling, non-probing workers are at `Limit` enter `p.wait` (`container/list`) if `p.wait.Len() < cfg.Queue` and at least one worker is not cooling down; otherwise they are rejected immediately with `503` and `Retry-After: 1` (`p.rejected++`).

- **Virtual arrival ordering (`pool.enqueue`)**: computes `rank = now + offset` where `interactive` is `-250ms`, `normal` is `0`, and `batch` is `+250ms`. New waiters are inserted after all existing entries with `rank <= new.rank`, preserving FIFO order within the same rank. An `interactive` request cannot overtake a `batch` request that arrived more than 500 ms earlier. Live streams are never preempted.
- **Dispatch (`pool.dispatch`)**: runs under `p.Lock()` inside `acquireRoute` and `finish`. Transfers slot ownership exactly once via a buffered `chan lease` (capacity `1`). Dispatch skips a blocked model when a later request can run on another worker. If all compatible workers are cooling down, that request receives `errOffline` and increments `p.rejected`.
- **Waiter cancellation and timeout race**: `acquireRoute` blocks on `ticket := <-ch`, `<-ctx.Done()`, and `<-timer.C` (`cfg.Wait`). When `ctx.Done()` or `timer.C` fires, it re-acquires `p.Lock()` and performs a non-blocking receive on `ch`:
  - If a concurrent `dispatch()` already sent a valid lease (`ticket.err == nil`), it immediately returns the slot with `p.finish(ticket, 0, canceled)` so no slot leaks.
  - Otherwise it removes the list element from `p.wait`.
  - Wait-deadline timeouts increment `p.expired` and return `503` (`Retry-After: 1`). Note one minor accounting quirk in [pool.go:169-179](../internal/gateway/pool.go#L169-L179): if `timer.C` wins the first `select` simultaneously with `dispatch()` sending a ticket, both `w.Canceled` and `p.expired` are incremented.
- **Client abort vs worker deadline**:
  - Before admission: `acquireRoute` returns `ctx.Err()` immediately; `serve` returns without writing a response body.
  - After admission: `serve` wraps `r.Context()` in `context.WithTimeout(r.Context(), cfg.Timeout)`. Client disconnect cancels `r.Context()` (recorded as `canceled`, not `failure`). Worker timeout expires only `ctx` (recorded as `failure`, returning `504` if headers have not been written).

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway (serve / pool)
    participant W as Worker (Handler / Scheduler)

    C->>G: POST /api/generate (X-Inference-Priority)
    G->>G: Buffer <=4 MiB, validate model & priority, strip header
    alt Slot available
        G->>G: assign() -> lease{id, epoch}
    else Workers full & queue < cfg.Queue
        G->>G: enqueue(rank = now + offset), wait on ch / ctx.Done / timer.C
        opt Cancel or Wait timeout while queued
            C--xG: ctx.Done() or Wait expires
            G->>G: Re-lock: drain ch via finish(canceled) OR remove wait node
        end
    else Queue full or all workers open
        G-->>C: 503 Service Unavailable (Retry-After: 1)
    end
    G->>W: Forward request (Content-Length set, no replay)
    W->>W: Validate & put_nowait(Job) into pending (max 32, else 503)
    W-->>G: Streaming chunks (FlushInterval -1)
    G-->>C: Streaming chunks
    alt Client disconnects mid-stream
        C--xG: Cancel r.Context()
        G->>G: defer: release(lease, canceled) (no breaker trip)
        G--xW: Close/cancel upstream request
        W->>W: OSError -> finally: job.canceled.set()
        W->>W: Scheduler reaps slot & calls model.release(slot)
    else Framed worker disconnects mid-stream
        W--xG: TCP close before terminating frame
        G->>G: ReverseProxy panics http.ErrAbortHandler -> defer: release(lease, failure)
        G--xC: Abort client stream (io.ErrUnexpectedEOF)
    end
```

### Python Worker Queue and Cancellation (`engine/server.py`, `engine/scheduler.py`)

- `Handler.do_POST` validates and tokenizes the prompt on the HTTP handler thread, constructs a `Job` with its own `output: Queue` and `canceled: Event`, and calls `engine.pending.put_nowait(job)` (`maxsize=32`, returning `503` when full).
- `Handler.respond` blocks in `job.output.get(timeout=90)`. A `finally` block in `do_POST` always calls `job.canceled.set()` after `respond` exits or raises `OSError`.
- While queued in `pending`, a canceled job continues to occupy one of the 32 queue slots until the scheduler dequeues it, checks `not job.canceled.is_set()`, and discards it without prefill.
- While active in `Decoder`, cancellation is polled at the top of each `Scheduler.run` iteration (`model.release(slot)` + `del active[slot]`). A client disconnect occurring while `respond` is blocked in `output.get(timeout=90)` is not observed until the next token write raises `OSError` or the 90s timeout elapses.
- On an unexpected exception in `Scheduler.run`, all active slots are released, `None` is pushed to each active `job.output`, and `active` is cleared. `Handler.respond` returns `500` if headers were not yet sent, otherwise closes the stream without a terminal record.

## KV Cache and Page Lifecycle

With `paged=True` (default in `Decoder`), `PageTable` ([engine/pages.py](../engine/pages.py)) partitions a single pre-allocated FP32 tensor `self.cache` of `capacity = slots * ceil(context / page_size)` fixed-size blocks (`4 * ceil(512/16) = 128` blocks of 16 tokens each).

```mermaid
stateDiagram-v2
    [*] --> Free: PageTable.__init__()
    Free --> ActivePrivate: _allocate() during addresses() (refs=1, unindexed)
    ActivePrivate --> ActiveShared: prefill() succeeds -> publish() adds full prompt block to index/keys
    ActivePrivate --> Free: release() when refs==0 and page not in keys
    ActiveShared --> ActiveShared: match() hits full block (refs++, move_to_end)
    ActiveShared --> RetainedIdle: release() decrements refs to 0 (stays in index/keys)
    RetainedIdle --> ActiveShared: match() hits retained prefix (refs=1, move_to_end)
    RetainedIdle --> ActivePrivate: _allocate() evicts oldest LRU unpinned page (evicted++)
```

1. **Prefix match (`PageTable.match`)**: called at the start of `Decoder.prefill(slot, ids)`. Releases any previous pages held by `slot`, increments `prompt += len(ids)`, and walks complete block boundaries `range(size, len(ids), size)`. The strict upper bound `< len(ids)` guarantees at least the final prompt token is always recomputed to produce next-token logits. Each lookup key is the exact cumulative token tuple `tuple(ids[:end])`. Hits refresh LRU order via `OrderedDict.move_to_end(key)`, append the page ID to `tables[slot]`, increment `refs[page]`, and add `size` to `reused`. Matching stops at the first missing block.
2. **Allocation and address mapping (`PageTable.addresses`)**: called inside `Decoder._forward`. Grows `tables[slot]` until `len(table) * size >= offset + width`. `_allocate()` pops from `free` first; when `free` is empty, it scans `index.values()` from oldest LRU position for the first unpinned page (`refs[p] == 0`), deletes its entries from `index` and `keys`, and increments `evicted`. Because `capacity` covers every slot at full `context`, at least one retained prefix is guaranteed unpinned when `free` is empty. Shorter batch rows are padded with `table[0]` and unused tail indices are clamped via `torch.where` to `indices[:, :1]`.
3. **Publishing (`PageTable.publish`)**: invoked only after `_forward()` finishes without error in `prefill()`. Inserts every complete prompt block `range(size, len(ids) + 1, size)` not yet in `index` into both `index` and `keys`. Generated continuation tokens from `decode()` are never published; partial prompt tails and all generated blocks stay private.
4. **Release (`PageTable.release`)**: invoked on EOS, length limit, cancellation, or scheduler exception. Decrements `refs[page]` for every page in `tables[slot]`. Unindexed pages (`page not in self.keys`) whose refcount reaches `0` return immediately to `free`; indexed pages with `refs == 0` remain retained as `idle_pages` until reused or evicted. Clears `tables[slot]`.
5. **Scope and isolation**: `PageTable` lives in memory inside a single worker process. A worker restart clears all retained prefixes. There is no cross-worker KV cache sharing, and `README.md` notes that retained token tuples and KV tensors persist across requests, making prefix caching suitable only for a single trusted user.

## Design Tradeoffs

| Area | Choice in Source | Benefit | Cost / Limitation |
|---|---|---|---|
| Upload buffering | Buffer full JSON body (up to 4 MiB) before admission ([gateway.go:110](../internal/gateway/gateway.go#L110)) | Validates `model` before taking a slot; sets exact `Content-Length` for `engine/server.py` | Queue limit does not bound concurrent upload memory (`README.md`) |
| Failure semantics | Single dispatch, never replay POST ([gateway.go:160](../internal/gateway/gateway.go#L160)) | Avoids duplicate generation work and retry storms on overloaded replicas | Caller sees mid-stream truncation or 5xx/504 directly |
| Pool synchronization | Single `sync.Mutex` ([pool.go:64](../internal/gateway/pool.go#L64)) | Simple, race-free slot/queue/epoch invariants | Coarse lock if scaled to high request rates and many workers |
| Adaptive scoring | `(Active + 1) * max(0.1, EWMA)`, 20% newest weight, 30s idle resample ([pool.go:76-81](../internal/gateway/pool.go#L76-L81)) | Quickly avoids slow replicas while periodically probing idle ones | Tracks whole-request duration (skewed by variable output length) rather than TTFT or token rate |
| Priority queue | `±250ms` virtual arrival offset, no preemption ([pool.go:47-61](../internal/gateway/pool.go#L47-L61)) | Prevents indefinite starvation of batch requests; simple list insertion | Client-supplied header is not an access control mechanism; active long streams still block slots |
| Circuit detection | Transport/5xx/timeout only; HTTP `4xx` isolated ([gateway.go:162-167](../internal/gateway/gateway.go#L162-L167)) | Client errors do not eject healthy workers | Misses in-band model errors and legacy unframed HTTP/1.0 EOF truncation (avoided in `engine/server.py` via HTTP/1.1 chunked framing) |
| Worker batching | At most one prefill per round, single scheduler thread ([scheduler.py:77-95](../engine/scheduler.py#L77-L95)) | Limits prefill bursts; guarantees single-writer KV ownership | Long prefills still stall all active decodes (no chunked prefill) |
| KV pool layout | Pre-allocated FP32 pool, gather before SDPA ([model.py:48-52, 106-119](../engine/model.py#L48-L119)) | Eliminates per-step allocation; portable CPU PyTorch without custom kernels | Fixed 90 MiB footprint even when idle or reusing prefixes; copies KV slices on decode and prefix-hit prefill |
| Worker HTTP server | Stdlib `ThreadingHTTPServer`, HTTP/1.1 chunked, greedy only ([server.py](../engine/server.py)) | Zero extra dependencies; chunked framing surfaces mid-stream aborts as `io.ErrUnexpectedEOF`; deterministic greedy validation | Requires `Content-Length` on requests (rejects chunked uploads); no TLS, auth, or sampling |
| Security boundary | No inbound auth, forwards `Authorization` header ([README.md](../README.md)) | Minimal loopback proxy | Intended only for trusted loopback use |

## Benchmark Limitations

All recorded measurements come from one local Apple silicon Mac with Go 1.27.4 (and Python 3.12.15 / PyTorch 2.15.0 FP32, 2 CPU threads for worker runs).

### 1. Synthetic Multi-Worker Routing ([benchmarks/README.md](../benchmarks/README.md), [loopback.csv](../benchmarks/loopback.csv), [cmd/bench/main.go](../cmd/bench/main.go))

- **Recorded result**: 8 closed-loop clients, 480 requests/trial, 3 trials, 8 slots/worker. Equal `8 / 8 ms` workers were flat (`837.58` rr, `834.68` least, `831.46` adaptive resp/s). Mixed `8 / 48 ms` workers gave `687.66` resp/s median for `adaptive` vs `504.12` (`least`) and `272.11` (`rr`), routing `459 / 21` requests under `adaptive` (all 8,640 responses succeeded).
- **Limitations**: Fixed sleeps (`d/2`, chunk, `d/2`, final chunk) with `eval_tokens=0`; no GPU/CPU saturation, batching, KV contention, variable prompt/output lengths, failures, or circuit trips. Single-worker live mode in `cmd/bench` cannot demonstrate routing gains.

### 2. Continuous Batching on One CPU Worker ([benchmarks/CPU.md](../benchmarks/CPU.md), [cpu.csv](../benchmarks/cpu.csv), [engine/benchmark.py](../engine/benchmark.py))

- **Recorded result**: 4 paired trials, 4 closed-loop clients, 16 short prompts (`num_predict=32`, 423 generated tokens/trial), `paged=False`. Raising admission from 1 to 4 slots moved median throughput from `103.2` to `157.9` tokens/s (`+53%`), `p95` first content from `938` to `140` ms, `p50` e2e from `948` to `656` ms, and `p95` e2e from `1,201` to `778` ms (`128/128` succeeded).
- **Limitations**: With 16 requests per trial and nearest-rank percentiles (`ceil(0.95 * 16) = 16`), reported `p95` equals the single slowest request. Queue delay is included in first-content latency, so the drop from `938` to `140` ms conflates queueing removal with batching. The run disables paging, uses one small model on CPU, and does not isolate per-user decode rate, KV cache savings, long prompts, GPU behavior, or answer quality.

### 3. Shared-Prefix Prefill ([benchmarks/PREFIX.md](../benchmarks/PREFIX.md), [prefix.csv](../benchmarks/prefix.csv), [engine/prefix_benchmark.py](../engine/prefix_benchmark.py))

- **Recorded result**: 12 prompts sharing the first 224 of 233–234 tokens on a 1-slot (`context=256`) decoder. Median prefill time was `65.85` ms (contiguous), `65.75` ms (paged cold), and `17.93` ms (paged warm, `-72.7%`), matching contiguous logits within `atol=2e-4, rtol=2e-4`.
- **Limitations**: Measures `Decoder.prefill()` alone after tokenization (no decoding, HTTP, queueing, or concurrency) under near-total prefix overlap (~96%). Does not evaluate unrelated prompts, partial misses, LRU eviction churn, multi-slot contention, end-to-end latency, or memory savings.

### 4. Replicated CPU serving and controlled failure

The [local supervisor](../engine/cluster.py) launches two independent workers behind one Go gateway. Each worker owns a model and cache. The supervisor polls process exits and restarts an exited child on the same port, with a budget of three replacements per replica. The gateway retains routing and circuit state across worker restarts.

[The two-worker experiment](../benchmarks/REPLICAS.md) measures scaling at a fixed CPU thread budget and verifies the handling of a real worker process killed during generation. Still unmeasured are multi-host network partitions, sustained production traffic and GPU throughput.
