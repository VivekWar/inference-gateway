# Local tenant access and accounting

Run `make private` after the usual setup. It starts one local FP32 worker and a gateway on 127.0.0.1:8092. The first launch creates independent random bearer keys for alpha and beta under the git-ignored .local directory. Keep these files private. Subsequent launches reuse them.

From a second terminal in the repository:

```sh
.venv/bin/python -m engine.access ask --tenant alpha --prompt "What is a compiler?"
.venv/bin/python -m engine.access usage --tenant alpha
.venv/bin/python -m engine.access usage --tenant beta
```

The local client reads the key from its file. The gateway loads only SHA-256 digests from `.local/tenants.json`. To adjust limits, edit the matching entry and restart the gateway. Keep the tenant ID stable to retain the usage history. Each account starts with 30 admitted requests per rolling minute, two concurrent admissions and 4,096 output tokens per UTC day. The defaults are demo choices. Input tokens are not charged.

## Request lifecycle

1. Authenticate bearer keys for POST /api/generate, POST /v1/chat/completions and GET /usage. Client-supplied namespaces are discarded. A gateway-selected tenant ID scopes prefix-cache entries, and credentials are excluded from forwarded headers. The public dashboard and aggregate monitoring routes are unavailable on this listener.
2. Before queueing, reserve the requested output ceiling. Use options.num_predict or max_tokens in the range 1–256. Omitting a limit reserves 64. A quota, concurrency or request-rate rejection returns HTTP 429 with Retry-After. An active admission includes time in the worker queue.
3. On completion the gateway reads eval_count or usage.completion_tokens from JSON, NDJSON or SSE. The unused portion is returned. A request that never reaches a worker, or gets HTTP 4xx or 5xx, costs zero output tokens. A truncated success stream with no trustworthy final count is conservatively charged its reservation. Estimated charges are itemized separately. Admitted requests still count toward the request-rate limit.
4. Usage is assigned to the UTC admission day. Outstanding work still occupies a concurrency slot across midnight. The protected command persists per-tenant JSON snapshots under `.local/tenants.json.usage/`. Reservations are written before dispatch. Outstanding reservations surviving a process crash become estimated charges. A directory lock prevents simultaneous writers using the same state path.

## Verification

- `make test` runs the Go race suite, including parallel admission, key rejection, forwarded headers, interrupted streams, day rollover, rate expiry, restart accounting and file locking.
- `make test-tenants` creates temporary keys and exercises both API formats with and without streaming. The recorded development run produced four replies per tenant, 32 actual tokens against 64 reserved for each. Both totals were recovered after restarting the gateway. The test removes its temporary keys.
- `make test-cpu` includes a KV page test that verifies cross-tenant misses and same-tenant reuse on identical token sequences.

## Deployment limits

This is a trusted, single-host demonstration using a single gateway process. The worker listens on an ephemeral loopback port and trusts the gateway namespace header. Another local process with access to the worker could contact it directly. The local user also controls both demo keys. Use a separate network boundary, authenticated upstream transport, independent secret distribution and shared transactional accounting before serving unrelated users. There is no external billing integration. The dashboard demo, cluster and mixed-model commands remain separate unauthenticated loopback modes.
