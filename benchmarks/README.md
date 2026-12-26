# Does recent latency help routing?

On a local Apple silicon Mac with Go 1.27.4, adaptive routing delivered 2.53× the median throughput of round robin when one worker had six times the nominal delay. Equal workers showed no measurable benefit in these runs. All 8,640 simulated responses completed successfully.

| Worker delays | Policy | Responses/s | First content p95 (ms) | End-to-end p50 (ms) | End-to-end p95 (ms) | Requests per worker |
|---|---|---:|---:|---:|---:|---:|
| 8 / 8 ms | Round robin | 837.58 | 5.82 | 9.47 | 10.33 | 240 / 240 |
| 8 / 8 ms | Least active | 834.68 | 5.97 | 9.47 | 10.65 | 240 / 240 |
| 8 / 8 ms | Adaptive | 831.46 | 6.27 | 9.52 | 10.47 | 240 / 240 |
| 8 / 48 ms | Round robin | 272.11 | 24.93 | 11.44 | 49.18 | 240 / 240 |
| 8 / 48 ms | Least active | 504.12 | 24.78 | 9.20 | 49.05 | 404 / 76 |
| 8 / 48 ms | Adaptive | 687.66 | 6.59 | 9.25 | 12.16 | 459 / 21 |

## Reproduce

Run `make bench > /tmp/gateway-run.csv` from the repository root. Compare with [loopback.csv](loopback.csv). Each table cell is the median of three per-trial measurements. Each trial starts a fresh gateway, rotates policy order across trials and runs 480 POSTs using eight closed-loop clients drawing from one shared queue. Each worker has eight slots. Percentiles use nearest rank. Throughput includes startup of client connections and the drain of outstanding requests.

Each mock sends a content chunk halfway through its nominal sleep budget and a final NDJSON chunk after the second sleep. The client measures time to the first parsed nonempty content and to EOF. Token counts are zero for simulations.

The adaptive policy sent only 21 of 480 requests to the slow worker in the mixed runs. That is below 5%, which explains why p95 fell sharply while those 21 requests still incurred the longer delay. The simulator has no GPU contention, batching, prompt-length variance or compute saturation. These numbers measure routing on a specific synthetic workload. They cannot establish real tokens/s, GPU savings or model quality.

## Next experiment

Run an Ollama smoke check first. For a single live worker, `bin/bench -worker http://127.0.0.1:11434 -model gemma4:e4b -n 12 -c 2 -limit 2 -trials 3` reports end-to-end timings and the total eval token count. Keep first-load and warm runs separate. A single worker cannot establish a routing advantage. A live routing comparison requires independent replicas, a repeated prompt trace, and reported error rates and tail latencies.
