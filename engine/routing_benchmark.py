"""Serial locality experiment. Use fresh processes for every policy and trace."""
import csv
import json
from statistics import median
import sys
from time import monotonic, sleep
from urllib.request import Request, urlopen

from .cluster import Cluster
from .routing_trace import trace


def request(url, body):
    req = Request(url + "/api/generate", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    start = monotonic()
    first = None
    pieces = []
    count = None
    with urlopen(req, timeout=15) as stream:
        for line in stream:
            event = json.loads(line)
            if event["response"]:
                pieces.append(event["response"])
                if first is None:
                    first = monotonic() - start
            if event["done"]:
                count = event["eval_count"]
    if count is None or first is None:
        raise RuntimeError("incomplete response")
    return first, monotonic()-start, ("".join(pieces), count)


def stats(origin):
    with urlopen(origin + "/stats", timeout=5) as response:
        return json.load(response)


def trial(policy, kind):
    outputs, first, elapsed = [], [], []
    with Cluster().running(policy=policy) as c:
        # Warm the kernels directly without seeding gateway hints.
        for url in c.origins:
            request(url, dict(trace(kind)[0], prompt="Say hello."))
        before = [stats(url) for url in c.origins]
        for item in trace(kind):
            a, b, response = request(c.url, item)
            first.append(a)
            elapsed.append(b)
            outputs.append(response)
        for _ in range(50):
            workers = c.status()
            after = [stats(url) for url in c.origins]
            if all(w["active"] == 0 for w in workers) and all(not x["active_pages"] for x in after):
                break
            sleep(.01)
        completed = [w["completed"] for w in workers]
        if sum(completed) != len(outputs) or not all(completed):
            raise RuntimeError(workers)

        def delta(key):
            return sum(b[key] - a[key] for a, b in zip(before, after))

        return outputs, [len(outputs), *completed, sum(w["affinity_matches"] for w in workers),
                         delta("prompt_tokens"), delta("reused_tokens"),
                         round(1000*median(first), 2), round(1000*median(elapsed), 2),
                         round(sum(elapsed), 3)]


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["trial", "trace", "policy", "requests", "worker0", "worker1", "hint_matches",
                     "prompt_tokens", "reused_tokens", "first_content_ms", "latency_ms", "total_s"])
    for i in range(2):
        for kind in ("shared", "unique"):
            reference = None
            for policy in (("least", "affinity") if not i else ("affinity", "least")):
                outputs, metrics = trial(policy, kind)
                if reference is not None and reference != outputs:
                    raise RuntimeError("output mismatch between policies")
                reference = outputs
                writer.writerow([i + 1, kind, policy, *metrics])
                sys.stdout.flush()


if __name__ == "__main__":
    main()
