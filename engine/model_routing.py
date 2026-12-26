"""Validate both model sizes and failover semantics on dedicated worker processes."""
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import json

from .cluster import Cluster


def check(cluster, model, prompt, limit, expected):
    body = {"model": model, "prompt": prompt, "options": {"num_predict": limit}, "stream": False}
    req = Request(cluster.url + "/api/generate", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=30) as r:
            event = json.load(r)
            if event["model"] != expected or not event["done"] or not event["response"]:
                raise RuntimeError(event)
            if model == "auto" and r.headers["X-Inference-Model"] != expected:
                raise RuntimeError("selection header mismatch")
    except HTTPError as e:
        if e.code != expected:
            raise
    print(model, len(prompt), limit, "->", expected, flush=True)


if __name__ == "__main__":
    short = "What is the capital of France?"
    long = "Paris is the capital of France. " * 20 + short
    with Cluster(mixed=True).running(policy="affinity", cooldown="60s") as c:
        small, large = c.models
        check(c, "auto", short, 12, small)
        check(c, "auto", long, 12, large)
        check(c, "auto", short, 64, large)
        check(c, large, short, 12, large)
        check(c, small, long, 12, small)
        check(c, "unknown-model", short, 12, 404)
        c.children[1].kill()
        c.children[1].wait(timeout=5)
        check(c, large, short, 12, 502)
        check(c, large, short, 12, 503)
        check(c, "auto", short, 64, small)
        if c.status()[0]["auto_spillovers"] != 1:
            raise RuntimeError("spillover not accounted")
