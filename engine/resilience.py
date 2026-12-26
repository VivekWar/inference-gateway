"""Inject one process failure in an isolated cluster created by this test."""
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
import json
import time
from urllib.request import Request, urlopen

from .cluster import Cluster
from .scheduler import MODEL


def generate(url, interrupt=None):
    body = {"model": MODEL, "prompt": "List the integers from 1 to 100, in order.",
            "options": {"num_predict": 32}, "stream": True}
    req = Request(url + "/api/generate", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    text = ""
    killed = False
    with urlopen(req, timeout=15) as r:
        try:
            for line in r:
                msg = json.loads(line)
                text += msg.get("response", "")
                if msg["done"]:
                    if not text or interrupt:
                        raise RuntimeError("unexpected completion")
                    return text
                if interrupt and text and not killed:
                    interrupt()
                    killed = True
        except (IncompleteRead, ConnectionResetError):
            if not killed:
                raise
    if not killed:
        raise RuntimeError("stream ended without terminal record")


def wait_for(cluster, predicate, timeout=15):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        state = cluster.status()
        if predicate(state):
            return state
        time.sleep(.03)
    raise TimeoutError(state)


def run():
    with Cluster().running() as c:
        events = []
        start = time.monotonic()

        def record(stage):
            workers = c.status()
            events.append(dict(stage=stage, elapsed_s=round(time.monotonic()-start, 3),
                               workers=[{k: w[k] for k in ("state", "started", "completed", "failed", "active")}
                                        for w in workers]))
            return workers

        expected = generate(c.url)
        if generate(c.url) != expected:
            raise RuntimeError("replicas disagree")
        record("warm")
        generate(c.url, c.children[0].kill)
        c.children[0].wait(timeout=3)
        wait_for(c, lambda w: not w[0]["active"])
        a, b = record("interrupted")
        if a["failed"] != 1 or a["state"] != "open" or b["started"] != 1:
            raise RuntimeError("interruption miscounted or replayed", a, b)
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies = list(pool.map(generate, [c.url]*8))
        a, b = record("degraded")
        if replies != [expected]*8 or a["started"] != 2 or b["completed"] != 9:
            raise RuntimeError("degraded routing failed")
        c.restart(0)
        wait_for(c, lambda w: w[0]["state"] == "probe_ready")
        record("probe_ready")
        for _ in range(4):
            if generate(c.url) != expected:
                raise RuntimeError("output changed after recovery")
        a, b = record("recovered")
        if a["state"] != "closed" or a["completed"] != 3 or b["completed"] != 11:
            raise RuntimeError("replicas did not resume balanced service")
        print(json.dumps(events, indent=2))


if __name__ == "__main__":
    run()
