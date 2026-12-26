"""Run two separate CPU worker processes behind one gateway on local loopback."""
import argparse
import contextlib
import json
from pathlib import Path
import selectors
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def stop(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=6)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    child.stdout.close()


def launch(*args):
    child = subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(child.stdout, selectors.EVENT_READ)
            if not selector.select(60):
                raise TimeoutError("process startup timeout")
            line = child.stdout.readline().strip()
        if not line.startswith("127.0.0.1:"):
            raise RuntimeError(f"{args[0]} failed to bind")
        return child, "http://" + line
    except BaseException:
        stop(child)
        raise


class Cluster:
    def __init__(self, mixed=False):
        self.models = ["smollm2-135m", "smollm2-360m"] if mixed else []
        self.children = []
        self.origins = []
        self.restarts = [0, 0]

    def start_worker(self, i, port=0):
        return launch(sys.executable, "-m", "engine.server", "--port", str(port),
                      "--threads", "1", "--slots", "2",
                      "--model", self.models[i] if self.models else "smollm2-135m")

    def restart(self, i):
        if self.children[i].poll() is None:
            raise RuntimeError("refusing to replace healthy worker")
        stop(self.children[i])
        port = int(self.origins[i].rsplit(":", 1)[1])
        child, origin = self.start_worker(i, port)
        self.children[i] = child
        self.restarts[i] += 1
        if origin != self.origins[i]:
            raise RuntimeError("replica address changed")

    def status(self):
        with urlopen(self.url + "/status", timeout=3) as r:
            return json.load(r)["workers"]

    @contextlib.contextmanager
    def running(self, port=0, policy="rr", cooldown="10s"):
        with contextlib.ExitStack() as stack:
            for i in range(2):
                child, origin = self.start_worker(i)
                self.children.append(child)
                self.origins.append(origin)
                stack.callback(lambda idx=i: stop(self.children[idx]))
            self.gateway, self.url = launch(
                str(ROOT / "bin/gateway"), "-listen", f"127.0.0.1:{port}",
                "-workers", ",".join(self.origins), "-policy", policy,
                "-models", ",".join(self.models), "-trip", "1", "-cooldown", cooldown, "-limit", "2")
            stack.callback(stop, self.gateway)
            yield self

    def supervise(self):
        while self.gateway.poll() is None:
            for i, child in enumerate(self.children):
                if child.poll() is not None:
                    if self.restarts[i] >= 3:
                        raise RuntimeError(f"worker {i} exhausted restart budget")
                    print(f"Restarting worker {i}", file=sys.stderr)
                    self.restart(i)
            time.sleep(.2)
        raise RuntimeError("gateway exited")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["rr", "least", "adaptive", "affinity"], default="least")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--mixed", action="store_true")
    args = parser.parse_args()
    try:
        with Cluster(args.mixed).running(args.port, args.policy) as cluster:
            print("Gateway", cluster.url, "replicas", *cluster.origins, flush=True)
            cluster.supervise()
    except KeyboardInterrupt:
        pass
