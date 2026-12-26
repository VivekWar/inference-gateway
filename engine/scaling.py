"""Measure one 2-thread worker versus two 1-thread replicas using the Go load client."""
import contextlib
import csv
import io
import subprocess
import sys
from urllib.request import urlopen
import json

from .cluster import Cluster, ROOT, launch, stop
from .scheduler import MODEL


def trial(url, n):
    # The benchmark client creates a temporary gateway instance for each trial.
    output = subprocess.check_output([str(ROOT / "bin/bench"), "-worker", url, "-model", MODEL,
                                      "-n", str(n), "-c", "4", "-limit", "4", "-trials", "1"],
                                     text=True)
    row, = csv.DictReader(io.StringIO(output))
    return row


def counts(url):
    with urlopen(url + "/status", timeout=5) as data:
        return [w["completed"] for w in json.load(data)["workers"]]


def main():
    writer = None
    with contextlib.ExitStack() as stack:
        cluster = stack.enter_context(Cluster().running(policy="least"))
        worker, origin = launch(sys.executable, "-m", "engine.server", "--port", "0",
                                "--threads", "2", "--slots", "4")
        stack.callback(stop, worker)
        single, url = launch(str(ROOT / "bin/gateway"), "-listen", "127.0.0.1:0",
                             "-workers", origin, "-limit", "4", "-trip", "1")
        stack.callback(stop, single)
        for target in (url, cluster.url):
            trial(target, 4)
        for idx in range(4):
            for target in ((url, cluster.url) if idx % 2 == 0 else (cluster.url, url)):
                before = counts(target)
                row = trial(target, 16)
                done = [new - old for new, old in zip(counts(target), before)]
                if sum(done) != 16 or not all(done):
                    raise RuntimeError(f"invalid replica counts {done}")
                row.update(trial=idx+1, replicas=len(done), worker0=done[0],
                           worker1=done[-1] if len(done) == 2 else 0,
                           tokens_per_s=round(int(row["eval_tokens"])/float(row["seconds"]), 2))
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                sys.stdout.flush()


if __name__ == "__main__":
    main()
