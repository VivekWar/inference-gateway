"""Within-worker comparison: identical prompt trace, four clients, one vs four slots."""
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import threading
from urllib.request import urlopen

import torch

from .model import Decoder
from .scheduler import MODEL, Scheduler
from .server import Handler, ThreadingHTTPServer


def trial(url, limit, n):
    def histogram():
        with urlopen(url + "/stats", timeout=5) as r:
            return json.load(r)["decode_batch_sizes"]

    before = histogram()
    out = subprocess.check_output([
        str(Path(__file__).resolve().parents[1] / "bin/bench"),
        "-worker", url, "-model", MODEL, "-n", str(n), "-trials", "1",
        "-c", "4", "-limit", str(limit)], text=True)
    row, = csv.DictReader(io.StringIO(out))
    after = histogram()
    for size in ("1", "2", "3", "4"):
        row["steps_" + size] = after.get(size, 0) - before.get(size, 0)
    steps = sum(i * row[f"steps_{i}"] for i in range(1, 5))
    if steps + n != int(row["eval_tokens"]):
        raise RuntimeError("decode steps and token count disagree")
    row["tokens_per_s"] = round(int(row["eval_tokens"]) / float(row["seconds"]), 2)
    return row


def main():
    torch.set_num_threads(2)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.scheduler = Scheduler(Decoder(slots=4, paged=False))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        writer = None
        try:
            trial(url, 4, 4)
            for i in range(4):
                for cap in ((1, 4) if i % 2 == 0 else (4, 1)):
                    row = trial(url, cap, 16)
                    row["trial"] = i + 1
                    if writer is None:
                        writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    sys.stdout.flush()
        finally:
            server.shutdown()
            thread.join()
            server.scheduler.close()


if __name__ == "__main__":
    main()
