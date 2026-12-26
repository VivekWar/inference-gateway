"""Start a private CPU worker and the Go gateway, with automatic teardown."""
import argparse
import json
from pathlib import Path
import subprocess
from threading import Thread
from urllib.request import Request, urlopen

import torch

from .runtime import add_runtime_options, scheduler_from
from .scheduler import MODEL
from .server import Handler, ThreadingHTTPServer


def ask(url, prompt):
    request = Request(url + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                      data=json.dumps({"model": MODEL, "stream": True, "max_tokens": 64,
                                       "messages": [{"role": "user", "content": prompt}]}).encode())
    print("Prompt:", prompt)
    print("Response:", end=" ", flush=True)
    with urlopen(request, timeout=60) as response:
        for line in response:
            if line.strip() == b"data: [DONE]":
                print()
                return
            if line.startswith(b"data: "):
                delta = json.loads(line[6:])["choices"][0]["delta"]
                print(delta.get("content", ""), end="", flush=True)
    raise RuntimeError("truncated chat stream")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--prompt", default="What is the capital of France?")
    add_runtime_options(parser)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.scheduler = scheduler_from(args)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        binary = Path(__file__).resolve().parents[1] / "bin/gateway"
        port = 8090 if args.serve else 0
        worker = f"http://127.0.0.1:{server.server_port}"
        try:
            with subprocess.Popen([str(binary), "-listen", f"127.0.0.1:{port}", "-workers", worker, "-dashboard"],
                                  stdout=subprocess.PIPE, text=True) as proc:
                try:
                    address = proc.stdout.readline().strip()
                    if not address.startswith("127.0.0.1:"):
                        raise RuntimeError("gateway did not start")
                    url = "http://" + address
                    if args.serve:
                        print(f"Gateway {url} | Worker {worker}/stats | Ctrl-C to stop", flush=True)
                        if proc.wait():
                            raise RuntimeError("gateway exited")
                    else:
                        ask(url, args.prompt)
                except KeyboardInterrupt:
                    pass
                finally:
                    if proc.poll() is None:
                        proc.terminate()
        finally:
            server.shutdown()
            thread.join()
            server.scheduler.close()


if __name__ == "__main__":
    main()
