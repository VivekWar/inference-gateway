"""Local credential setup and two-tenant tests. Never print API keys."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .cluster import ROOT, launch, stop

LOCAL = ROOT / ".local"
BINARY = str(ROOT / "bin/gateway")


def init(directory):
    directory.mkdir(mode=0o700, exist_ok=True)
    tenants = []
    for name in ("alpha", "beta"):
        location = directory / (name + ".key")
        if not location.exists():
            with os.fdopen(os.open(location, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as f:
                f.write(secrets.token_urlsafe(32))
        token = location.read_text().strip()
        if len(token) < 32:
            raise ValueError("invalid local key file")
        tenants.append(dict(id=name, key_hash=sha256(token.encode()).hexdigest(),
                            rpm=30, concurrent=2, daily_tokens=4096))
    config = directory / "tenants.json"
    if not config.exists():
        with os.fdopen(os.open(config, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as f:
            json.dump(tenants, f, indent=2)
    return config


@contextmanager
def gateway(worker, directory, port=0):
    config = init(directory)
    process, url = launch(BINARY, "-listen", f"127.0.0.1:{port}", "-policy", "affinity",
                          "-workers", worker, "-tenants", str(config))
    try:
        yield process, url
    finally:
        stop(process)


def call(url, directory, tenant, path="/usage", body=None):
    headers = {"Content-Type": "application/json"}
    if tenant:
        token = (directory / (tenant + ".key")).read_text().strip()
        headers["Authorization"] = "Bearer " + token
    req = Request(url + path, None if body is None else json.dumps(body).encode(), headers)
    with urlopen(req, timeout=20) as r:
        if body and body.get("stream"):
            events = []
            for line in r:
                payload = line.removeprefix(b"data: ").strip()
                if payload and payload != b"[DONE]":
                    events.append(json.loads(payload))
            return events[-1]
        return json.load(r)


def verify(worker, directory):
    with gateway(worker, directory) as (_, url):
        for path, code in [("/usage", 401), ("/metrics", 404), ("/status", 404)]:
            try:
                call(url, directory, None, path)
            except HTTPError as err:
                if err.code != code:
                    raise
            else:
                raise RuntimeError("unprotected route")
        text = "What is the capital of France?"
        charged = {"alpha": 0, "beta": 0}
        for tenant in ("alpha", "beta"):
            for chat in (False, True):
                for stream in (False, True):
                    data = dict(model="smollm2-135m", stream=stream)
                    if chat:
                        data.update(messages=[dict(role="user", content=text)], max_tokens=16)
                        path = "/v1/chat/completions"
                    else:
                        data.update(prompt=text, options={"num_predict": 16})
                        path = "/api/generate"
                    event = call(url, directory, tenant, path, data)
                    charged[tenant] += event["usage"]["completion_tokens"] if chat else event["eval_count"]
                    for _ in range(100):
                        u = call(url, directory, tenant)
                        if not u["active"]:
                            break
                        time.sleep(.01)
                    if u["reserved_tokens"] or u["used_tokens"] != charged[tenant] or u["estimated_tokens"]:
                        raise RuntimeError(u)
            if tenant == "alpha" and call(url, directory, "beta")["used_tokens"]:
                raise RuntimeError("usage leaked between tenants")
    with gateway(worker, directory) as (_, url):
        for tenant, count in charged.items():
            u = call(url, directory, tenant)
            if count <= 0 or u["used_tokens"] != count or u["admitted"] != 4:
                raise RuntimeError(u)
            print(f"{tenant}: 4 responses, {count} tokens, verified after restart")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("serve", "test", "usage", "ask"))
    parser.add_argument("--tenant", choices=("alpha", "beta"), default="alpha")
    parser.add_argument("--prompt", default="What is a compiler?")
    args = parser.parse_args()
    if args.command in ("usage", "ask"):
        url = "http://127.0.0.1:8092"
        if args.command == "usage":
            print(json.dumps(call(url, LOCAL, args.tenant), indent=2))
        else:
            body = dict(model="smollm2-135m", prompt=args.prompt, stream=False, options={"num_predict": 48})
            print(call(url, LOCAL, args.tenant, "/api/generate", body)["response"])
        return
    import sys
    worker, origin = launch(sys.executable, "-m", "engine.server", "--port", "0")
    try:
        if args.command == "test":
            with TemporaryDirectory() as directory:
                verify(origin, Path(directory))
        else:
            with gateway(origin, LOCAL, 8092) as (process, url):
                print(f"Tenant gateway {url} | local keys in .local/ | Ctrl-C to stop", flush=True)
                process.wait()
    except KeyboardInterrupt:
        pass
    finally:
        stop(worker)


if __name__ == "__main__":
    main()
