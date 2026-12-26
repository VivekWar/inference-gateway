"""Loopback HTTP adapter for greedy, text-only CPU generation."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Empty, Full
from uuid import uuid4

import torch

from .runtime import add_runtime_options, scheduler_from
from .scheduler import MODEL


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def write_chunk(self, data):
        # Without explicit framing, EOF after a process crash looks like success.
        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")

    def log_message(self, *args):
        pass

    def reply(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/stats":
            self.reply(self.server.scheduler.stats())
        else:
            self.send_error(404)

    def do_POST(self):
        chat = self.path == "/v1/chat/completions"
        if not chat and self.path != "/api/generate":
            return self.send_error(404)
        self.connection.settimeout(15)
        engine = self.server.scheduler
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 65536:
                raise ValueError("expected 1 to 65536 bytes of JSON")
            req = json.loads(self.rfile.read(n))
            if not isinstance(req, dict) or req.get("model") != engine.model_name:
                raise ValueError(f"model must be {engine.model_name}")
            options = req if chat else req.get("options", {})
            if not isinstance(options, dict) or options.get("temperature", 0) != 0:
                raise ValueError("only greedy generation is supported")
            messages = req.get("messages") if chat else [{"role": "user", "content": req.get("prompt")}]
            limit = options.get("max_tokens" if chat else "num_predict", 64)
            stream = req.get("stream", not chat)
            if not isinstance(stream, bool):
                raise ValueError("stream must be boolean")
            job = engine.job(messages, limit)
            job.namespace = self.headers.get("X-Inference-Namespace", "")
            engine.pending.put_nowait(job)
        except (ValueError, RecursionError) as err:
            self.close_connection = True
            return self.reply({"error": str(err)}, 400)
        except Full:
            return self.reply({"error": "worker busy"}, 503)

        try:
            self.respond(job, chat, stream)
        except OSError:
            self.close_connection = True
        finally:
            job.canceled.set()

    def respond(self, job, chat, stream):
        uid = "chatcmpl-" + uuid4().hex
        started = False
        text = ""
        while True:
            try:
                event = job.output.get(timeout=90)
            except Empty:
                event = None
            if event is None:
                if not started:
                    return self.reply({"error": "worker failed"}, 500)
                # A partial reply must not look like a completed generation.
                self.close_connection = True
                return
            piece, reason, count = event
            text += piece
            if not stream and not reason:
                continue
            if chat:
                message = {"content": piece if stream else text}
                if not started:
                    message["role"] = "assistant"
                data = {"id": uid, "model": self.server.scheduler.model_name,
                        "object": "chat.completion.chunk" if stream else "chat.completion",
                        "choices": [{"index": 0, "finish_reason": reason,
                                     "delta" if stream else "message": message}]}
                if not stream or reason:
                    data["usage"] = {"prompt_tokens": len(job.ids), "completion_tokens": count,
                                     "total_tokens": len(job.ids) + count}
            else:
                data = {"model": self.server.scheduler.model_name, "response": piece if stream else text, "done": bool(reason)}
                if reason:
                    data.update(eval_count=count, prompt_eval_count=len(job.ids), done_reason=reason)
            if not stream:
                return self.reply(data)
            if not started:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream" if chat else "application/x-ndjson")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                started = True
            payload = json.dumps(data)
            self.write_chunk((f"data: {payload}\n\n" if chat else payload + "\n").encode())
            if reason:
                if chat:
                    self.write_chunk(b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
                return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", choices=("127.0.0.1", "0.0.0.0"), default="127.0.0.1",
                        help="use 0.0.0.0 only inside a private container network")
    parser.add_argument("--port", type=int, default=11550)
    parser.add_argument("--slots", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--threads", type=int, default=2)
    add_runtime_options(parser)
    parser.add_argument("--model", choices=[MODEL, "smollm2-360m"], default=MODEL)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with ThreadingHTTPServer((args.bind, args.port), Handler) as server:
        server.scheduler = scheduler_from(args, slots=args.slots)
        print(f"{args.bind}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.scheduler.close()


if __name__ == "__main__":
    main()
