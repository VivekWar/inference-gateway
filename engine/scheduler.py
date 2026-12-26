"""One thread owns model state; HTTP handlers communicate through queues."""
from collections import Counter
from dataclasses import dataclass, field
from queue import Empty, Queue
from threading import Event, Lock, Thread
import logging

import torch
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from .model import ROOT
from .speculative import propose, verify

MODEL = "smollm2-135m"
SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"


@dataclass
class Job:
    ids: list[int]
    limit: int
    namespace: str = ""
    output: Queue = field(default_factory=Queue)
    canceled: Event = field(default_factory=Event)
    decoder: DecodeStream = field(default_factory=lambda: DecodeStream(skip_special_tokens=True))
    generated: list[int] = field(default_factory=list)


class Scheduler:
    def __init__(self, model, draft_size=0, weights="fp32", model_name=MODEL, root=ROOT):
        self.model_name = model_name
        self.weights = weights
        if not 0 <= draft_size <= 8:
            raise ValueError("draft size must be 0–8")
        self.draft_size = draft_size
        self.proposed = self.accepted = self.verifications = 0
        self.model = model
        self.tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.pending = Queue(maxsize=32)
        self.batches = Counter()
        self.tokens = 0
        self.page_stats = model.pages.stats() if model.pages else {}
        self.lock = Lock()
        self.stop = Event()
        self.thread = Thread(target=self.run, daemon=True)
        self.thread.start()

    def job(self, messages, limit):
        if type(limit) is not int or not 1 <= limit <= 256:
            raise ValueError("generation limit must be 1 to 256")
        if not isinstance(messages, list) or not messages:
            raise ValueError("provide text messages")
        text = ""
        for m in messages:
            if (not isinstance(m, dict) or m.get("role") not in ("user", "system", "assistant")
                    or not isinstance(m.get("content"), str)):
                raise ValueError("invalid text message")
            if not text and m["role"] != "system":
                text = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            text += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        ids = self.tok.encode(text + "<|im_start|>assistant\n", add_special_tokens=False).ids
        if len(ids) + limit > self.model.context:
            raise ValueError("prompt plus output exceeds context")
        return Job(ids, limit)

    def close(self):
        self.stop.set()
        self.thread.join(5)

    def stats(self):
        with self.lock:
            return {"model": self.model_name, "weights": self.weights, "draft_size": self.draft_size, "drafted": self.proposed,
                    "accepted": self.accepted, "verifications": self.verifications,
                    **self.page_stats, "tokens": self.tokens, "decode_batch_sizes": dict(self.batches), "queue": self.pending.qsize(),
                    "kv_bytes": self.model.cache.nbytes, "slots": self.model.slots}

    @torch.inference_mode()
    def run(self):
        active = {}
        while not self.stop.is_set():
            for slot, job in list(active.items()):
                if job.canceled.is_set():
                    self.model.release(slot)
                    del active[slot]
            try:
                # Admit a single prompt per round to bound interference with streams.
                if len(active) < self.model.slots:
                    try:
                        job = self.pending.get(timeout=0 if active else .1)
                    except Empty:
                        job = None
                    if job is not None and not job.canceled.is_set():
                        free = next(s for s in range(self.model.slots) if s not in active)
                        active[free] = job
                        token = self.model.prefill(free, job.ids, job.namespace).argmax(-1).item()
                        self.emit(active, free, token)
                if active:
                    slots = list(active)
                    if self.draft_size and len(slots) == 1 and self.pending.empty():
                        slot = slots[0]
                        job = active[slot]
                        remaining = job.limit - len(job.generated)
                        draft = propose(job.ids + job.generated, min(remaining - 1, self.draft_size))
                        if draft:
                            ids, accepted = verify(self.model, slot, job.generated[-1], draft)
                            with self.lock:
                                self.proposed += len(draft)
                                self.accepted += accepted
                                self.verifications += 1
                                self.batches[1] += 1
                            for token in ids:
                                self.emit(active, slot, token)
                            continue
                    tokens = [active[s].generated[-1] for s in slots]
                    predicted = self.model.decode(slots, tokens).argmax(-1).tolist()
                    with self.lock:
                        self.batches[len(slots)] += 1
                    for s, token in zip(slots, predicted):
                        self.emit(active, s, token)
            except Exception:
                logging.exception("decoder failed")
                for slot, job in active.items():
                    self.model.release(slot)
                    job.output.put(None)
                active.clear()
            finally:
                if self.model.pages:
                    with self.lock:
                        self.page_stats = self.model.pages.stats()

    def emit(self, active, slot, token):
        job = active[slot]
        with self.lock:
            self.tokens += 1
        job.generated.append(token)
        piece = job.decoder.step(self.tok, token) or ""
        reason = "stop" if token == self.model.eos else None
        if not reason and len(job.generated) == job.limit:
            reason = "length"
        if reason:
            self.model.release(slot)
            del active[slot]
        job.output.put((piece, reason, len(job.generated)))
