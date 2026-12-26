"""Compare complete generated sequences, including EOS and slot reuse."""
import unittest

import torch

from .model import Decoder
from .scheduler import Scheduler


class GenerationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.engine = Scheduler(Decoder(slots=4))
        self.addCleanup(self.engine.close)

    def generate(self, concurrency):
        def enqueue(i):
            prompt = f"In one sentence, explain why {i} is an integer."
            job = self.engine.job([{"role": "user", "content": prompt}], 32)
            self.engine.pending.put(job, timeout=5)
            return job

        jobs = []
        for start in range(0, 16, concurrency):
            group = [enqueue(i) for i in range(start, start + concurrency)]
            for job in group:
                while True:
                    event = job.output.get(timeout=10)
                    self.assertIsNotNone(event)
                    if event[1]:
                        self.assertEqual(event[2], len(job.generated))
                        break
            jobs.extend(group)
        return [j.generated for j in jobs]

    def test_same_tokens(self):
        serial = self.generate(1)
        self.assertEqual(set(self.engine.stats()["decode_batch_sizes"]), {1})
        batched = self.generate(4)
        self.assertIn(4, self.engine.stats()["decode_batch_sizes"])
        for i, (a, b) in enumerate(zip(serial, batched)):
            with self.subTest(prompt=i):
                self.assertEqual(a, b)

    def test_cancel_and_limits(self):
        msg = [{"role": "user", "content": "Hi"}]
        for limit in (0, 300, True):
            with self.assertRaises(ValueError):
                self.engine.job(msg, limit)
        skipped = self.engine.job(msg, 1)
        skipped.canceled.set()
        self.engine.pending.put(skipped)
        valid = self.engine.job(msg, 1)
        self.engine.pending.put(valid)
        self.assertIsNotNone(valid.output.get(timeout=5))
        self.assertEqual(skipped.generated, [])
