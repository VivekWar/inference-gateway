import unittest

import torch

from .model import Decoder
from .speculative import propose, verify


class VerificationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = Decoder(2, 64)

    def test_lookup(self):
        self.assertEqual(propose([7, 8, 9, 10, 7, 8], 2), [9, 10])
        self.assertEqual(propose([7, 8, 9], 2), [])
        self.assertEqual(propose([1, 2, 1, 2], 0), [])

    def test_rollback_and_bonus(self):
        m = self.model
        prompt = list(range(1, 16))
        last = m.prefill(0, prompt).argmax().item()
        reference = []
        for _ in range(7):
            token = reference[-1] if reference else last
            reference.append(m.decode([0], [token]).argmax().item())
        self.assertNotIn(m.eos, reference[:5])
        for n in range(6):
            m.prefill(1, prompt)
            draft = reference[:5]
            if n < 5:
                draft[n] = (draft[n] + 1) % 100
            output, hit = verify(m, 1, last, draft)
            self.assertEqual(hit, n)
            self.assertEqual(output, reference[:n + 1])
            self.assertEqual(len(m.pages.tables[1]), 1 if n == 0 else 2)
            next_id = m.decode([1], [output[-1]]).argmax().item()
            self.assertEqual(next_id, reference[n + 1])

    def test_early_stop(self):
        m = self.model
        first = m.prefill(0, [3, 17]).argmax().item()
        second = m.decode([0], [first]).argmax().item()
        m.prefill(0, [3, 17])
        old = m.eos
        try:
            m.eos = second
            self.assertEqual(verify(m, 0, first, [second, 77]), ([second], 1))
        finally:
            m.eos = old


class ScheduledLookupTest(unittest.TestCase):
    def test_paged_stream_with_reused_prefix(self):
        from .scheduler import Scheduler
        torch.set_num_threads(2)
        model = Decoder(slots=1, context=128)
        from .optimization_benchmark import PROMPTS

        def generate(text, draft):
            engine = Scheduler(model, draft)
            try:
                job = engine.job([{"role": "user", "content": text}], 32)
                engine.pending.put(job)
                while True:
                    event = job.output.get(timeout=5)
                    self.assertIsNotNone(event)
                    if event[1]:
                        break
                return job.generated, engine.stats()
            finally:
                engine.close()

        # A repetitive prompt alone does not imply the model repeats it.
        # Cover both a verified lookup and ordinary fallback to greedy decoding.
        for index in (1, 2):
            text = PROMPTS[index][1]
            before = model.pages.reused
            reference, _ = generate(text, 0)
            result, metrics = generate(text, 4)
            self.assertEqual(result, reference)
            if index == 1:
                self.assertGreater(metrics["accepted"], 0)
            else:
                self.assertEqual(metrics["drafted"], 0)
            self.assertGreater(model.pages.reused, before)
            self.assertEqual(model.pages.stats()["active_pages"], 0)
