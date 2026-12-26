"""Offline numerical checks using the independent HF reference implementation."""
import unittest

import torch
from transformers import LlamaForCausalLM

from .model import Decoder, ROOT


class DecoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = Decoder(slots=2, context=64)
        cls.ref = LlamaForCausalLM.from_pretrained(
            str(ROOT), local_files_only=True, dtype=torch.float32,
            attn_implementation="eager").eval()

    @torch.inference_mode()
    def check(self, ids, logits):
        expected = self.ref(torch.tensor([ids]), use_cache=False).logits[0, -1]
        torch.testing.assert_close(logits, expected, atol=2e-4, rtol=2e-4)
        self.assertEqual(expected.argmax().item(), logits.argmax().item())

    def test_mixed_lengths_and_reuse(self):
        prompts = [[1, 14, 2487, 98, 876, 98, 100, 201], [1, 257, 42]]
        for i, prompt in enumerate(prompts):
            self.check(prompt, self.model.prefill(i, prompt)[0])
        for step in range(5):
            if step == 2:
                prompts[0] = [1, 233]
                self.model.prefill(0, prompts[0])
            order = [1, 0] if step % 2 else [0, 1]
            tokens = [111 + step, 678 + step]
            batch = self.model.decode(order, tokens)
            for i, slot in enumerate(order):
                prompts[slot].append(tokens[i])
                self.check(prompts[slot], batch[i])

    def test_bounds(self):
        with self.assertRaises(ValueError):
            self.model.decode([0, 0], [5, 6])
        with self.assertRaises(ValueError):
            self.model.prefill(0, [2] * 65)

    def test_shared_prefix_and_divergence(self):
        common = list(range(1, 33))
        a, b = common + [82, 21], common + [57, 18, 29]
        self.check(a, self.model.prefill(0, a)[0])
        self.check(b, self.model.prefill(1, b)[0])
        self.assertEqual(self.model.pages.stats()["shared_pages"], 2)
        out = self.model.decode([1, 0], [17, 99])
        self.check(b + [17], out[0])
        self.check(a + [99], out[1])
        self.model.release(1)
        self.check(common, self.model.prefill(1, common)[0])
        self.assertEqual(self.model.pages.stats()["shared_pages"], 1)
        for slot in (0, 1):
            self.model.release(slot)
