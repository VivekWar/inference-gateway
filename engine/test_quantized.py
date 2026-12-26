"""Offline tests for the CPU INT8 QuantizedDecoder."""
import unittest

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from .model import Decoder, ROOT
from .quantized import QuantizedDecoder, _quantize_linear


def _retained_bytes(model):
    tensors = [model.embedding, model.norm, model.positions, model.cos, model.sin]
    for layer in model.layers:
        for item in layer:
            if isinstance(item, tuple):
                tensors.extend(item)
            else:
                tensors.append(item)
    return sum(t.nbytes for t in tensors)


class QuantizedDecoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.engine_before = torch.backends.quantized.engine
        cls.fp32 = Decoder(slots=2, context=64, paged=True)
        cls.quant = QuantizedDecoder(slots=2, context=64, paged=True)
        cls.tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))

    def test_interface_and_no_global_mutation(self):
        self.assertIsInstance(self.quant, Decoder)
        self.assertEqual(torch.backends.quantized.engine, self.engine_before)
        for attr in ("context", "slots", "eos", "heads", "kv", "dim", "eps",
                     "embedding", "norm", "layers", "positions", "cos", "sin",
                     "pages", "cache", "lengths"):
            self.assertTrue(hasattr(self.quant, attr), attr)
        self.assertEqual(self.quant.cache.shape, self.fp32.cache.shape)
        self.assertEqual(self.quant.cache.dtype, torch.float32)

    def test_dtypes_and_weight_bytes(self):
        self.assertEqual(self.quant.embedding.dtype, torch.float32)
        self.assertEqual(self.quant.norm.dtype, torch.float32)
        self.assertEqual(self.quant.backend,
                         "weight_int8pack_mm" if hasattr(torch, "_weight_int8pack_mm") else "fp32")
        for norm, qkv, out, post, gate_up, down in self.quant.layers:
            self.assertEqual(norm.dtype, torch.float32)
            self.assertEqual(post.dtype, torch.float32)
            for proj in (qkv, out, gate_up, down):
                if self.quant.backend == "weight_int8pack_mm":
                    self.assertIsInstance(proj, tuple)
                    self.assertEqual(proj[0].dtype, torch.int8)
                    self.assertEqual(proj[1].dtype, torch.float32)
                    self.assertEqual(proj[1].shape, (proj[0].size(0),))
                else:
                    self.assertEqual(proj.dtype, torch.float32)

        expected = _retained_bytes(self.quant)
        self.assertEqual(self.quant.weight_bytes(), expected)
        if self.quant.backend == "weight_int8pack_mm":
            fp32_bytes = _retained_bytes(self.fp32)
            self.assertLess(self.quant.weight_bytes(), fp32_bytes * 0.45)

    def test_zero_row_quantization(self):
        w = torch.zeros(4, 16)
        w[1, 3] = 2.0
        q, scale = _quantize_linear(w, True)
        self.assertEqual(q.dtype, torch.int8)
        self.assertTrue(torch.isfinite(scale).all())
        self.assertTrue((q[0] == 0).all())
        self.assertEqual(q[1, 3].item(), 127)

    @torch.inference_mode()
    def test_mixed_lengths_reuse_and_accuracy(self):
        prompts = [
            self.tok.encode(
                "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n",
                add_special_tokens=False).ids,
            [1, 257, 42],
        ]
        for i, prompt in enumerate(prompts):
            got = self.quant.prefill(i, prompt)[0]
            ref = self.fp32.prefill(i, prompt)[0]
            self.assertGreater(F.cosine_similarity(got[None], ref[None]).item(), 0.998)
            self.assertTrue(torch.isfinite(got).all())
            if i == 0:
                self.assertEqual(got.argmax().item(), ref.argmax().item())

        for step in range(5):
            if step == 2:
                prompts[0] = [1, 233]
                self.quant.prefill(0, prompts[0])
                self.fp32.prefill(0, prompts[0])
            order = [1, 0] if step % 2 else [0, 1]
            tokens = [111 + step, 678 + step]
            q_out = self.quant.decode(order, tokens)
            f_out = self.fp32.decode(order, tokens)
            for i in range(len(order)):
                cos = F.cosine_similarity(q_out[i:i + 1], f_out[i:i + 1]).item()
                self.assertGreater(cos, 0.995)
                self.assertTrue(torch.isfinite(q_out[i]).all())

    @torch.inference_mode()
    def test_paged_matches_contiguous(self):
        contiguous = QuantizedDecoder(slots=2, context=64, paged=False)
        prompt = [1, 14, 2487, 98, 876, 98, 100, 201]
        a = self.quant.prefill(0, prompt)
        b = contiguous.prefill(0, prompt)
        torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
        self.assertEqual(a.argmax().item(), b.argmax().item())
        for tok in (42, 77):
            a = self.quant.decode([0], [tok])
            b = contiguous.decode([0], [tok])
            torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
            self.assertEqual(a.argmax().item(), b.argmax().item())
        self.quant.release(0)

    def test_shared_prefix_and_bounds(self):
        common = list(range(1, 33))
        a, b = common + [82, 21], common + [57, 18, 29]
        qa = self.quant.prefill(0, a)[0]
        qb = self.quant.prefill(1, b)[0]
        fa = self.fp32.prefill(0, a)[0]
        fb = self.fp32.prefill(1, b)[0]
        self.assertEqual(self.quant.pages.stats()["shared_pages"], 2)
        self.assertGreater(F.cosine_similarity(qa[None], fa[None]).item(), 0.995)
        self.assertGreater(F.cosine_similarity(qb[None], fb[None]).item(), 0.995)

        out_q = self.quant.decode([1, 0], [17, 99])
        out_f = self.fp32.decode([1, 0], [17, 99])
        for i in range(2):
            self.assertGreater(F.cosine_similarity(out_q[i:i + 1], out_f[i:i + 1]).item(), 0.995)

        self.quant.release(1)
        self.fp32.release(1)
        self.quant.prefill(1, common)
        self.assertEqual(self.quant.pages.stats()["shared_pages"], 1)
        for slot in (0, 1):
            self.quant.release(slot)
            self.fp32.release(slot)

        with self.assertRaises(ValueError):
            self.quant.decode([0, 0], [5, 6])
        with self.assertRaises(ValueError):
            self.quant.prefill(0, [2] * 65)
        with self.assertRaises(ValueError):
            QuantizedDecoder(slots=0, context=64)
        with self.assertRaises(ValueError):
            QuantizedDecoder(slots=1, context=10000)

    def test_serial_vs_batched_consistency(self):
        prompts = [[1, 14, 2487, 98, 876], [1, 257, 42, 99, 100, 101]]
        serial_logits = []
        for p in prompts:
            serial_logits.append(self.quant.prefill(0, p)[0])
            serial_logits[-1] = self.quant.decode([0], [55])[0]
            self.quant.release(0)

        self.quant.prefill(0, prompts[0])
        self.quant.prefill(1, prompts[1])
        batched = self.quant.decode([1, 0], [55, 55])
        torch.testing.assert_close(batched[1], serial_logits[0], atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(batched[0], serial_logits[1], atol=2e-4, rtol=2e-4)
        self.quant.release(0)
        self.quant.release(1)
