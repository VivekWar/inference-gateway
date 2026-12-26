"""Offline checks for deterministic routing trace generation and tokenizer fit."""
from pathlib import Path
import unittest

from tokenizers import Tokenizer

from .routing_trace import MODEL, trace

ROOT = Path(__file__).resolve().parents[1] / ".models" / "smollm2"
SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"


def _chat_ids(tok, prompt):
    text = (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return tok.encode(text, add_special_tokens=False).ids


class RoutingTraceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))

    def _check_schema_and_fit(self, items):
        self.assertEqual(len(items), 24)
        lengths = []
        for item in items:
            self.assertEqual(set(item), {"model", "prompt", "stream", "options"})
            self.assertEqual(item["model"], MODEL)
            self.assertIs(item["stream"], True)
            self.assertEqual(item["options"], {"num_predict": 8, "temperature": 0})
            self.assertIsInstance(item["prompt"], str)
            ids = _chat_ids(self.tok, item["prompt"])
            self.assertLessEqual(len(ids) + 8, 512)
            lengths.append(len(ids))
        return lengths

    def test_determinism_and_invalid_kind(self):
        self.assertEqual(trace("shared"), trace("shared"))
        self.assertEqual(trace("unique"), trace("unique"))
        with self.assertRaises(ValueError):
            trace("other")

    def test_shared_order_prefixes_and_distinctness(self):
        items = trace("shared")
        lengths = self._check_schema_and_fit(items)
        prompts = [item["prompt"] for item in items]
        self.assertEqual(len(set(prompts)), 24)

        order = "AABBCCDD" * 3
        groups = {label: [] for label in "ABCD"}
        for label, prompt in zip(order, prompts):
            groups[label].append(prompt)

        prefixes = {}
        for label, group in groups.items():
            self.assertEqual(len(group), 6)
            prefix = group[0].rsplit(" In one sentence,", 1)[0]
            words = len(prefix.split())
            self.assertGreaterEqual(words, 135)
            self.assertLessEqual(words, 165)
            for p in group:
                self.assertTrue(p.startswith(prefix))
            prefixes[label] = prefix

        self.assertEqual(len({p[:256] for p in prefixes.values()}), 4)
        first_blocks = {
            tuple(self.tok.encode(p, add_special_tokens=False).ids[:16])
            for p in prefixes.values()
        }
        self.assertEqual(len(first_blocks), 4)
        # Adjacent AABBCCDD pairs match on prefix across all 3 cycles.
        for cycle in range(3):
            base = cycle * 8
            for offset in (0, 2, 4, 6):
                self.assertEqual(prompts[base + offset][:256], prompts[base + offset + 1][:256])
            self.assertEqual(len({prompts[base + o][:256] for o in (0, 2, 4, 6)}), 4)
        self.assertLess(max(lengths) - min(lengths), 60)

    def test_unique_distinctness_and_similar_length(self):
        shared_len = self._check_schema_and_fit(trace("shared"))
        items = trace("unique")
        unique_len = self._check_schema_and_fit(items)
        prompts = [item["prompt"] for item in items]
        self.assertEqual(len(set(prompts)), 24)
        self.assertEqual(len({p[:256] for p in prompts}), 24)
        first_blocks = {
            tuple(self.tok.encode(p, add_special_tokens=False).ids[:16])
            for p in prompts
        }
        self.assertEqual(len(first_blocks), 24)
        for p in prompts:
            words = len(p.split())
            self.assertGreaterEqual(words, 130)
            self.assertLessEqual(words, 175)
        avg_shared = sum(shared_len) / len(shared_len)
        avg_unique = sum(unique_len) / len(unique_len)
        self.assertLess(abs(avg_unique - avg_shared), 60)
