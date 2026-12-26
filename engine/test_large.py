"""Optional 360M reference test after make setup-mixed."""
import unittest

import torch
from transformers import LlamaForCausalLM

from .model import Decoder, ROOT


class LargeModelTest(unittest.TestCase):
    @unittest.skipUnless((ROOT.parent / "smollm2-360m/model.safetensors").exists(),
                         "run make setup-mixed to enable the large model check")
    @torch.inference_mode()
    def test_large_checkpoint(self):
        torch.set_num_threads(2)
        root = ROOT.parent / "smollm2-360m"
        model = Decoder(slots=1, context=64, root=root)
        ref = LlamaForCausalLM.from_pretrained(str(root), local_files_only=True,
                                               dtype=torch.float32, attn_implementation="eager").eval()
        ids = list(range(1, 30))
        out = model.prefill(0, ids)
        for _ in range(3):
            expected = ref(torch.tensor([ids]), use_cache=False).logits[:, -1]
            torch.testing.assert_close(out, expected, atol=2e-4, rtol=2e-4)
            token = out.argmax().item()
            self.assertEqual(token, expected.argmax().item())
            ids.append(token)
            out = model.decode([0], [token])
