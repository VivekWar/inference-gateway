"""CPU decoder for the pinned SmolLM2-135M-Instruct checkpoint.

The scheduler owns the cache. Each row is one request slot; each position
is written before it participates in attention, including after slot reuse.
"""
import json
from pathlib import Path

from .pages import PageTable

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1] / ".models" / "smollm2"


class Decoder:
    linear = staticmethod(F.linear)

    def pack(self, weight):
        return weight

    def __init__(self, slots=4, context=512, root=ROOT, paged=True):
        cfg = json.loads((root / "config.json").read_text())
        self.context = context
        self.slots = slots
        self.eos = cfg["eos_token_id"]
        self.heads = cfg["num_attention_heads"]
        self.kv = cfg["num_key_value_heads"]
        self.dim = cfg["hidden_size"] // self.heads
        self.eps = cfg["rms_norm_eps"]
        if not 1 <= context <= cfg["max_position_embeddings"] or slots < 1:
            raise ValueError("invalid cache dimensions")
        weights = load_file(root / "model.safetensors", device="cpu")
        self.embedding = weights["model.embed_tokens.weight"].float()
        self.norm = weights["model.norm.weight"].float()
        self.layers = []
        for i in range(cfg["num_hidden_layers"]):
            prefix = f"model.layers.{i}."

            def get(name):
                return weights[prefix + name + ".weight"].float()

            qkv = torch.cat([get(f"self_attn.{k}_proj") for k in "qkv"])
            gate_up = torch.cat([get(f"mlp.{k}_proj") for k in ("gate", "up")])
            self.layers.append((get("input_layernorm"), self.pack(qkv), self.pack(get("self_attn.o_proj")),
                                get("post_attention_layernorm"), self.pack(gate_up), self.pack(get("mlp.down_proj"))))
        freq = 1 / cfg["rope_theta"] ** (torch.arange(0, self.dim, 2).float() / self.dim)
        self.positions = torch.arange(context)
        phases = torch.outer(self.positions.float(), freq).repeat(1, 2)
        self.cos, self.sin = phases.cos(), phases.sin()
        self.pages = PageTable(slots, context) if paged else None
        shape = ((self.pages.capacity * self.pages.size,) if paged else (slots, context))
        self.cache = torch.empty(len(self.layers), 2, *shape, self.kv, self.dim)
        if not paged:
            self.cache.zero_()
        self.lengths = [0] * slots

    def weight_bytes(self):
        """Return actual bytes of all retained non-KV tensors (weights, scales, norms, RoPE)."""
        tensors = [self.embedding, self.norm, self.positions, self.cos, self.sin]
        for layer in self.layers:
            for item in layer:
                if isinstance(item, tuple):
                    tensors.extend(item)
                else:
                    tensors.append(item)
        seen = set()
        total = 0
        for tensor in tensors:
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += storage.nbytes()
        return total

    def release(self, slot):
        if self.pages:
            self.pages.release(slot)
        self.lengths[slot] = 0

    def rms(self, x, scale):
        return F.rms_norm(x, (x.size(-1),), scale, self.eps)

    @torch.inference_mode()
    def prefill(self, slot, ids, namespace=""):
        """Return next-token logits after evaluating just the uncached suffix."""
        if not 0 < len(ids) <= self.context:
            raise ValueError("invalid prompt length")
        hit = self.pages.match(slot, ids, namespace) if self.pages else 0
        logits = self._forward([slot], torch.tensor([ids[hit:]]), [hit], True)
        if self.pages:
            self.pages.publish(slot, ids, namespace)
        return logits

    @torch.inference_mode()
    def decode(self, slots, ids):
        """Advance one token per live slot, allowing different context lengths."""
        if len(set(slots)) != len(slots) or len(slots) != len(ids):
            raise ValueError("one token per distinct slot required")
        return self._forward(slots, torch.tensor(ids)[:, None],
                             [self.lengths[s] for s in slots], False)

    def _forward(self, slots, ids, offsets, prefill, all_logits=False):
        batch, width = ids.shape
        end = max(offsets) + width
        if not width or end > self.context:
            raise ValueError("invalid sequence length")
        rows = torch.tensor(slots)
        pos = torch.tensor(offsets)[:, None] + self.positions[:width]
        cos, sin = self.cos[pos].unsqueeze(2), self.sin[pos].unsqueeze(2)
        causal = prefill and offsets[0] == 0
        mask = None if causal else (self.positions[:end] <= pos[:, :, None])[:, None]
        if self.pages:
            lookup = self.pages.addresses(slots, offsets, width)
            writes = lookup.gather(1, pos)

        def rotate(t):
            left, right = t.chunk(2, dim=-1)
            return t * cos + torch.cat((-right, left), dim=-1) * sin

        x = self.embedding[ids]
        for i, (norm, qkv, out, post, gate_up, down) in enumerate(self.layers):
            projected = self.linear(self.rms(x, norm), qkv).view(batch, width, -1, self.dim)
            q, k, v = projected.split((self.heads, self.kv, self.kv), dim=2)
            q, k = rotate(q), rotate(k)
            keys, values = self.cache[i]
            if self.pages:
                keys[writes], values[writes] = k, v
                if not causal:
                    k, v = keys[lookup], values[lookup]
            else:
                keys[rows[:, None], pos] = k
                values[rows[:, None], pos] = v
                if not prefill:
                    k, v = keys[rows, :end], values[rows, :end]
            # Grouped-query attention shares each KV head across three query heads.
            a = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                attn_mask=mask, is_causal=causal, enable_gqa=True)
            x = x + self.linear(a.transpose(1, 2).reshape(batch, width, -1), out)
            gate, up = self.linear(self.rms(x, post), gate_up).chunk(2, dim=-1)
            x = x + self.linear(F.silu(gate) * up, down)
        for slot, start in zip(slots, offsets):
            self.lengths[slot] = start + width
        return F.linear(self.rms(x if all_logits else x[:, -1], self.norm), self.embedding)
