"""Weight-only CPU INT8 decoder for SmolLM2-135M-Instruct.

Uses PyTorch's native ATen ``_weight_int8pack_mm`` kernel (no global quantized
engine mutation and no deprecated ``torch.ao.quantization`` state). Only large
2D linear projections are quantized per output channel; tied embeddings/LM head
and RMSNorm weights stay FP32.
"""

import torch
from torch.nn import functional as F

from .model import Decoder, ROOT


def _quantize_linear(weight, use_int8):
    """Return ``(int8_weight, fp32_scale)`` when INT8 is enabled, else FP32."""
    if not use_int8 or weight.ndim != 2:
        return weight.contiguous()
    scale = weight.abs().amax(dim=1).clamp_min(1e-8) / 127.0
    quantized = torch.clamp((weight / scale[:, None]).round(), -127, 127)
    return quantized.to(torch.int8).contiguous(), scale.to(torch.float32).contiguous()


def _linear(x, weight):
    if isinstance(weight, tuple):
        quantized, scale = weight
        out = torch._weight_int8pack_mm(x.reshape(-1, x.size(-1)).contiguous(), quantized, scale)
        return out.view(*x.shape[:-1], quantized.size(0))
    return F.linear(x, weight)


class QuantizedDecoder(Decoder):
    """Drop-in CPU decoder using symmetric per-channel INT8 linear projections."""

    linear = staticmethod(_linear)

    def __init__(self, slots=4, context=512, root=ROOT, paged=True):
        self.backend = "weight_int8pack_mm" if hasattr(torch, "_weight_int8pack_mm") else "fp32"
        super().__init__(slots=slots, context=context, root=root, paged=paged)

    def pack(self, weight):
        return _quantize_linear(weight, self.backend == "weight_int8pack_mm")
