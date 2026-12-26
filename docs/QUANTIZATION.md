# CPU INT8 Quantization

`QuantizedDecoder` ([engine/quantized.py](../engine/quantized.py)) is a drop-in subclass of `Decoder` ([engine/model.py](../engine/model.py)) using weight-only symmetric per-output-channel INT8 quantization for SmolLM2-135M-Instruct on CPU.

## Backend Choice

Probed on this checkout (`Python 3.12.15`, `arm64`, `PyTorch 2.15.0`, `supported_engines: ['qnnpack']`, default `torch.backends.quantized.engine == 'none'`):

- **Selected**: `torch._weight_int8pack_mm` (ATen C++ CPU kernel). Takes contiguous 2D FP32 activations, contiguous `(out, in)` `torch.int8` weights, and `(out,)` FP32 per-row scales. Requires no global engine mutation, emits no deprecation warnings, and stores plain tensors with transparent storage sizes.
- **Not selected**:
  - `torch.ao.quantization.quantize_dynamic` (`qnnpack`): deprecated in PyTorch 2.15.0, fails under the default `'none'` engine (requiring global `torch.backends.quantized.engine = 'qnnpack'`), and hides repacked layout behind an opaque `LinearPackedParamsBase` object.
  - Fallback: if `torch._weight_int8pack_mm` is unavailable, `QuantizedDecoder` keeps linear projections in FP32 and sets `self.backend = "fp32"`.

## What Is Quantized vs Kept FP32

| Tensor group | Dtype | Bytes (`slots=4, context=512`) | Rationale |
|---|---|---:|---|
| 30× `qkv`, `o_proj`, `gate_up`, `down_proj` | `int8` weights | 106,168,320 | Large 2D projections (vs 424,673,280 FP32) |
| Per-output-channel projection scales | `float32` | 622,080 | One scale per output row (`absmax / 127`, min `1e-8`) |
| Tied `embedding` / LM head (`49152 × 576`) | `float32` | 113,246,208 | Lookup table + tied head; avoids duplicate quantized copy (`51.4%` of total) |
| RMSNorm weights (60 layer + 1 final) | `float32` | 140,544 | Small 1D vectors, precision-sensitive |
| RoPE buffers (`positions`, `cos`, `sin`) | `int64` / `float32` | 266,240 | Small persistent position tables |
| **Total `weight_bytes()`** | mixed | **220,443,392** (210.2 MiB) | **2.44× smaller (`-59.1%`)** vs 538,326,272 (513.4 MiB) FP32 |
| KV cache (`self.cache.nbytes`, excluded) | `float32` | 94,371,840 (90.0 MiB) | Dynamic activation cache, unchanged from `Decoder` |

Linear projections plus their scales shrink from `424,673,280` bytes to `106,790,400` bytes (**3.98×, `-74.9%`**). `weight_bytes()` sums deduplicated `untyped_storage().nbytes()` across every persistent non-KV tensor (`embedding`, `norm`, `positions`, `cos`, `sin`, per-layer norms, INT8 weights, and FP32 scales).

Projection weights are packed layer-by-layer via the shared decoder’s `pack` hook so the model does not retain all 30 FP32 projection layers simultaneously.

## Interface

`QuantizedDecoder(slots=4, context=512, root=ROOT, paged=True)` subclasses `Decoder`, inheriting `release`, `rms`, `prefill`, and `decode`, and exposing all matching attributes (`context`, `slots`, `eos`, `heads`, `kv`, `dim`, `eps`, `embedding`, `norm`, `layers`, `positions`, `cos`, `sin`, `pages`, `cache`, `lengths`) plus:

- `weight_bytes() -> int`: exact persistent non-KV tensor storage in bytes.
- `backend -> str`: `"weight_int8pack_mm"` or `"fp32"`.

`torch.backends.quantized.engine` is never modified.

## Verification and Spot Observations

Run offline with:

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m unittest -v engine.test_quantized
```

[engine/test_quantized.py](../engine/test_quantized.py) checks interface parity, zero global engine mutation, tensor dtypes, exact `weight_bytes()`, zero-row quantization safety, mixed-length prefill/decode accuracy vs FP32 `Decoder` (cosine similarity >0.995; exact top-1 check on the chat prompt), `paged=True` vs `paged=False`, shared-prefix refcounting and bounds errors, and serial vs batched decode consistency.

The runtime rejects INT8 mode if the required PyTorch kernel is absent. The underscore-prefixed kernel is a private API and may change with a PyTorch upgrade. The CPU worker uses the same attention, paging and normalization code for both modes.

See the [paired generation benchmark](../benchmarks/OPTIMIZATION.md) for measured throughput and output agreement. No peak RSS or power measurements are implied.
