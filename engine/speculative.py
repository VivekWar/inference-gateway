"""Greedy prompt lookup. No draft model or network required."""
from math import ceil

import torch


def propose(history, count, min_match=2, max_match=8):
    """Copy tokens after the longest prior occurrence of the current suffix."""
    if count <= 0:
        return []
    for size in range(min(max_match, len(history) - 1), min_match - 1, -1):
        suffix = history[-size:]
        for end in range(len(history) - 1, size - 1, -1):
            if history[end - size:end] == suffix:
                return history[end:end + count]
    return []


@torch.inference_mode()
def verify(model, slot, last, draft):
    """Consume last + proposed tokens. Retain only the verified cache positions.

    The last emitted token remains unconsumed, exactly as after normal decode.
    One forward pass supplies the correction or the all-accepted bonus token.
    """
    start = model.lengths[slot]
    inputs = torch.tensor([[last] + draft])
    scores = model._forward([slot], inputs, [start], False, all_logits=True)
    predictions = scores[0].argmax(-1).tolist()
    accepted = 0
    for i, prediction in enumerate(predictions):
        if i == len(draft) or prediction != draft[i]:
            break
        accepted += 1
        if prediction == model.eos:
            break
    output = predictions[:i + 1]
    keep = start + len(output)
    model.lengths[slot] = keep
    if model.pages:
        # Generated pages are never published. Drop unused tail blocks immediately.
        model.pages.trim(slot, ceil(keep / model.pages.size))
    return output, accepted
