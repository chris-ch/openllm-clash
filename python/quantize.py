"""Signed 4-bit weight quantization in groups, without offsets.

Each row is split into groups of `group` consecutive weights that share one unsigned scale:
weight = integer * scale, with integers from -8 to 7 (-7 to 7 for the "max" method).
"""
import torch

METHODS = ("max", "mse")


def search_scale(w, importance=None):
    """The scale per group (last dimension) with the least squared rounding error.

    Smaller scales clip the largest weights but round the others more finely. `importance`
    weighs the error of each column.
    """
    largest = w.abs().amax(-1, keepdim=True).clamp_min(1e-9)
    best_error = torch.full_like(largest, torch.inf)
    best_scale = largest / 7
    for divisor in torch.linspace(7, 14, 36).tolist():
        scale = largest / divisor
        error = ((w / scale).round().clamp(-8, 7) * scale - w).square()
        if importance is not None:
            error = error * importance
        error = error.sum(-1, keepdim=True)
        better = error < best_error
        best_error = torch.where(better, error, best_error)
        best_scale = torch.where(better, scale, best_scale)
    return best_scale


def quantize_groups(weight, group, method):
    """Return (integers, scales) for a matrix; scales has one column per group."""
    rows, columns = weight.shape
    w = weight.float().view(rows, columns // group, group)
    if method == "max":
        scale, lowest = w.abs().amax(-1, keepdim=True).clamp_min(1e-9) / 7, -7
    else:
        scale, lowest = search_scale(w), -8
    return (w / scale).round().clamp(lowest, 7).view(rows, columns), scale[..., 0]


def fake_quantize(weight, group, method):
    """The weights as the quantized model sees them, in the original data type."""
    integers, scales = quantize_groups(weight, group, method)
    return (integers * scales.repeat_interleave(group, -1)).to(weight.dtype)


def quantizable(model):
    """Every weight matrix by name. The embedding is shared with the output layer."""
    assert model.lm_head.weight is model.model.embed_tokens.weight
    return {name: p for name, p in model.named_parameters() if p.dim() == 2}
