"""Simulated INT8 for activations, queries and the KV cache (plan step 1c).

Values are rounded to integers from -127 to 127 times a scale, then used as floats. Scales are
exact here; their encoding belongs to the integer model of step 1d.
"""
import torch
from transformers import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def round_blocks(x, block, bits=8):
    """One scale per `block` consecutive values of the last dimension; 0 means one per vector."""
    top = 2 ** (bits - 1) - 1
    blocks = x.float().unflatten(-1, (-1, block or x.shape[-1]))
    scale = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-9) / top
    return ((blocks / scale).round() * scale).flatten(-2).to(x.dtype)


def attention(module, query, key, value, mask, **kwargs):
    """Attention on rounded head vectors. Cached K and V were rounded when they were stored."""
    formats = module.int8
    if formats["queries"]:
        query = round_blocks(query, 0)
    if formats["kv"] and not formats["cached"]:
        key, value = round_blocks(key, 0), round_blocks(value, 0)
    return sdpa_attention_forward(module, query, key, value, mask, **kwargs)


ALL_ATTENTION_FUNCTIONS.register("int8", attention)
ALL_MASK_ATTENTION_FUNCTIONS.register("int8", sdpa_mask)  # without it, padding would be ignored


class RoundingCache(DynamicCache):
    """Rounds K and V once, when they are stored."""

    def update(self, key, value, *args, **kwargs):
        return super().update(round_blocks(key, 0), round_blocks(value, 0), *args, **kwargs)


def prepare_cache(module, args, kwargs):
    """Before each attention layer: make sure its cache, if any, rounds what it stores."""
    cache = kwargs.get("cache")
    module.int8["cached"] = cache is not None
    if module.int8["kv"] and type(cache) is DynamicCache:
        cache.__class__ = RoundingCache


def enable(model, activations=None, queries=False, kv=False, bits=8):
    """Switch the formats on. `activations` is the block size (0: whole vector, None: off).

    Returns a function that removes the hooks again; call it before enabling other formats.
    """
    hooks = []
    for layer in model.model.layers:
        layer.self_attn.int8 = dict(queries=queries, kv=kv, cached=False)
        hooks.append(layer.self_attn.register_forward_pre_hook(prepare_cache, with_kwargs=True))
    model.config._attn_implementation = "int8"
    if activations is not None:
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                hooks.append(module.register_forward_pre_hook(
                    lambda _, args: (round_blocks(args[0], activations, bits),)))
    return lambda: [hook.remove() for hook in hooks]
