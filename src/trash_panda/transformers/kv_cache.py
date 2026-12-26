"""The VRAM that the KV cache of a language model needs, and the check that a call to generate() stays inside it.

    kv_cache_bytes(config, max_context, batch=1, dtype=torch.bfloat16)   # the worst-case size, from the model's config
    guard_generate(model, max_context, max_batch)                        # model.generate() refuses a call that is too long

The cache that generate() makes grows with the sequence: every layer keeps a key and a value for each token, so its size is
`2 * layers * kv_heads * head_dim * bytes per element * tokens * rows`. The plan cannot see it (it plans the weights), so
TrashPandaModel takes this size off the VRAM budget (`reserve_vram`) when it is given a `max_context`. Nothing is allocated
for it; the cache is made by generate() as usual and grows into the room that was left. The guard is what keeps a call from
growing past that room.

Layers that keep a key and a value for each token (full attention) and sliding-window layers (`sliding_attention`, and
`chunked_attention`, which transformers caches the same way) are sized. Linear-attention layers, compressed caches (MLA and the
compressed or indexed layer types) and configs with a different shape per layer are refused with NotImplementedError, because
a guess would be wrong in either direction.

A sliding layer of transformers (`DynamicSlidingWindowLayer`) stores a slice of the tensor it has just built, which is a view:
after a prompt of P tokens the layer still holds the storage of P tokens, and only the next token it sees replaces it by one of
`window` tokens. So the peak of a sliding layer is `max(prompt, min(tokens, window))`, and the sizing takes the prompt length
when it is known. Without it the prompt is taken to be the whole `max_context`, which is as large as a full-attention layer."""

from __future__ import annotations

import functools
from typing import Any, Optional

import torch


def _text_config(config):
    """The config of the text model: a multimodal config keeps it in `text_config`."""
    getter = getattr(config, "get_text_config", None)
    if getter is not None:
        return getter()
    return getattr(config, "text_config", config)


_SIZED = ("full_attention", "sliding_attention", "chunked_attention", "dummy")


def _layer_types(cfg) -> list:
    """The type of every layer, as transformers works it out (`get_layer_types_and_kwargs`): `layer_types` of the config, or
    sliding_attention / chunked_attention / full_attention from `sliding_window` and `attention_chunk_size`."""
    types = getattr(cfg, "layer_types", None)
    if types is not None:
        return list(types)
    layers = int(getattr(cfg, "num_hidden_layers", None) or 0)
    if getattr(cfg, "use_sliding_window", None) is not False and getattr(cfg, "sliding_window", None) is not None:
        return ["sliding_attention"] * layers
    if getattr(cfg, "attention_chunk_size", None) is not None:
        return ["chunked_attention"] * layers
    return ["full_attention"] * layers


def _window(cfg, kind: str) -> Optional[int]:
    return getattr(cfg, "attention_chunk_size" if kind == "chunked_attention" else "sliding_window", None)


_SHAPE = ("num_key_value_heads", "num_attention_heads", "head_dim", "hidden_size", "sliding_window", "attention_chunk_size")


def _different_shapes(cfg) -> bool:
    """Whether the layers have different KV shapes or windows. `per_layer_config` of transformers is a view with one config
    per layer, always present, so the layers are compared; a plain dict of overrides is read for the same keys."""
    per_layer = getattr(cfg, "per_layer_config", None)
    if not per_layer:
        return False
    if isinstance(per_layer, dict):
        return any(key in (over or {}) for over in per_layer.values() for key in _SHAPE)
    try:
        configs = list(per_layer)
    except TypeError:
        return True
    return any(getattr(c, key, None) != getattr(cfg, key, None) for c in configs for key in _SHAPE)


def _unsized_layout(cfg) -> Optional[str]:
    """What makes the cache of this config impossible to size (said in a few words), or None when every layer is full
    attention or a sliding window with a known size."""
    if _different_shapes(cfg):
        return "its layers have different shapes (per_layer_config)"
    if getattr(cfg, "kv_lora_rank", None) is not None:
        return "it keeps compressed keys (kv_lora_rank is set)"
    types = _layer_types(cfg)
    other = sorted({t for t in types if t not in _SIZED})
    if other:
        return f"its layers are not all full attention or a sliding window (layer_types: {', '.join(other)})"
    if getattr(cfg, "use_sliding_window", False) and not any(t != "full_attention" for t in types):
        return "it uses a sliding window that its config does not give"
    for kind in set(types) - {"full_attention", "dummy"}:
        window = _window(cfg, kind)
        if not isinstance(window, int) or window < 1:
            return f"a {kind} layer has no window size in the config"
    return None


def kv_cache_bytes(config: Any, max_context: int, *, batch: int = 1, dtype: torch.dtype = torch.bfloat16,
                   prompt: Optional[int] = None) -> int:
    """The size in bytes of the KV cache for `batch` sequences of `max_context` tokens, from the model's config.

    dtype    what the cache holds: the compute dtype of the model
    prompt   the tokens of the prompt, when known (at most `max_context`): a sliding-window layer holds the storage of the whole
             prompt until it sees the next token (see the top of this file). Default None: the prompt is the whole `max_context`,
             the worst case

    Raises NotImplementedError for a model whose layers cannot be sized (linear attention, compressed keys, a different shape
    per layer), and ValueError when the config does not say how many layers, heads or head dimensions there are."""
    cfg = _text_config(config)
    why = _unsized_layout(cfg)
    if why is not None:
        raise NotImplementedError(
            f"the KV cache of this model cannot be sized: {why}. trash-panda sizes layers that keep a full key and value for "
            "each token and sliding-window layers, because a guess would be wrong in either direction.")

    layers = getattr(cfg, "num_hidden_layers", None)
    heads = getattr(cfg, "num_attention_heads", None)
    kv_heads = getattr(cfg, "num_key_value_heads", None) or heads
    head_dim = getattr(cfg, "head_dim", None)
    if head_dim is None and heads and getattr(cfg, "hidden_size", None):
        head_dim = cfg.hidden_size // heads
    if not (layers and kv_heads and head_dim):
        raise ValueError("max_context: the config does not give the number of layers, KV heads and the head dimension.")
    types = _layer_types(cfg)
    if len(types) != int(layers):
        raise NotImplementedError(
            f"the KV cache of this model cannot be sized: layer_types has {len(types)} entries for {layers} layers.")
    tokens = int(max_context)
    held = tokens if prompt is None else max(0, min(int(prompt), tokens))
    total = 0
    for kind in types:
        if kind == "full_attention":
            total += tokens
        elif kind != "dummy":                                          # sliding_attention, chunked_attention
            total += max(held, min(tokens, _window(cfg, kind)))
    element = torch.empty((), dtype=dtype).element_size()
    return 2 * total * int(kv_heads) * int(head_dim) * element * int(batch)


def _rows_and_length(args: tuple, kwargs: dict):
    """(sequences, tokens of the prompt) of a generate() call, or None when the input is not a tensor of ids or embeddings."""
    given = args[0] if args else kwargs.get("inputs")
    if given is None:
        given = kwargs.get("input_ids")
    if given is None:
        given = kwargs.get("inputs_embeds")
    shape = getattr(given, "shape", None)
    if shape is None or len(shape) < 2:
        return None
    return int(shape[0]), int(shape[1])


def call_tokens(model, args: tuple, kwargs: dict) -> Optional[tuple]:
    """(sequences the cache holds, tokens each of them reaches) for a generate() call, or None when it cannot be told."""
    found = _rows_and_length(args, kwargs)
    if found is None:
        return None
    batch, prompt = found
    gen = kwargs.get("generation_config") or getattr(model, "generation_config", None)

    def option(name):
        value = kwargs.get(name)
        return value if value is not None else getattr(gen, name, None)

    new = kwargs.get("max_new_tokens")
    length = kwargs.get("max_length")
    if new is None and length is None:
        new = getattr(gen, "max_new_tokens", None)
        length = getattr(gen, "max_length", None)
    total = prompt + new if new is not None else length
    if total is None:
        return None
    beams = option("num_beams") or 1
    returned = option("num_return_sequences") or 1
    return batch * (beams if beams > 1 else returned), int(total)


def guard_generate(model, max_context: int, max_batch: int = 1, max_prompt: Optional[int] = None) -> None:
    """Make model.generate() raise a ValueError, before anything runs, for a call whose cache would not fit in the room that
    was reserved: sequences times tokens (the prompt and the new tokens) above `max_batch * max_context`, or, when
    `max_prompt` is given, a prompt longer than that."""
    original = model.generate

    @functools.wraps(original)
    def generate(*args, **kwargs):
        shape = _rows_and_length(args, kwargs)
        if max_prompt is not None and shape is not None and shape[1] > max_prompt:
            raise ValueError(
                f"generate() was given a prompt of {shape[1]} tokens, and the VRAM that is kept for the KV cache covers prompts "
                f"of up to {max_prompt} tokens (max_prompt). Shorten the prompt, or load the model with a larger max_prompt.")
        found = call_tokens(model, args, kwargs)
        if found is not None:
            rows, total = found
            if rows * total > max_batch * max_context:
                raise ValueError(
                    f"generate() was asked for {rows} sequence(s) of up to {total} tokens, and the VRAM that is kept for the "
                    f"KV cache covers {max_batch} sequence(s) of {max_context} tokens (max_context, max_batch). Shorten the "
                    "call, or load the model with a larger max_context.")
        return original(*args, **kwargs)

    model.generate = generate
