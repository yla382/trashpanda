"""The VRAM that the KV cache of a language model needs, and the check that a call to generate() stays inside it.

    kv_cache_bytes(config, max_context, batch=1, dtype=torch.bfloat16)   # the worst-case size, from the model's config
    guard_generate(model, max_context, max_batch)                        # model.generate() refuses a call that is too long

The cache that generate() makes grows with the sequence: every layer keeps a key and a value for each token, so its size is
`2 * layers * kv_heads * head_dim * bytes per element * tokens * rows`. The plan cannot see it (it plans the weights), so
TrashPandaModel takes this size off the VRAM budget (`reserve_vram`) when it is given a `max_context`. Nothing is allocated
for it; the cache is made by generate() as usual and grows into the room that was left. The guard is what keeps a call from
growing past that room.

Only models whose every layer keeps a full key and value for each token are sized: sliding-window layers, linear-attention
layers and compressed caches (MLA) are refused with NotImplementedError, because a guess would be wrong in either direction."""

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


def _unsized_layout(cfg) -> Optional[str]:
    """What makes the cache of this config impossible to size (said in a few words), or None when every layer keeps a full key
    and value for each token."""
    types = getattr(cfg, "layer_types", None)
    if types is not None and any(t != "full_attention" for t in types):
        return f"its layers are not all full attention (layer_types: {', '.join(sorted(set(types)))})"
    if getattr(cfg, "use_sliding_window", False):
        return "it uses a sliding window"
    if getattr(cfg, "kv_lora_rank", None) is not None:
        return "it keeps compressed keys (kv_lora_rank is set)"
    return None


def kv_cache_bytes(config: Any, max_context: int, *, batch: int = 1, dtype: torch.dtype = torch.bfloat16) -> int:
    """The size in bytes of the KV cache for `batch` sequences of `max_context` tokens, from the model's config.

    dtype   what the cache holds: the compute dtype of the model

    Raises NotImplementedError for a model whose layers do not all keep a full key and value per token, and ValueError when the
    config does not say how many layers, heads or head dimensions there are."""
    cfg = _text_config(config)
    why = _unsized_layout(cfg)
    if why is not None:
        raise NotImplementedError(
            f"the KV cache of this model cannot be sized: {why}. trash-panda sizes only models whose every layer keeps a full "
            "key and value for each token, because a guess would be wrong in either direction.")

    layers = getattr(cfg, "num_hidden_layers", None)
    heads = getattr(cfg, "num_attention_heads", None)
    kv_heads = getattr(cfg, "num_key_value_heads", None) or heads
    head_dim = getattr(cfg, "head_dim", None)
    if head_dim is None and heads and getattr(cfg, "hidden_size", None):
        head_dim = cfg.hidden_size // heads
    if not (layers and kv_heads and head_dim):
        raise ValueError("max_context: the config does not give the number of layers, KV heads and the head dimension.")
    element = torch.empty((), dtype=dtype).element_size()
    return 2 * int(layers) * int(kv_heads) * int(head_dim) * element * int(max_context) * int(batch)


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


def guard_generate(model, max_context: int, max_batch: int = 1) -> None:
    """Make model.generate() raise a ValueError, before anything runs, for a call whose cache would not fit in the room that
    was reserved: sequences times tokens (the prompt and the new tokens) above `max_batch * max_context`."""
    original = model.generate

    @functools.wraps(original)
    def generate(*args, **kwargs):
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
