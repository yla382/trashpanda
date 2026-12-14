"""Whether a model fits on the GPU, as an estimate for the list of models: its weights, the cache for `max_context` tokens and the
headroom have to fit in the VRAM that is free. The plan that the load makes is the real answer; this is a first look from file sizes.

torch is imported when the free VRAM is asked, not before."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional

from .models import FoundModel, weight_files

HEADROOM = 1_000_000_000          # what the plan keeps free for activations by default (headroom_vram, 1.0 GB)


def free_vram() -> Optional[int]:
    """The free VRAM in bytes, or None when there is no CUDA GPU (then nothing is said about fitting)."""
    from ...offload.hardware import detect_hardware

    hardware = detect_hardware()
    return hardware.vram_free if hardware.device == "cuda" else None


def _namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _namespace(v) for k, v in value.items()})
    return value


def cache_estimate(folder: Path, max_context: int) -> int:
    """The bytes of the KV cache for `max_context` tokens, from the config in `folder`; 0 when it cannot be worked out
    (a layout that is not sized, or a config that cannot be read)."""
    try:
        import torch

        from ...transformers.kv_cache import kv_cache_bytes

        config = _namespace(json.loads((Path(folder) / "config.json").read_text(encoding="utf-8")))
        return kv_cache_bytes(config, max_context, dtype=torch.bfloat16)
    except Exception:
        return 0


def streams_in_bf16(folder: Path, max_context: int, free: Optional[int] = None) -> Optional[bool]:
    """Whether the model in `folder` would have blocks that stream if it were loaded as stored, by the estimate of mark_fit():
    True when its weights, the cache for `max_context` tokens and the headroom do not fit in the free VRAM (`free`, default:
    what is free now), False when they do, and None when that cannot be said (no CUDA GPU, or no weights in the folder)."""
    free = free_vram() if free is None else free
    size = sum(p.stat().st_size for p in weight_files(Path(folder)))
    if free is None or not size:
        return None
    fits = mark_fit([FoundModel(Path(folder).name, Path(folder), size)], free, max_context)[0].fits
    return None if fits is None else not fits


def mark_fit(models: List[FoundModel], vram_free: Optional[int], max_context: int) -> List[FoundModel]:
    """The models with `fits` set: True when the weights, the cache and the headroom fit in `vram_free`, else False (the weights
    would stream). With no VRAM figure (no GPU) the models are returned as they are."""
    if vram_free is None:
        return models
    return [replace(m, fits=m.size + cache_estimate(m.path, max_context) + HEADROOM <= vram_free) for m in models]
