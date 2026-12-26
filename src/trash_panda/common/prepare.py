"""Getting a model ready to load: everything that is done with the model before its weights are read.

`prepare_model()` takes a model that was built without weights (see meta.build_empty()) and the weight file, pairs and checks
the names, finds the buffers the file has nothing for and the weights that are tied, and makes the model say its dtype and
device. The result, a `Prepared`, is what `stream_load()` needs: the wrapper for one transformers model loads it at once
(trash_panda.transformers.model), and the wrapper for a diffusers pipeline hands it to its stages, which load it when the
pipeline first calls the component and give it back when the next one starts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn

from ..offload.checkpoint import Checkpoint
from .meta import buffers_to_keep, fp32_names, tied_parameters
from .names import Pairing, Renamer, pair_model
from .shim import shim_module


@dataclass
class Prepared:
    """A model that is ready to load.

    `model` is the placeholder (parameters on the meta device, real buffers, dtype and device shimmed), `path` the weight
    file or its index (a ConvertedCheckpoint, which plan() and stream_load() take like a path, when the library fuses or
    splits some of the tensors), `key_map` what stream_load() takes to pair the names (None when no name differs), `kept` the buffers
    that the file has nothing for (give them to stream_load() as `skip_prefixes`, and place them on the device after the
    load), `ties` the groups of tied weights, `pairing` what the pairing found (None when the file already had every weight
    and the pairing was not run), and `folder` the model's folder when it is known."""

    model: nn.Module
    path: Union[Path, Checkpoint]
    key_map: Optional[Dict[str, str]] = None
    kept: List[str] = field(default_factory=list)
    ties: List[List[str]] = field(default_factory=list)
    pairing: Optional[Pairing] = None
    folder: Optional[Path] = None
    device: Optional[torch.device] = None
    dtype: Optional[torch.dtype] = None
    fp32: List[str] = field(default_factory=list)


def prepare_model(model: nn.Module, path: Union[str, Path], *, device: torch.device, dtype: torch.dtype, key_map: Any = None,
                  renamer: Optional[Renamer] = None, converter: Any = None, always_pair: bool = True,
                  folder: Optional[Path] = None, guard_to: bool = False) -> Prepared:
    """The Prepared of `model` and the weights at `path`: `device` and `dtype` are where the model runs and the dtype its
    blocks are expanded to (what `model.device` and `model.dtype` answer). With `guard_to`, `model.to()` moves nothing: see
    shim_module().

    The names are paired and checked (pair_model(): `renamer` gives the renames of the model's library, `key_map` is the
    caller's own and goes first), and a NameMismatch lists what does not fit. With `always_pair=False`, a file that already
    has every parameter of the model under its own name is not paired, as long as no `key_map` is given: the check is skipped
    and the renamer is not called, which saves building a copy of a large model for nothing."""
    path = Path(path)
    complete = not always_pair and key_map is None and \
        {n for n, _ in model.named_parameters()} <= set(Checkpoint(path).keys())
    pairing = None if complete else pair_model(model, path, key_map=key_map, renamer=renamer, converter=converter)
    names = pairing.key_map() if pairing is not None else None
    if pairing is not None and pairing.checkpoint is not None:
        path = pairing.checkpoint                                       # the file as the library's conversions leave it
    kept = buffers_to_keep(model, path, names)
    ties = tied_parameters(model)
    fp32 = fp32_names(model, dtype, exclude=kept)
    model._trash_panda_fp32 = frozenset(fp32)
    shim_module(model, device, dtype, guard_to=guard_to)
    return Prepared(model=model, path=path, key_map=names, kept=kept, ties=ties, pairing=pairing, folder=folder,
                    device=device, dtype=dtype, fp32=fp32)
