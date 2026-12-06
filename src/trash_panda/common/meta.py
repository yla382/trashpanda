"""Building a model without its weights: the parameters on the meta device, the buffers real.

A buffer that the model works out while it is built (a rotary table, position ids) is not in a checkpoint, and on the meta
device it has no values. So the model is built with its parameters on the meta device and its buffers in memory
(`empty_weights()`), `buffers_to_keep()` names the buffers that the checkpoint has nothing for, and they are given to
`stream_load()` or `stage()` as `skip_prefixes`, so that they are neither loaded nor required. `place_buffers()` then moves
them to the compute device."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn

from ..offload.checkpoint import Checkpoint, name_resolver


@contextmanager
def empty_weights():
    """Build a model inside this block with its parameters on the meta device and its buffers as the code makes them.

        with empty_weights():
            model = MyModel(config).eval()

    No weight is kept in memory, and stream_load() fills the parameters from the checkpoint. The buffers are made as
    usual, which is the difference from `torch.device("meta")`: that puts the buffers on the meta device too, so a
    buffer that the code works out while it builds the model has no values there. Built here, it holds its real value.

    It works by replacing `torch.nn.Module.register_parameter` for the length of the block, so it also covers a
    parameter that the code assigns as an attribute. The original is put back when the block ends, also when it raises.
    The replacement is global while the block lasts, so do not build models on two threads at once inside it."""
    register = nn.Module.register_parameter

    def register_empty(module, name, param):
        register(module, name, param)
        made = module._parameters[name]
        if made is not None and not made.is_meta:
            kwargs = dict(made.__dict__)
            kwargs["requires_grad"] = made.requires_grad
            module._parameters[name] = type(made)(made.data.to("meta"), **kwargs)

    nn.Module.register_parameter = register_empty
    try:
        yield
    finally:
        nn.Module.register_parameter = register


def build_empty(model_class: type, config) -> nn.Module:
    """A model of transformers built from its config with empty_weights(), and in evaluation mode, as `from_pretrained()`
    leaves a model (dropout is off: a T5 would otherwise drop activations in every call). `model_class` is a model class
    (`_from_config`) or an auto class (`from_config`)."""
    with empty_weights():
        if hasattr(model_class, "_from_config"):
            model = model_class._from_config(config)
        elif hasattr(model_class, "from_config"):
            model = model_class.from_config(config)
        else:
            raise TypeError(f"cannot build {model_class.__name__} from a config: it has neither `_from_config` nor `from_config`")
    return model.eval()


def buffers_to_keep(model: nn.Module, checkpoint: Union[str, Checkpoint], key_map=None) -> List[str]:
    """The names of the buffers of `model` that hold their values (they are not on the meta device) and that the
    checkpoint has no tensor for. Give them to stream_load() or stage() as `skip_prefixes=` so that they are not required,
    and call place_buffers() after the load.

    `key_map` is the one given to stream_load(), because a checkpoint name is matched to the model's name through it. A
    name is used as a prefix by `skip_prefixes`, so if another entry of the model starts with one of these names and is
    not one of them (`rope` and `rope_long.weight`), it would be skipped too: that raises a ValueError."""
    ck = checkpoint if isinstance(checkpoint, Checkpoint) else Checkpoint(checkpoint)
    entries = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    resolve = name_resolver(entries, key_map)
    covered = {resolve(key) for key in ck.keys()}
    names = sorted(n for n, b in model.named_buffers() if not b.is_meta and n not in covered)
    kept = set(names)
    for name in names:
        clash = sorted(other for other in entries if other != name and other.startswith(name) and other not in kept)
        if clash:
            raise ValueError(f"skip_prefixes={name!r} would also skip {clash[:3]}: rename the buffer, or load it from the "
                             "checkpoint")
    return names


def _locate(model: nn.Module, name: str):
    """(the module that holds the buffer, the buffer's own name in it)."""
    owner_name, _, leaf = name.rpartition(".")
    return model.get_submodule(owner_name), leaf


def place_buffers(model: nn.Module, names: Sequence[str], device: Optional[Union[str, torch.device]] = None) -> None:
    """Move the buffers called `names` (from buffers_to_keep()) to `device`, keeping their dtype. A model that was loaded
    with stream_load() has its other tensors on the compute device already, and a buffer left on the CPU would meet
    them in the forward pass. Call it after the load."""
    for name in names:
        owner, leaf = _locate(model, name)
        owner._buffers[leaf] = owner._buffers[leaf].to(device)


def save_buffers(model: nn.Module, names: Sequence[str]) -> Dict[str, torch.Tensor]:
    """Copies of the buffers called `names`, for restore_buffers(). release() leaves every buffer of a model on the meta
    device, so a model that is loaded again after it needs the values that its kept buffers had when it was built."""
    saved = {}
    for name in names:
        owner, leaf = _locate(model, name)
        saved[name] = owner._buffers[leaf].detach().clone()
    return saved


def restore_buffers(model: nn.Module, saved: Dict[str, torch.Tensor]) -> None:
    """Put back the buffers that save_buffers() copied (as new copies, so what is kept stays as it was)."""
    for name, tensor in saved.items():
        owner, leaf = _locate(model, name)
        owner._buffers[leaf] = tensor.clone()


def tied_parameters(model: nn.Module) -> List[List[str]]:
    """The groups of names that hold one and the same parameter: weights that the model ties together, such as the
    embedding of a T5 (`shared.weight` and `encoder.embed_tokens.weight`) or an output layer that shares the embedding.

    `named_parameters()` lists a tied weight under its first name only, so stream_load() fills that one, and the others
    keep their empty placeholder: tie_parameters() puts the loaded weight under all of them. Call this on the model as it
    was built, while the ties are there."""
    groups: Dict[int, List[str]] = defaultdict(list)
    for name, param in model.named_parameters(remove_duplicate=False):
        groups[id(param)].append(name)
    return [names for names in groups.values() if len(names) > 1]


def tie_parameters(model: nn.Module, groups: Sequence[Sequence[str]]) -> None:
    """Make every name of a group hold one parameter again: the one that was loaded under one of them, or, when none
    was loaded, the first one. release() gives each name its own empty parameter, which breaks the tie and makes the next
    stream_load() ask the file for a weight that it holds once, so call this before a load as well as after it."""
    for names in groups:
        parameters = [model.get_parameter(n) for n in names]
        shared = next((p for p in parameters if not p.is_meta), parameters[0])
        for name in names:
            owner, leaf = _locate(model, name)
            owner._parameters[leaf] = shared
