"""Making a placeholder say what a loaded model would say about its dtype and device.

A pipeline reads `model.dtype` and `model.device` to make its inputs (`latents.to(self.transformer.dtype)`). Those
properties look at the parameters, and a placeholder's parameters are on the meta device between stages, and while it is
loaded a model holds its weights in the dtype they were stored in (fp8, say), not the dtype they run in. So the placeholder
reports the dtype its blocks are expanded to and the device it runs on, whatever its parameters hold."""

from __future__ import annotations

import warnings
from typing import Optional

import torch
import torch.nn as nn

_ORIGINAL = "_trash_panda_class"
_DEVICE = "_trash_panda_device"
_DTYPE = "_trash_panda_dtype"


def with_device_index(device: torch.device) -> torch.device:
    """`device` with the index of the current CUDA device when it is `cuda` with no index (`cuda:0`, as a pipeline of
    `transformers` names it: `torch.device("cuda") != torch.device("cuda:0")`). Any other device is returned as it is."""
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _asked_for(args: tuple, kwargs: dict):
    """(device, dtype) that a call of `to()` asks for, each None when it does not: the forms of nn.Module.to(), which are
    `to(device)`, `to(dtype)`, `to(device, dtype)`, `to(tensor)` and the keyword forms. `non_blocking` and `memory_format` are
    not about where the weights are or what they hold."""
    device, dtype = kwargs.get("device"), kwargs.get("dtype")
    for arg in args:
        if isinstance(arg, torch.dtype):
            dtype = arg
        elif isinstance(arg, torch.Tensor):
            device, dtype = arg.device, arg.dtype
        elif isinstance(arg, (str, int, torch.device)) and not isinstance(arg, bool):
            device = arg
    if "tensor" in kwargs and isinstance(kwargs["tensor"], torch.Tensor):
        device, dtype = kwargs["tensor"].device, kwargs["tensor"].dtype
    if isinstance(device, int):                    # as in torch: `to(0)` is the first CUDA device, also where none can be used
        device = torch.device("cuda", device)
    return (torch.device(device) if device is not None else None), dtype


def _same_device(asked: torch.device, running: torch.device) -> bool:
    """True when `asked` is the device the model runs on: the same type, and the same index unless one of them has none."""
    return asked.type == running.type and (asked.index is None or running.index is None or asked.index == running.index)


def _guarded_to(self, *args, **kwargs):
    """`model.to(...)` for a model whose weights are placed by its plan: nothing moves or converts. A call that asks for the
    device the model runs on, or the dtype its blocks run in, does nothing; any other warns and does nothing. Returns the model."""
    device, dtype = _asked_for(args, kwargs)
    running, compute = self.__dict__[_DEVICE], self.__dict__[_DTYPE]
    differs = []
    if device is not None and not _same_device(device, running):
        differs.append(f"device {device} (it runs on {running})")
    if dtype is not None and dtype != compute:
        differs.append(f"dtype {dtype} (its blocks run in {compute})")
    if differs:
        warnings.warn(
            f"trash-panda: model.to() was asked for {' and '.join(differs)}, and did nothing: the weights are placed by the plan "
            "(some stay in RAM and stream to the GPU as they are needed), and moving or converting them would undo it. Give "
            "compute_dtype= and the plan arguments (max_vram, resident_blocks, ...) to from_pretrained() instead.",
            UserWarning, stacklevel=2)
    return self


def shim_module(module: nn.Module, device: torch.device, dtype: torch.dtype, *, guard_to: bool = False) -> None:
    """Make `module.dtype` give `dtype` and `module.device` give `device`.

    The module becomes an instance of a subclass of its class that has the same name and the same `__module__`, so it is
    still an instance of what it was, and a pipeline that records its class (diffusers writes it into the config) records
    the original. Calling it again only changes the two values. unshim_module() puts the class back.

    With `guard_to`, `module.to()` moves and converts nothing (see _guarded_to()): a model that is returned to the caller
    gets this, because code that takes a model, such as `pipeline()` of transformers, calls `model.to(device)` on it."""
    if _ORIGINAL in module.__dict__:
        module.__dict__[_DEVICE], module.__dict__[_DTYPE] = device, dtype
        return
    cls = module.__class__
    attrs = {
        "__module__": cls.__module__,
        "__qualname__": cls.__qualname__,
        "__doc__": cls.__doc__,
        "dtype": property(lambda self: self.__dict__[_DTYPE]),
        "device": property(lambda self: self.__dict__[_DEVICE]),
    }
    if guard_to:
        attrs["to"] = _guarded_to
    module.__dict__[_ORIGINAL] = cls
    module.__dict__[_DEVICE], module.__dict__[_DTYPE] = device, dtype
    module.__class__ = type(cls.__name__, (cls,), attrs)


def unshim_module(module: nn.Module) -> None:
    """Undo shim_module(): the module's class is its own again. Does nothing for a module that was not shimmed."""
    cls = module.__dict__.pop(_ORIGINAL, None)
    if cls is not None:
        module.__class__ = cls
        module.__dict__.pop(_DEVICE, None)
        module.__dict__.pop(_DTYPE, None)
