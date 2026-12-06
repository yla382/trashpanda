"""Making a placeholder say what a loaded model would say about its dtype and device.

A pipeline reads `model.dtype` and `model.device` to make its inputs (`latents.to(self.transformer.dtype)`). Those
properties look at the parameters, and a placeholder's parameters are on the meta device between stages, and while it is
loaded a model holds its weights in the dtype they were stored in (fp8, say), not the dtype they run in. So the placeholder
reports the dtype its blocks are expanded to and the device it runs on, whatever its parameters hold."""

from __future__ import annotations

import torch
import torch.nn as nn

_ORIGINAL = "_trash_panda_class"
_DEVICE = "_trash_panda_device"
_DTYPE = "_trash_panda_dtype"


def shim_module(module: nn.Module, device: torch.device, dtype: torch.dtype) -> None:
    """Make `module.dtype` give `dtype` and `module.device` give `device`.

    The module becomes an instance of a subclass of its class that has the same name and the same `__module__`, so it is
    still an instance of what it was, and a pipeline that records its class (diffusers writes it into the config) records
    the original. Calling it again only changes the two values. unshim_module() puts the class back."""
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
