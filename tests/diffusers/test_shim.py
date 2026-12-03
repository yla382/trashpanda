"""A placeholder says the dtype it runs in and the device it runs on, whatever its parameters hold."""

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from trash_panda.diffusers.shim import shim_module, unshim_module  # noqa: E402


class Base(nn.Module):
    """Like a diffusers model: `dtype` and `device` are read from the parameters."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 2)

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, x):
        return self.lin(x)


GPU = torch.device("cuda", 0)             # only a value here: nothing is made on it


def test_dtype_and_device_are_the_ones_given_and_not_those_of_the_parameters():
    module = Base()
    shim_module(module, GPU, torch.bfloat16)
    assert module.dtype == torch.bfloat16 and module.device == GPU
    assert module.lin.weight.dtype == torch.float32 and module.lin.weight.device.type == "cpu"


def test_the_module_is_still_what_it_was():
    module = Base()
    shim_module(module, GPU, torch.bfloat16)
    cls = type(module)
    assert cls is not Base and isinstance(module, Base)
    assert cls.__name__ == "Base" and cls.__module__ == Base.__module__ and cls.__qualname__ == Base.__qualname__
    assert cls.__bases__ == (Base,)


def test_the_module_still_works_and_keeps_its_state():
    module = Base()
    before = {k: v.clone() for k, v in module.state_dict().items()}
    shim_module(module, GPU, torch.bfloat16)
    x = torch.randn(3, 2)
    assert torch.equal(module(x), module.lin(x))
    assert set(module.state_dict()) == set(before) and all(torch.equal(v, before[k]) for k, v in module.state_dict().items())
    assert [n for n, _ in module.named_parameters()] == ["lin.weight", "lin.bias"]
    assert not any(key.startswith("_trash_panda") for key in module.state_dict())


def test_shimming_again_changes_the_values_and_does_not_stack_classes():
    module = Base()
    shim_module(module, GPU, torch.bfloat16)
    first = type(module)
    shim_module(module, torch.device("cpu"), torch.float16)
    assert type(module) is first and first.__bases__ == (Base,)
    assert module.dtype == torch.float16 and module.device == torch.device("cpu")


def test_a_module_whose_class_has_no_dtype_property_gets_one():
    module = nn.Linear(2, 2)
    shim_module(module, GPU, torch.bfloat16)
    assert module.dtype == torch.bfloat16 and module.device == GPU


def test_unshim_puts_the_class_back_and_the_parameters_speak_again():
    module = Base()
    shim_module(module, GPU, torch.bfloat16)
    unshim_module(module)
    assert type(module) is Base
    assert module.dtype == torch.float32 and module.device.type == "cpu"
    assert not [key for key in module.__dict__ if key.startswith("_trash_panda")]
    unshim_module(module)                                                 # twice is harmless


def test_unshim_of_a_module_that_was_never_shimmed_does_nothing():
    module = Base()
    unshim_module(module)
    assert type(module) is Base
