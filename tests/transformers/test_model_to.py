"""model.to() of a TrashPandaModel moves and converts nothing, and its device has an index: what `pipeline()` of transformers needs."""

import warnings

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from trash_panda.common.shim import shim_module, unshim_module, with_device_index  # noqa: E402
from trash_panda.transformers import TrashPandaModel  # noqa: E402

from .test_model import CPU, FakeLM, reference, save, stand_in  # noqa: E402,F401  (stand_in is an autouse fixture)


@pytest.fixture
def model(tmp_path):
    return TrashPandaModel.from_pretrained(FakeLM, save(reference(FakeLM), tmp_path), **CPU)


def placed(model):
    return {name: (p.device, p.dtype, p.data_ptr()) for name, p in model.named_parameters()}


def quiet():
    """A block in which any warning is an error."""
    manager = warnings.catch_warnings()
    manager.__enter__()
    warnings.simplefilter("error")
    return manager


# -- the device has an index

def test_cuda_gets_the_index_of_the_current_device_and_the_others_stay(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    assert with_device_index(torch.device("cuda")) == torch.device("cuda:3")
    assert with_device_index(torch.device("cuda:1")) == torch.device("cuda:1")
    assert with_device_index(torch.device("cpu")) == torch.device("cpu")


def test_a_model_that_runs_on_cuda_0_is_equal_to_the_device_that_pipeline_names():
    module = nn.Linear(2, 2)
    shim_module(module, with_device_index(torch.device("cuda", 0)), torch.bfloat16, guard_to=True)
    assert module.device == torch.device("cuda:0") and module.device != torch.device("cuda")      # the mismatch of before


# -- to() does nothing, and says so only when it was asked for something else

@pytest.mark.parametrize("args, kwargs", [(("cpu",), {}), ((torch.device("cpu"),), {}), ((torch.float32,), {}),
                                          (("cpu", torch.float32), {}), ((), {"device": "cpu"}), ((), {"dtype": torch.float32}),
                                          (("cpu",), {"non_blocking": True}), ((torch.zeros(1),), {}), ((), {})])
def test_a_call_that_asks_for_where_the_model_runs_and_what_it_runs_in_does_nothing_and_says_nothing(model, args, kwargs):
    before = placed(model)
    guard = quiet()
    try:
        assert model.to(*args, **kwargs) is model
    finally:
        guard.__exit__(None, None, None)
    assert placed(model) == before


@pytest.mark.parametrize("args, kwargs, said", [(("cuda",), {}, "device cuda"), (("cuda:1",), {}, "device cuda:1"),
                                                ((torch.float16,), {}, "dtype torch.float16"),
                                                ((), {"device": "meta"}, "device meta"), ((), {"dtype": torch.bfloat16}, "dtype torch.bfloat16"),
                                                (("cuda", torch.float16), {}, "device cuda (it runs on cpu) and dtype torch.float16"),
                                                ((torch.zeros(1, dtype=torch.float16),), {}, "dtype torch.float16")])
def test_a_call_that_asks_for_another_device_or_dtype_warns_and_moves_nothing(model, args, kwargs, said):
    before, dtype, device = placed(model), model.dtype, model.device
    with pytest.warns(UserWarning, match="did nothing") as caught:
        assert model.to(*args, **kwargs) is model
    assert said in str(caught[0].message) and "compute_dtype=" in str(caught[0].message)
    assert placed(model) == before and model.dtype == dtype and model.device == device


def test_the_model_still_runs_after_a_to_that_was_ignored(model, tmp_path):
    x = torch.randn(3, 16)
    expected = reference(FakeLM)(x)
    with pytest.warns(UserWarning):
        model.to("cuda")
    assert torch.allclose(model(x), expected, atol=1e-5)


def test_the_index_is_taken_for_the_same_device_and_another_index_is_not():
    module = nn.Linear(2, 2)
    shim_module(module, torch.device("cuda", 0), torch.bfloat16, guard_to=True)
    guard = quiet()
    try:
        for same in ("cuda", "cuda:0", 0, torch.device("cuda", 0), torch.device("cuda")):
            assert module.to(same) is module
    finally:
        guard.__exit__(None, None, None)
    for other in ("cuda:1", "cpu"):
        with pytest.warns(UserWarning, match="did nothing"):
            module.to(other)


def test_a_module_that_is_not_guarded_keeps_its_own_to():
    module = nn.Linear(2, 2)
    shim_module(module, torch.device("cpu"), torch.float32)
    assert "to" not in type(module).__dict__
    unshim_module(module)


# -- what is guarded

def test_a_model_for_the_caller_is_guarded_and_a_component_of_a_pipeline_is_not(tmp_path):
    folder = save(reference(FakeLM), tmp_path)
    assert "to" in type(TrashPandaModel.prepare(FakeLM, folder, **{k: v for k, v in CPU.items() if k in ("compute_dtype", "device")}).model).__dict__
    component = TrashPandaModel.prepare(FakeLM, folder, standalone=False, compute_dtype="fp32", device="cpu").model
    assert "to" not in type(component).__dict__ and component.device == torch.device("cpu")
