"""The components of a pipeline run one at a time: each loads when it is first called and gives way to the next."""

import importlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from ..offload.tiny_model import Tiny  # noqa: E402
from trash_panda.diffusers.meta import empty_weights  # noqa: E402
from trash_panda.diffusers.stages import Component, Stages  # noqa: E402
from trash_panda.offload.hardware import Hardware  # noqa: E402

stage_module = importlib.import_module("trash_panda.offload.stage")

HARDWARE = Hardware(vram_total=0, vram_free=0, ram_total=16 * 10 ** 9, ram_available=10 ** 10)
OPTIONS = dict(compute_dtype="fp32", hardware=HARDWARE, min_free_ram=0, max_vram="1GB", max_ram="1GB", resident_blocks=2)


def _cuda(available):
    return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available), nn=torch.nn)


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """Run on the CPU whatever the machine has, with no CUDA seen by stage(), and nothing remembered at the start."""
    real = stage_module.stream_load
    monkeypatch.setattr(stage_module, "stream_load", lambda model, path, plan, **kw: real(model, path, plan=plan, device="cpu", **kw))
    monkeypatch.setattr(stage_module, "torch", _cuda(False))
    monkeypatch.setattr(stage_module, "_activations", {})


class Rotary(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (10000 ** (torch.arange(0, 4).float() / 4)), persistent=False)


class Model(nn.Module):
    """Tiny plus a buffer the checkpoint never has (`rotary.inv_freq`) and ids it has not got either, and a `decode` that
    does not go through forward(), as the decode of a VAE does not."""

    def __init__(self):
        super().__init__()
        self.net = Tiny()
        self.rotary = Rotary()
        self.register_buffer("ids", torch.arange(4))

    def forward(self, x):
        return self.net(x) + self.rotary.inv_freq.sum() + self.ids.sum()

    def decode(self, x):
        return self.net(x) * 2 + self.rotary.inv_freq.sum()


class Outer(Model):
    """A model whose forward calls another model: the other one is in a plain list, so it is not one of its submodules."""

    def __init__(self):
        super().__init__()
        self.peers = []

    def forward(self, x):
        return self.peers[0](x)


def make_parts(tmp_path, classes):
    """For each name: a reference model with real weights, a placeholder built with empty_weights(), the checkpoint, and
    the Component."""
    parts = SimpleNamespace(refs={}, modules={}, components={})
    for i, (name, cls) in enumerate(classes.items()):
        torch.manual_seed(i)
        ref = cls().eval()
        path = tmp_path / f"{name}.safetensors"
        save_file({k: v.contiguous() for k, v in ref.state_dict().items() if k != "ids"}, str(path))
        with empty_weights():
            module = cls().eval()
        parts.refs[name], parts.modules[name] = ref, module
        parts.components[name] = Component(module, path, options=dict(OPTIONS))
    return parts


@pytest.fixture
def parts(tmp_path):
    return make_parts(tmp_path, {"a": Model, "b": Model, "c": Model})


def loaded(module):
    return any(not p.is_meta for p in module.parameters())


def x():
    return torch.randn(3, 16)


# -- one component after another --------------------------------------------------------------------------------------

def test_a_component_loads_when_it_is_called_and_runs_like_the_reference(parts):
    stages = Stages(parts.components, device="cpu")
    a, ref, inputs = parts.modules["a"], parts.refs["a"], x()
    with stages:
        assert not loaded(a) and stages.active is None
        assert torch.allclose(a(inputs), ref(inputs), atol=1e-6)
        assert loaded(a) and stages.active == "a"
    assert not loaded(a) and stages.active is None                    # leaving the block gave it back


def test_calling_the_next_component_gives_the_one_before_back(parts):
    stages = Stages(parts.components, device="cpu")
    a, b, inputs = parts.modules["a"], parts.modules["b"], x()
    with stages:
        a(inputs)
        assert torch.allclose(b(inputs), parts.refs["b"](inputs), atol=1e-6)
        assert not loaded(a) and loaded(b) and stages.active == "b"


def test_a_component_called_again_later_loads_again_with_its_buffers(parts):
    stages = Stages(parts.components, device="cpu")
    a, inputs = parts.modules["a"], x()
    with stages:
        a(inputs)
        parts.modules["b"](inputs)
        assert torch.allclose(a(inputs), parts.refs["a"](inputs), atol=1e-6)      # the buffers came back with the weights


def test_the_components_run_again_after_the_stages_were_closed(parts):
    stages = Stages(parts.components, device="cpu")
    inputs = x()
    for _ in range(2):
        with stages:
            for name in ("a", "b", "c"):
                assert torch.allclose(parts.modules[name](inputs), parts.refs[name](inputs), atol=1e-6)
        assert not any(loaded(m) for m in parts.modules.values())


def test_decode_does_not_go_through_forward_and_still_starts_the_stage(parts):
    stages = Stages(parts.components, device="cpu")
    c, z = parts.modules["c"], x()
    with stages:
        assert torch.allclose(c.decode(z), parts.refs["c"].decode(z), atol=1e-6)
        assert stages.active == "c"


def test_skipping_a_component_gives_up_the_one_that_was_prepared(parts):
    stages = Stages(parts.components, device="cpu")
    z = x()
    with stages:
        parts.modules["a"](z)                                          # prepares b, the next one
        assert torch.allclose(parts.modules["c"].decode(z), parts.refs["c"].decode(z), atol=1e-6)
        assert stages.active == "c" and not loaded(parts.modules["a"]) and not loaded(parts.modules["b"])


@pytest.mark.parametrize("flags", [dict(), dict(ram_preload=False), dict(ram_preload=False, vram_preload=False)])
def test_every_combination_of_the_preload_flags_gives_the_reference_output(parts, flags):
    stages = Stages(parts.components, device="cpu", **flags)
    inputs = x()
    with stages:
        for name in ("a", "b", "c"):
            assert torch.allclose(parts.modules[name](inputs), parts.refs[name](inputs), atol=1e-6)


def test_the_options_of_a_component_reach_its_plan(parts):
    parts.components["a"].options["resident_blocks"] = 1
    stages = Stages(parts.components, device="cpu")
    with stages:
        parts.modules["a"](x())
        parts.modules["b"](x())
    assert len(stages.plans["a"].resident) == 1 and len(stages.plans["b"].resident) == 2


def test_the_kept_buffers_are_added_to_the_skip_prefixes_of_a_component(parts):
    parts.components["a"].options["skip_prefixes"] = ("other.",)
    stages = Stages(parts.components, device="cpu")
    steps = {step.name: step for step in stages.coordinator.steps}
    assert steps["a"].options["skip_prefixes"] == ("other.", "ids", "rotary.inv_freq")
    assert steps["b"].options["skip_prefixes"] == ("ids", "rotary.inv_freq")


# -- tied weights -----------------------------------------------------------------------------------------------------

class Tied(nn.Module):
    """An embedding whose weight the output layer shares, as in a T5: the file holds it once, under the first name."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 16)
        self.head = nn.Linear(16, 10, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, ids):
        return self.head(self.embed(ids))


def tied_parts(tmp_path):
    torch.manual_seed(0)
    ref = Tied().eval()
    path = tmp_path / "tied.safetensors"
    save_file({"embed.weight": ref.embed.weight.detach().clone()}, str(path))
    with empty_weights():
        module = Tied().eval()
    return ref, module, Component(module, path, options=dict(OPTIONS))


def test_a_tied_weight_is_loaded_under_every_name(tmp_path):
    ref, module, component = tied_parts(tmp_path)
    stages = Stages({"t": component}, device="cpu")
    ids = torch.tensor([[1, 2, 3]])
    with stages:
        assert torch.allclose(module(ids), ref(ids), atol=1e-6)
        assert module.head.weight is module.embed.weight and not module.embed.weight.is_meta
    assert module.embed.weight.is_meta and module.head.weight.is_meta                  # given back


def test_a_tied_weight_is_tied_again_in_every_later_stage(tmp_path):
    ref, module, component = tied_parts(tmp_path)
    stages = Stages({"t": component}, device="cpu")
    ids = torch.tensor([[4, 5]])
    for _ in range(3):
        with stages:
            assert torch.allclose(module(ids), ref(ids), atol=1e-6)


# -- opening and closing ----------------------------------------------------------------------------------------------

def test_a_call_outside_a_with_block_opens_the_stages_until_close(parts):
    stages = Stages(parts.components, device="cpu")
    a, b, inputs = parts.modules["a"], parts.modules["b"], x()
    assert torch.allclose(a(inputs), parts.refs["a"](inputs), atol=1e-6)
    assert stages.active == "a" and loaded(a)
    stages.close()
    assert stages.active is None and not loaded(a)
    stages.close()                                                       # twice is harmless
    assert torch.allclose(b(inputs), parts.refs["b"](inputs), atol=1e-6)  # they open again
    stages.close()


def test_closing_gives_up_the_pool_and_the_component_that_was_prepared(parts):
    stages = Stages(parts.components, device="cpu")
    with stages:
        parts.modules["a"](x())                                        # prepares b
        assert stages.coordinator.pool is not None and stages.coordinator._pending is not None
    assert stages.coordinator.pool is None and stages.coordinator._pending is None
    assert not loaded(parts.modules["b"])                              # what was prepared was given up with it


def test_the_kept_buffers_go_to_the_compute_device_when_a_component_loads(parts):
    stages = Stages(parts.components, device="meta")                   # the meta device stands in for a GPU, where a move shows
    a = parts.modules["a"]
    assert not a.ids.is_meta                                           # built in memory
    stages.activate("a")
    assert a.ids.is_meta and a.rotary.inv_freq.is_meta                 # moved after the load, as place_buffers() does
    assert a.ids.dtype == torch.int64 and a.rotary.inv_freq.dtype == torch.float32
    stages.close()


def test_leaving_the_block_with_an_error_still_gives_everything_back(parts):
    stages = Stages(parts.components, device="cpu")
    with pytest.raises(ValueError, match="inside"):
        with stages:
            parts.modules["a"](x())
            raise ValueError("inside")
    assert stages.active is None and not loaded(parts.modules["a"])


def test_a_failed_load_leaves_the_stages_usable(parts):
    stages = Stages(parts.components, device="cpu", ram_preload=False, vram_preload=False)
    parts.components["b"].path.write_bytes(b"not a checkpoint")           # damaged after the stages were made
    inputs = x()
    with stages:
        with pytest.raises(Exception):
            parts.modules["b"](inputs)
        assert stages.active is None and not loaded(parts.modules["b"])
        assert torch.allclose(parts.modules["a"](inputs), parts.refs["a"](inputs), atol=1e-6)


def test_a_component_called_inside_another_is_refused_and_nothing_is_given_back(tmp_path):
    parts = make_parts(tmp_path, {"a": Outer, "b": Model})
    parts.modules["a"].peers.append(parts.modules["b"])
    stages = Stages(parts.components, device="cpu")
    with stages:
        with pytest.raises(RuntimeError, match="'b' was called while 'a' was running"):
            parts.modules["a"](x())
        assert stages.active == "a" and loaded(parts.modules["a"])         # b may be loaded in part: it was prepared as the next one


def test_an_unknown_component_and_no_components_are_errors(parts):
    stages = Stages(parts.components, device="cpu")
    with pytest.raises(KeyError, match="zzz"):
        stages.activate("zzz")
    with pytest.raises(ValueError, match="at least one"):
        Stages({}, device="cpu")


# -- the placeholders ---------------------------------------------------------------------------------------------------

def test_each_component_tells_diffusers_where_to_put_its_inputs(parts):
    Stages(parts.components, device="cpu")
    hook = parts.modules["a"]._hf_hook
    assert hook.execution_device == torch.device("cpu")
    assert not hasattr(hook, "pre_forward")                              # diffusers' own forward hook must do nothing


def test_the_wrapped_methods_are_those_the_module_has_unless_they_are_given(parts, tmp_path):
    Stages(parts.components, device="cpu")
    assert {"forward", "decode"} <= set(parts.modules["a"].__dict__) and "encode" not in parts.modules["a"].__dict__
    (tmp_path / "only").mkdir()
    only = make_parts(tmp_path / "only", {"b": Model})
    only.components["b"].methods = ("decode",)
    Stages(only.components, device="cpu")
    assert "decode" in only.modules["b"].__dict__ and "forward" not in only.modules["b"].__dict__


def test_a_component_cannot_be_staged_by_two_stages_at_once(parts):
    first = Stages(parts.components, device="cpu")
    with pytest.raises(ValueError, match="staged by another Stages"):
        Stages(parts.components, device="cpu")
    first.detach()
    Stages(parts.components, device="cpu")                                 # free again


def test_a_method_that_does_not_exist_is_an_error(parts):
    parts.components["a"].methods = ("encode",)
    with pytest.raises(AttributeError):
        Stages(parts.components, device="cpu")


def test_detach_gives_the_components_back_as_they_were(parts):
    stages = Stages(parts.components, device="cpu")
    a = parts.modules["a"]
    a(x())
    stages.detach()
    assert not loaded(a)
    assert not ({"forward", "decode", "_hf_hook"} & set(a.__dict__))
    assert type(a).forward == Model.forward
