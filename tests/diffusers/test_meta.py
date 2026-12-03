"""Building a model with empty weights and real buffers, and loading it when the checkpoint has nothing for the buffers."""

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from ..offload.tiny_model import Tiny  # noqa: E402
from trash_panda.diffusers.meta import buffers_to_keep, empty_weights, place_buffers  # noqa: E402
from trash_panda.offload import Plan, install_offload, stream_load  # noqa: E402

NET = [f"net.blocks.{i}." for i in range(4)]


class Rotary(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (10000 ** (torch.arange(0, 4).float() / 4)), persistent=False)


class WithBuffers(nn.Module):
    """Tiny plus the buffers a real model works out when it is built: a table that is never in a checkpoint
    (`rotary.inv_freq`, not persistent) and ids that are saved with the weights (`ids`)."""

    def __init__(self):
        super().__init__()
        self.net = Tiny()
        self.rotary = Rotary()
        self.register_buffer("ids", torch.arange(4))

    def forward(self, x):
        return self.net(x) + self.rotary.inv_freq.sum() + self.ids.sum()


def build():
    with empty_weights():
        return WithBuffers().eval()


@pytest.fixture
def ref():
    torch.manual_seed(0)
    return WithBuffers().eval()


def save(model, path, drop=(), prefix=""):
    state = {prefix + k: v.contiguous() for k, v in model.state_dict().items() if k not in drop}
    save_file(state, str(path))
    return path


# -- empty_weights

def test_parameters_are_on_the_meta_device_and_buffers_hold_their_values():
    model = build()
    assert all(p.is_meta for p in model.parameters())
    assert not model.rotary.inv_freq.is_meta and not model.ids.is_meta
    assert torch.equal(model.ids, torch.arange(4))
    assert model.rotary.inv_freq.shape == (4,)


def test_a_parameter_assigned_as_an_attribute_is_on_the_meta_device_too():
    with empty_weights():
        module = nn.Module()
        module.w = nn.Parameter(torch.ones(2, 3))
    assert module.w.is_meta and module.w.shape == (2, 3)


def test_shape_dtype_and_requires_grad_are_kept():
    with empty_weights():
        lin = nn.Linear(3, 5, dtype=torch.float16)
        module = nn.Module()
        module.frozen = nn.Parameter(torch.ones(2), requires_grad=False)
    assert lin.weight.is_meta and lin.weight.shape == (5, 3) and lin.weight.dtype == torch.float16
    assert lin.weight.requires_grad and lin.bias.requires_grad
    assert module.frozen.is_meta and not module.frozen.requires_grad


def test_a_layer_without_a_bias_is_fine():
    with empty_weights():
        lin = nn.Linear(3, 5, bias=False)
    assert lin.bias is None and lin.weight.is_meta


def test_the_original_is_put_back_after_the_block_and_after_an_error():
    original = nn.Module.register_parameter
    with empty_weights():
        assert nn.Module.register_parameter is not original
    assert nn.Module.register_parameter is original
    with pytest.raises(KeyError):
        with empty_weights():
            raise KeyError("inside")
    assert nn.Module.register_parameter is original
    assert not nn.Linear(2, 2).weight.is_meta                  # a model built outside the block is an ordinary one


def test_blocks_can_be_nested():
    original = nn.Module.register_parameter
    with empty_weights():
        with empty_weights():
            inner = nn.Linear(2, 2)
        outer = nn.Linear(2, 2)                                 # still inside the outer block
        assert nn.Module.register_parameter is not original
    assert nn.Module.register_parameter is original
    assert inner.weight.is_meta and outer.weight.is_meta


# -- buffers_to_keep

def test_the_buffers_the_checkpoint_has_nothing_for_are_kept(ref, tmp_path):
    path = save(ref, tmp_path / "m.safetensors", drop=("ids",))          # `rotary.inv_freq` is not persistent: never saved
    assert buffers_to_keep(build(), path) == ["ids", "rotary.inv_freq"]


def test_a_buffer_the_checkpoint_has_is_not_kept(ref, tmp_path):
    path = save(ref, tmp_path / "m.safetensors")                         # holds `ids`
    assert buffers_to_keep(build(), path) == ["rotary.inv_freq"]


def test_key_map_is_used_to_match_the_checkpoint_to_the_model(ref, tmp_path):
    path = save(ref, tmp_path / "m.safetensors", prefix="m.")
    assert buffers_to_keep(build(), path) == ["ids", "rotary.inv_freq"]                  # no key_map: nothing matches
    assert buffers_to_keep(build(), path, key_map=lambda key: key[2:]) == ["rotary.inv_freq"]


def test_a_checkpoint_object_can_be_given(ref, tmp_path):
    from trash_panda.offload.checkpoint import Checkpoint

    path = save(ref, tmp_path / "m.safetensors")
    assert buffers_to_keep(build(), Checkpoint(path)) == ["rotary.inv_freq"]


def test_buffers_on_the_meta_device_are_not_kept(ref, tmp_path):
    path = save(ref, tmp_path / "m.safetensors", drop=("ids",))
    with torch.device("meta"):
        model = WithBuffers().eval()
    assert buffers_to_keep(model, path) == []                                            # they have no values to keep


def test_a_name_that_would_also_skip_another_entry_is_refused(tmp_path):
    class Clash(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("rope", torch.zeros(2))
            self.rope_long = nn.Linear(2, 2)

    with empty_weights():
        model = Clash()
    path = tmp_path / "clash.safetensors"
    save_file({"rope_long.weight": torch.zeros(2, 2), "rope_long.bias": torch.zeros(2)}, str(path))
    with pytest.raises(ValueError, match="rope_long"):
        buffers_to_keep(model, path)


# -- place_buffers

def test_place_buffers_moves_the_named_buffers_and_keeps_their_dtype_and_persistence():
    model = build()
    place_buffers(model, ["ids", "rotary.inv_freq"], "meta")                  # the meta device stands in for a GPU
    assert model.ids.is_meta and model.ids.dtype == torch.int64
    assert model.rotary.inv_freq.is_meta and model.rotary.inv_freq.dtype == torch.float32
    assert "inv_freq" not in model.rotary.state_dict() and "ids" in model.state_dict()


def test_place_buffers_leaves_the_other_buffers_alone():
    model = build()
    place_buffers(model, ["ids"], "meta")
    assert model.ids.is_meta and not model.rotary.inv_freq.is_meta


def test_saved_buffers_come_back_after_release_has_put_them_on_the_meta_device():
    from trash_panda.diffusers.meta import restore_buffers, save_buffers
    from trash_panda.offload import release

    model = build()
    saved = save_buffers(model, ["ids", "rotary.inv_freq"])
    inv_freq = model.rotary.inv_freq.clone()
    release(model)                                                            # every buffer is on the meta device now
    assert model.ids.is_meta and model.rotary.inv_freq.is_meta
    restore_buffers(model, saved)
    assert torch.equal(model.ids, torch.arange(4)) and torch.equal(model.rotary.inv_freq, inv_freq)
    assert "inv_freq" not in model.rotary.state_dict()                        # still not persistent


def test_restored_buffers_are_copies_so_what_is_saved_stays_as_it_was():
    from trash_panda.diffusers.meta import restore_buffers, save_buffers

    model = build()
    saved = save_buffers(model, ["ids"])
    model.ids.add_(1)                                                         # the model changed its buffer in place
    assert torch.equal(saved["ids"], torch.arange(4))                         # the copy did not follow
    restore_buffers(model, saved)
    model.ids.add_(5)
    assert torch.equal(saved["ids"], torch.arange(4))


# -- tied weights

class Tied(nn.Module):
    """An embedding whose weight the output layer shares, as in a T5 or a language model."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 16)
        self.head = nn.Linear(16, 10, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, ids):
        return self.head(self.embed(ids))


def test_tied_parameters_are_found_as_groups_of_names_and_an_untied_model_has_none():
    from trash_panda.diffusers.meta import tied_parameters

    with empty_weights():
        model = Tied()
    assert tied_parameters(model) == [["embed.weight", "head.weight"]]
    assert tied_parameters(build()) == []


def test_the_tie_survives_empty_weights():
    with empty_weights():
        model = Tied()
    assert model.head.weight is model.embed.weight and model.embed.weight.is_meta


def test_tie_parameters_gives_every_name_of_a_group_the_parameter_that_was_loaded():
    from trash_panda.diffusers.meta import tie_parameters, tied_parameters

    with empty_weights():
        model = Tied()
    groups = tied_parameters(model)
    loaded = nn.Parameter(torch.randn(10, 16), requires_grad=False)
    model.embed._parameters["weight"] = loaded                       # what stream_load() does: one name of the pair only
    assert model.head.weight.is_meta
    tie_parameters(model, groups)
    assert model.head.weight is loaded and model.embed.weight is loaded
    ids = torch.tensor([[1, 2, 3]])
    assert torch.equal(model(ids), loaded[ids] @ loaded.T)


def test_the_name_that_was_not_the_first_can_be_the_one_that_was_loaded():
    from trash_panda.diffusers.meta import tie_parameters, tied_parameters

    with empty_weights():
        model = Tied()
    groups = tied_parameters(model)
    loaded = nn.Parameter(torch.randn(10, 16), requires_grad=False)
    model.head._parameters["weight"] = loaded
    tie_parameters(model, groups)
    assert model.embed.weight is loaded


def test_a_group_with_nothing_loaded_is_tied_together_again_as_empty_parameters():
    from trash_panda.diffusers.meta import tie_parameters, tied_parameters
    from trash_panda.offload import release

    with empty_weights():
        model = Tied()
    groups = tied_parameters(model)
    model.embed._parameters["weight"] = nn.Parameter(torch.randn(10, 16), requires_grad=False)
    tie_parameters(model, groups)
    release(model)                                                    # each name gets an empty parameter of its own
    assert model.head.weight is not model.embed.weight
    assert tied_parameters(model) == []                               # the tie is gone: the loader would count two weights
    tie_parameters(model, groups)
    assert model.head.weight is model.embed.weight and model.embed.weight.is_meta
    assert tied_parameters(model) == groups


# -- loading with the kept buffers as skip_prefixes

def test_the_model_loads_and_runs_when_the_kept_buffers_are_skipped(ref, tmp_path):
    path = save(ref, tmp_path / "m.safetensors", drop=("ids",))
    model = build()
    kept = buffers_to_keep(model, path)
    stream_load(model, path, skip_prefixes=kept, compute_dtype="fp32", device="cpu")
    place_buffers(model, kept, "cpu")
    x = torch.randn(3, 16)
    assert torch.allclose(model(x), ref(x), atol=1e-6)


def test_without_skip_prefixes_the_load_asks_for_the_buffers(ref, tmp_path):
    path = save(ref, tmp_path / "m.safetensors", drop=("ids",))
    with pytest.raises(RuntimeError, match="were not found"):
        stream_load(build(), path, compute_dtype="fp32", device="cpu")


def test_the_kept_buffers_survive_a_run_with_streamed_blocks(ref, tmp_path):
    path = save(ref, tmp_path / "m.safetensors", drop=("ids",))
    model = build()
    kept = buffers_to_keep(model, path)
    stream_load(model, path, plan=Plan.manual(compute_dtype="fp32", streamed=NET), skip_prefixes=kept, device="cpu")
    handle = install_offload(model)
    place_buffers(model, kept, "cpu")
    x = torch.randn(3, 16)
    assert torch.allclose(model(x), ref(x), atol=1e-6)
    assert torch.allclose(model(x), ref(x), atol=1e-6)                         # a second pass works too
    handle.remove()
